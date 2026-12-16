#define DUCKDB_EXTENSION_MAIN

// PQL's DuckDB binding, on the `next` branch: built against DuckDB main
// (v2.0-cyanoptera).
//
// The extension is maintained on two branches, as the community-extensions
// guide recommends for an extension that cannot satisfy both APIs at once:
//
//   main  -> DuckDB v1.5.x, the registry descriptor's `variegata`
//   next  -> DuckDB v2.0,   the registry descriptor's `ref`
//
// Only this file differs between them. The language itself,
// src/include/pql/pql.hpp, is identical on both and includes no DuckDB header.
// The v2.0 API this file uses and its v1.5.5 counterpart on `main`:
//
//   parser extension  tokens + consumed_tokens   vs  the statement string
//   result columns    vector<Identifier>         vs  vector<string>
//   column names      ColumnName().GetIdentifierName() vs ColumnName()
//   cancellation      InterruptCheck() + query_deadline vs IsInterrupted()
//
// When v1.5.x support is dropped, this branch becomes `main` and the two
// collapse back into one.

#include "pql_extension.hpp"

#include "duckdb.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/column/column_data_scan_states.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/storage/object_cache.hpp"

// pql.hpp is DuckDB-agnostic and declares its own namespace; keep this TU isolated.
#include "pql/pql.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>

namespace duckdb {

TableFunction PqlExecFunction();

//===--------------------------------------------------------------------===//
// Model registry
//===--------------------------------------------------------------------===//

// Models live in the database's own ObjectCache, so they are scoped to the
// instance and die with it. A previous version kept a process-global map keyed
// by the DatabaseInstance address, which both leaked (nothing ever erased an
// entry) and, once an address was reused, handed one database's models to
// another.
struct PqlRegistryEntry : public ObjectCacheEntry {
	static string ObjectType() {
		return "pql_model_registry";
	}
	string GetObjectType() override {
		return ObjectType();
	}
	optional_idx GetEstimatedCacheMemory() const override {
		// Under the lock: DuckDB asks for this from its own thread, and walking the
		// registry while a TRAIN inserts into it can rehash the map underneath the
		// iterator. The count also used to miss every graph parameter and the
		// category labels, so a sage model reported as very nearly nothing.
		std::lock_guard<std::mutex> guard(lock);
		idx_t bytes = 0;
		for (const auto &m : registry.All()) {
			bytes += (idx_t)m->ApproxBytes();
		}
		return bytes;
	}
	mutable std::mutex lock;
	pql::Registry registry;
};

static shared_ptr<PqlRegistryEntry> GetRegistryEntry(ClientContext &context) {
	auto &cache = ObjectCache::GetObjectCache(context);
	return cache.GetOrCreate<PqlRegistryEntry>("pql_models");
}

//===--------------------------------------------------------------------===//
// Loading DuckDB tables into pql frames
//===--------------------------------------------------------------------===//

static pql::ColType MapType(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::BOOLEAN:
		return pql::ColType::BOOL;
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::UTINYINT:
	case LogicalTypeId::USMALLINT:
	case LogicalTypeId::UINTEGER:
	case LogicalTypeId::UBIGINT:
		return pql::ColType::INT64;
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
	case LogicalTypeId::DECIMAL:
		return pql::ColType::DOUBLE;
	case LogicalTypeId::DATE:
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_TZ:
	case LogicalTypeId::TIMESTAMP_SEC:
	case LogicalTypeId::TIMESTAMP_MS:
	case LogicalTypeId::TIMESTAMP_NS:
		return pql::ColType::TIMESTAMP;
	case LogicalTypeId::VARCHAR:
		return pql::ColType::CATEGORY;
	default:
		return pql::ColType::INVALID;
	}
}

// Pull one table into a frame by reading the DataChunk buffers directly.
// Columns are cast to canonical types inside DuckDB's vectorized engine, so the
// reader below handles exactly four physical layouts and never materializes a
// per-cell Value. Training needs the data resident (many epochs, random access
// by entity, time-sorted child indexes), so the bulk transfer is a typed
// memcpy out of the chunk rather than a per-value construction.
static pql::Frame LoadFrame(Connection &con, const std::string &table) {
	auto probe = con.Query("SELECT * FROM \"" + table + "\" LIMIT 0");
	if (probe->HasError()) {
		throw InvalidInputException("pql: cannot read table '%s': %s", table, probe->GetError());
	}
	pql::Frame frame;
	frame.name = table;
	const idx_t ncol = probe->ColumnCount();
	frame.columns.resize(ncol);
	std::string select;
	for (idx_t c = 0; c < ncol; c++) {
		const std::string cname = probe->ColumnName(c).GetIdentifierName();
		frame.columns[c].name = cname;
		frame.columns[c].type = MapType(probe->GetTypes()[c]);
		if (!select.empty()) {
			select += ", ";
		}
		const std::string q = "\"" + cname + "\"";
		switch (frame.columns[c].type) {
		case pql::ColType::CATEGORY:
			select += "CAST(" + q + " AS VARCHAR)";
			break;
		case pql::ColType::TIMESTAMP:
			select += "CAST(" + q + " AS TIMESTAMP)";
			break;
		case pql::ColType::DOUBLE:
			select += "CAST(" + q + " AS DOUBLE)";
			break;
		case pql::ColType::INT64:
		case pql::ColType::BOOL:
			select += "CAST(" + q + " AS BIGINT)";
			break;
		default:
			select += "NULL";
			break;
		}
	}
	auto result = con.Query("SELECT " + select + " FROM \"" + table + "\"");
	if (result->HasError()) {
		throw InvalidInputException("pql: cannot read table '%s': %s", table, result->GetError());
	}
	while (true) {
		auto chunk = result->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		const idx_t n = chunk->size();
		for (idx_t c = 0; c < ncol; c++) {
			pql::Column &dst = frame.columns[c];
			Vector &vec = chunk->data[c];
			vec.Flatten();
			auto &validity = FlatVector::Validity(vec);
			const size_t base = dst.valid.size();
			dst.valid.resize(base + n);
			dst.num.resize(base + n, 0.0);
			dst.code.resize(base + n, 0u);
			switch (dst.type) {
			case pql::ColType::CATEGORY: {
				const string_t *data = FlatVector::GetData<string_t>(vec);
				for (idx_t r = 0; r < n; r++) {
					const bool ok = validity.RowIsValid(r);
					dst.valid[base + r] = ok ? 1 : 0;
					if (ok) {
						dst.code[base + r] = dst.dict.Intern(data[r].GetString());
					}
				}
				break;
			}
			case pql::ColType::TIMESTAMP:
			case pql::ColType::INT64:
			case pql::ColType::BOOL: {
				const int64_t *data = FlatVector::GetData<int64_t>(vec);
				for (idx_t r = 0; r < n; r++) {
					const bool ok = validity.RowIsValid(r);
					dst.valid[base + r] = ok ? 1 : 0;
					dst.num[base + r] = ok ? double(data[r]) : 0.0;
				}
				break;
			}
			case pql::ColType::DOUBLE: {
				const double *data = FlatVector::GetData<double>(vec);
				for (idx_t r = 0; r < n; r++) {
					const bool ok = validity.RowIsValid(r);
					dst.valid[base + r] = ok ? 1 : 0;
					dst.num[base + r] = ok ? data[r] : 0.0;
				}
				break;
			}
			default:
				for (idx_t r = 0; r < n; r++) {
					dst.valid[base + r] = 0;
				}
				break;
			}
		}
		frame.nrows += n;
	}
	return frame;
}

static std::vector<std::string> ListTables(Connection &con) {
	std::vector<std::string> out;
	auto r = con.Query("SELECT table_name FROM duckdb_tables() WHERE NOT internal");
	if (r->HasError()) {
		return out;
	}
	while (true) {
		auto chunk = r->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t i = 0; i < chunk->size(); i++) {
			out.push_back(chunk->GetValue(0, i).ToString());
		}
	}
	return out;
}

// Foreign keys come from declared constraints when present, and otherwise from
// the <table>_id / <table>id naming convention. Declared keys win: an explicit
// schema should never be second-guessed.
static std::vector<pql::ForeignKey> DiscoverForeignKeys(Connection &con, const std::vector<std::string> &tables,
                                                        const pql::Database &db) {
	std::vector<pql::ForeignKey> fks;
	auto r = con.Query("SELECT table_name, constraint_column_names, referenced_table, "
	                   "referenced_column_names FROM duckdb_constraints() "
	                   "WHERE constraint_type = 'FOREIGN KEY'");
	if (!r->HasError()) {
		while (true) {
			auto chunk = r->Fetch();
			if (!chunk || chunk->size() == 0) {
				break;
			}
			for (idx_t i = 0; i < chunk->size(); i++) {
				const Value cols = chunk->GetValue(1, i);
				const Value refs = chunk->GetValue(3, i);
				auto cl = ListValue::GetChildren(cols);
				auto rl = ListValue::GetChildren(refs);
				if (cl.size() != 1 || rl.size() != 1) {
					continue; // composite keys are not modelled yet
				}
				pql::ForeignKey fk;
				fk.child_table = chunk->GetValue(0, i).ToString();
				fk.child_column = cl[0].ToString();
				fk.parent_table = chunk->GetValue(2, i).ToString();
				fk.parent_column = rl[0].ToString();
				fks.push_back(fk);
			}
		}
	}
	auto declared = [&](const std::string &t, const std::string &c) {
		for (auto &fk : fks) {
			if (pql::ToUpper(fk.child_table) == pql::ToUpper(t) && pql::ToUpper(fk.child_column) == pql::ToUpper(c)) {
				return true;
			}
		}
		return false;
	};
	for (const auto &t : tables) {
		const int ti = db.Find(t);
		if (ti < 0) {
			continue;
		}
		for (const auto &col : db.tables[(size_t)ti].columns) {
			const std::string up = pql::ToUpper(col.name);
			if (up.size() < 3 || up == "ID" || declared(t, col.name)) {
				continue;
			}
			std::string stem;
			if (up.size() > 3 && up.compare(up.size() - 3, 3, "_ID") == 0) {
				stem = up.substr(0, up.size() - 3);
			} else if (up.compare(up.size() - 2, 2, "ID") == 0) {
				stem = up.substr(0, up.size() - 2);
			} else {
				continue;
			}
			for (const auto &other : tables) {
				if (pql::ToUpper(other) == pql::ToUpper(t)) {
					continue;
				}
				std::string ot = pql::ToUpper(other);
				std::string singular = ot;
				if (singular.size() > 1 && singular.back() == 'S') {
					singular.pop_back();
				}
				if (ot != stem && singular != stem) {
					continue;
				}
				const int oi = db.Find(other);
				if (oi < 0) {
					continue;
				}
				// Point at the other table's own "id" column when it has one.
				const int idc = db.tables[(size_t)oi].Find("id");
				if (idc < 0) {
					continue;
				}
				pql::ForeignKey fk;
				fk.child_table = t;
				fk.child_column = col.name;
				fk.parent_table = other;
				fk.parent_column = db.tables[(size_t)oi].columns[(size_t)idc].name;
				fks.push_back(fk);
				break;
			}
		}
	}
	return fks;
}

// Column names a filter tree mentions, so pruning never drops one.
static void CollectFilterColumns(const pql::FilterNode *f, std::set<std::string> &out) {
	if (!f) {
		return;
	}
	if (f->kind == pql::FilterNode::Kind::CMP) {
		if (!f->prediction) {
			out.insert(pql::ToUpper(f->ref.name));
		}
		return;
	}
	for (const auto &c : f->children) {
		CollectFilterColumns(c.get(), out);
	}
}

// A date written as a string parsed to 0 (1970-01-01), which silently made
// SPLIT boundaries meaningless, anchors epoch-zero, and timestamp filters match
// nothing. Resolve them through DuckDB's own parser before anything reads them.
static bool ParseTimestampLiteral(const std::string &text, double &micros_out) {
	Value v(text);
	string err;
	auto converted = v.DefaultTryCastAs(LogicalType::TIMESTAMP, &err);
	if (!converted.has_value() || converted->IsNull()) {
		return false;
	}
	micros_out = double(Timestamp::GetEpochMicroSeconds(converted->GetValue<timestamp_t>()));
	return true;
}

static void ResolveTemporalLiteral(pql::Literal &lit, const char *what) {
	if (lit.kind != pql::Literal::Kind::STRING) {
		return;
	}
	double micros = 0;
	if (!ParseTimestampLiteral(lit.text, micros)) {
		throw InvalidInputException("pql: %s value '%s' is not a timestamp", what, lit.text);
	}
	lit.kind = pql::Literal::Kind::NUMBER;
	lit.number = micros;
}

struct TableSchema {
	std::string schema; // the SQL schema it lives in, "main" unless said otherwise
	std::string name;
	std::vector<std::string> columns;
	std::vector<pql::ColType> types;

	// How to name it in a query. PQL itself refers to tables by their bare name,
	// which is why two schemas holding the same one has to be resolved before
	// anything is read.
	std::string Qualified() const {
		return "\"" + schema + "\".\"" + name + "\"";
	}
};

// One catalog query: names and types for everything, no data touched.
static std::vector<TableSchema> LoadSchema(Connection &con) {
	std::vector<TableSchema> out;
	// Grouped by schema AND name. Grouping by name alone merged two same-named
	// tables from different schemas into one entry carrying both column lists,
	// and the SELECT built from it named columns that were not there.
	auto r = con.Query("SELECT t.schema_name, t.table_name, c.column_name, c.data_type "
	                   "FROM duckdb_tables() t JOIN duckdb_columns() c "
	                   "  ON c.table_oid = t.table_oid "
	                   "WHERE NOT t.internal "
	                   "ORDER BY t.schema_name, t.table_name, c.column_index");
	if (r->HasError()) {
		return out;
	}
	while (true) {
		auto chunk = r->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t i = 0; i < chunk->size(); i++) {
			const std::string sn = chunk->GetValue(0, i).ToString();
			const std::string tn = chunk->GetValue(1, i).ToString();
			const std::string cn = chunk->GetValue(2, i).ToString();
			const std::string ty = pql::ToUpper(chunk->GetValue(3, i).ToString());
			if (out.empty() || out.back().name != tn || out.back().schema != sn) {
				out.push_back(TableSchema {sn, tn, {}, {}});
			}
			pql::ColType t = pql::ColType::INVALID;
			// Composite types first. Matching on a substring alone read BIGINT[] and
			// STRUCT(a INTEGER, ...) and INTERVAL as integers, because all three
			// contain "INT", and the cast that followed failed and took the whole
			// table with it: one list column anywhere made PQL unusable on it.
			const bool composite = ty.find('[') != std::string::npos || ty.rfind("STRUCT", 0) == 0 ||
			                       ty.rfind("MAP", 0) == 0 || ty.rfind("UNION", 0) == 0 || ty.rfind("LIST", 0) == 0 ||
			                       ty.rfind("ARRAY", 0) == 0 || ty.rfind("INTERVAL", 0) == 0;
			if (composite) {
				t = pql::ColType::INVALID; // not a quantity and not a label; skipped
			} else if (ty.rfind("ENUM", 0) == 0 || ty == "UUID") {
				// An enum is matched before anything reads its value list, which can
				// contain any word ("point" is an INT); a UUID is a text key.
				t = pql::ColType::CATEGORY;
			} else if (ty.find("TIMESTAMP") != std::string::npos || ty.rfind("DATE", 0) == 0) {
				t = pql::ColType::TIMESTAMP;
			} else if (ty.find("BOOLEAN") != std::string::npos) {
				t = pql::ColType::BOOL;
			} else if (ty.find("HUGEINT") != std::string::npos || ty.find("VARINT") != std::string::npos) {
				// Wider than int64: a BIGINT cast of one large value fails the whole
				// load, and a DOUBLE holds the magnitude.
				t = pql::ColType::DOUBLE;
			} else if (ty.find("DOUBLE") != std::string::npos || ty.find("FLOAT") != std::string::npos ||
			           ty.find("DECIMAL") != std::string::npos || ty.find("REAL") != std::string::npos) {
				t = pql::ColType::DOUBLE;
			} else if (ty.find("INT") != std::string::npos) {
				t = pql::ColType::INT64;
			} else if (ty.find("VARCHAR") != std::string::npos || ty.find("CHAR") != std::string::npos ||
			           ty.find("TEXT") != std::string::npos) {
				t = pql::ColType::CATEGORY;
			}
			out.back().columns.push_back(cn);
			out.back().types.push_back(t);
		}
	}
	return out;
}

// Load one table, restricted to the columns that can matter. Values are read
// straight out of the DataChunk buffers; the SELECT list is the pruning.
static pql::Frame LoadFrameColumns(Connection &con, const TableSchema &schema, const std::vector<size_t> &keep) {
	pql::Frame frame;
	frame.name = schema.name;
	frame.columns.resize(keep.size());
	std::string select;
	for (size_t k = 0; k < keep.size(); k++) {
		const size_t c = keep[k];
		frame.columns[k].name = schema.columns[c];
		frame.columns[k].type = schema.types[c];
		if (!select.empty()) {
			select += ", ";
		}
		const std::string q = "\"" + schema.columns[c] + "\"";
		switch (schema.types[c]) {
		case pql::ColType::CATEGORY:
			select += "CAST(" + q + " AS VARCHAR)";
			break;
		case pql::ColType::TIMESTAMP:
			select += "CAST(" + q + " AS TIMESTAMP)";
			break;
		case pql::ColType::DOUBLE:
			select += "CAST(" + q + " AS DOUBLE)";
			break;
		default:
			select += "CAST(" + q + " AS BIGINT)";
			break;
		}
	}
	if (select.empty()) {
		return frame;
	}
	{
		// Sized once: growing three vectors per column chunk by chunk copies the
		// whole column at every doubling and briefly holds it twice.
		auto count = con.Query("SELECT count(*) FROM " + schema.Qualified());
		if (count && !count->HasError()) {
			auto ch = count->Fetch();
			if (ch && ch->size() > 0) {
				const size_t expect = (size_t)ch->GetValue(0, 0).GetValue<int64_t>();
				for (auto &col : frame.columns) {
					col.valid.reserve(expect);
					col.num.reserve(expect);
					col.code.reserve(expect);
				}
			}
		}
	}
	auto result = con.Query("SELECT " + select + " FROM " + schema.Qualified());
	if (result->HasError()) {
		throw InvalidInputException("pql: cannot read table '%s': %s", schema.name, result->GetError());
	}
	// DuckDB's 'infinity' and '-infinity' timestamps sit at the ends of int64.
	// They are finite as doubles, so nothing downstream would treat them as
	// missing, and casting one back to int64 for the anchor column is undefined.
	auto finite_ts = [](int64_t micros) {
		return micros < INT64_MAX - 1024 && micros > -(INT64_MAX - 1024);
	};
	while (true) {
		auto chunk = result->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		const idx_t n = chunk->size();
		for (idx_t c = 0; c < frame.columns.size(); c++) {
			pql::Column &dst = frame.columns[c];
			Vector &vec = chunk->data[c];
			vec.Flatten();
			auto &validity = FlatVector::Validity(vec);
			const size_t base = dst.valid.size();
			dst.valid.resize(base + n);
			dst.num.resize(base + n, 0.0);
			dst.code.resize(base + n, 0u);
			if (dst.type == pql::ColType::CATEGORY) {
				const string_t *data = FlatVector::GetData<string_t>(vec);
				for (idx_t r = 0; r < n; r++) {
					const bool ok = validity.RowIsValid(r);
					dst.valid[base + r] = ok ? 1 : 0;
					if (ok) {
						dst.code[base + r] = dst.dict.Intern(data[r].GetString());
					}
				}
			} else if (dst.type == pql::ColType::DOUBLE) {
				const double *data = FlatVector::GetData<double>(vec);
				for (idx_t r = 0; r < n; r++) {
					const bool ok = validity.RowIsValid(r);
					dst.valid[base + r] = ok ? 1 : 0;
					dst.num[base + r] = ok ? data[r] : 0.0;
				}
			} else {
				const int64_t *data = FlatVector::GetData<int64_t>(vec);
				const bool ts = dst.type == pql::ColType::TIMESTAMP;
				for (idx_t r = 0; r < n; r++) {
					const bool ok = validity.RowIsValid(r) && (!ts || finite_ts(data[r]));
					dst.valid[base + r] = ok ? 1 : 0;
					dst.num[base + r] = ok ? double(data[r]) : 0.0;
				}
			}
		}
		frame.nrows += n;
	}
	return frame;
}

// Foreign keys straight from the catalog plus the <table>_id convention,
// computed on names alone so nothing has to be read to decide what to read.
static std::vector<pql::ForeignKey> ForeignKeysFromSchema(Connection &con, const std::vector<TableSchema> &schema) {
	std::vector<pql::ForeignKey> fks;
	auto r = con.Query("SELECT table_name, constraint_column_names, referenced_table, "
	                   "referenced_column_names FROM duckdb_constraints() "
	                   "WHERE constraint_type = 'FOREIGN KEY'");
	if (!r->HasError()) {
		while (true) {
			auto chunk = r->Fetch();
			if (!chunk || chunk->size() == 0) {
				break;
			}
			for (idx_t i = 0; i < chunk->size(); i++) {
				auto cl = ListValue::GetChildren(chunk->GetValue(1, i));
				auto rl = ListValue::GetChildren(chunk->GetValue(3, i));
				if (cl.size() != 1 || rl.size() != 1) {
					continue;
				}
				pql::ForeignKey fk;
				fk.child_table = chunk->GetValue(0, i).ToString();
				fk.child_column = cl[0].ToString();
				fk.parent_table = chunk->GetValue(2, i).ToString();
				fk.parent_column = rl[0].ToString();
				fks.push_back(fk);
			}
		}
	}
	auto find_col = [&](const TableSchema &t, const std::string &up) -> int {
		for (size_t i = 0; i < t.columns.size(); i++) {
			if (pql::ToUpper(t.columns[i]) == up) {
				return (int)i;
			}
		}
		return -1;
	};
	for (const auto &t : schema) {
		for (const auto &col : t.columns) {
			const std::string up = pql::ToUpper(col);
			if (up.size() < 3 || up == "ID") {
				continue;
			}
			bool already = false;
			for (const auto &fk : fks) {
				if (pql::ToUpper(fk.child_table) == pql::ToUpper(t.name) && pql::ToUpper(fk.child_column) == up) {
					already = true;
					break;
				}
			}
			if (already) {
				continue;
			}
			std::string stem;
			if (up.size() > 3 && up.compare(up.size() - 3, 3, "_ID") == 0) {
				stem = up.substr(0, up.size() - 3);
			} else if (up.compare(up.size() - 2, 2, "ID") == 0) {
				stem = up.substr(0, up.size() - 2);
			} else {
				continue;
			}
			for (const auto &other : schema) {
				if (pql::ToUpper(other.name) == pql::ToUpper(t.name)) {
					continue;
				}
				const std::string ot = pql::ToUpper(other.name);
				// Every spelling the table's name might have been singularised to,
				// tried together rather than picking one rule. categories -> category
				// needs -ies -> -y; boxes -> box and addresses -> address need -es
				// dropped whole, which the single trailing -s rule turned into "boxe"
				// and "addresse" and so linked nothing.
				std::vector<std::string> cands;
				cands.push_back(ot);
				if (ot.size() > 3 && ot.compare(ot.size() - 3, 3, "IES") == 0) {
					cands.push_back(ot.substr(0, ot.size() - 3) + "Y");
				}
				if (ot.size() > 2 && ot.compare(ot.size() - 2, 2, "ES") == 0) {
					cands.push_back(ot.substr(0, ot.size() - 2));
				}
				if (ot.size() > 1 && ot.back() == 'S') {
					cands.push_back(ot.substr(0, ot.size() - 1));
				}
				bool matches = false;
				for (const auto &c : cands) {
					if (c == stem) {
						matches = true;
						break;
					}
				}
				if (!matches) {
					continue;
				}
				// The parent key is usually spelled the same as the referencing
				// column (products.product_id), and only sometimes plain "id".
				// Checking only for "id" missed every key in a <table>_id schema.
				int idc = find_col(other, up);
				if (idc < 0) {
					idc = find_col(other, "ID");
				}
				if (idc < 0) {
					continue;
				}
				pql::ForeignKey fk;
				fk.child_table = t.name;
				fk.child_column = col;
				fk.parent_table = other.name;
				fk.parent_column = other.columns[(size_t)idc];
				fks.push_back(fk);
				break;
			}
		}
	}
	return fks;
}

// Walk a filter tree and convert string literals compared against a TIMESTAMP
// column into microseconds, so `WHERE as_of = '2026-04-01'` means what it reads.
static void ResolveFilterTimestamps(pql::FilterNode *f, const TableSchema *schema) {
	if (!f || !schema) {
		return;
	}
	if (f->kind != pql::FilterNode::Kind::CMP) {
		for (auto &c : f->children) {
			ResolveFilterTimestamps(c.get(), schema);
		}
		return;
	}
	if (f->prediction) {
		return; // compares the model's answer, a number
	}
	const std::string up = pql::ToUpper(f->ref.name);
	for (size_t i = 0; i < schema->columns.size(); i++) {
		if (pql::ToUpper(schema->columns[i]) != up) {
			continue;
		}
		if (schema->types[i] == pql::ColType::TIMESTAMP) {
			for (auto &lit : f->values) {
				ResolveTemporalLiteral(lit, "timestamp comparison");
			}
		}
		return;
	}
}

static void ResolveExprTimestamps(pql::Expr *e, const TableSchema *schema) {
	if (!e) {
		return;
	}
	for (auto &w : e->when) {
		ResolveFilterTimestamps(w.get(), schema);
	}
	for (auto &a : e->args) {
		ResolveExprTimestamps(a.get(), schema);
	}
}

static void ResolveAggregateTimestamps(pql::OptAggregate &a, const TableSchema *schema) {
	ResolveFilterTimestamps(a.filter.get(), schema);
	ResolveExprTimestamps(a.expr.get(), schema);
}

static const TableSchema *FindSchema(const std::vector<TableSchema> &schema, const std::string &name) {
	for (const auto &t : schema) {
		if (pql::ToUpper(t.name) == pql::ToUpper(name)) {
			return &t;
		}
	}
	return nullptr;
}

static pql::Database LoadDatabase(ClientContext &context, const pql::Statement &stmt,
                                  const pql::Model *model = nullptr) {
	Connection con(DatabaseInstance::GetDatabase(context));
	// Training is a function of row order (split, shuffle, minibatches), and a
	// parallel scan hands rows back in whichever order its pipelines finish
	// unless insertion order is preserved. This connection is ours alone, so the
	// setting reaches nothing else.
	{
		auto set = con.Query("SET preserve_insertion_order = true");
		if (set->HasError()) {
			throw InvalidInputException("pql: cannot pin the scan order: %s", set->GetError());
		}
	}
	std::vector<TableSchema> schema = LoadSchema(con);
	{
		// PQL names tables without a schema, so a bare name has to mean one table.
		// Prefer the session's own schema, the way an unqualified name resolves in
		// SQL; take a unique match elsewhere; refuse when it is genuinely ambiguous
		// rather than picking whichever the catalog listed first.
		std::string current = "main";
		auto cs = con.Query("SELECT current_schema()");
		if (cs && !cs->HasError()) {
			auto ch = cs->Fetch();
			if (ch && ch->size() > 0) {
				current = ch->GetValue(0, 0).ToString();
			}
		}
		std::map<std::string, std::vector<size_t>> by_name;
		for (size_t i = 0; i < schema.size(); i++) {
			by_name[pql::ToUpper(schema[i].name)].push_back(i);
		}
		std::vector<TableSchema> resolved;
		for (auto &kv : by_name) {
			if (kv.second.size() == 1) {
				resolved.push_back(schema[kv.second[0]]);
				continue;
			}
			int pick = -1;
			for (size_t idx : kv.second) {
				if (pql::ToUpper(schema[idx].schema) == pql::ToUpper(current)) {
					pick = (int)idx;
					break;
				}
			}
			if (pick >= 0) {
				resolved.push_back(schema[(size_t)pick]);
				continue;
			}
			// Only a problem if the statement actually wants this table; recorded
			// here and reported below, once we know what it asked for.
			TableSchema amb = schema[kv.second[0]];
			amb.columns.clear();
			amb.types.clear();
			amb.schema.clear(); // empty schema marks it unresolvable
			resolved.push_back(amb);
		}
		schema.swap(resolved);
	}
	const std::vector<pql::ForeignKey> all_fks = ForeignKeysFromSchema(con, schema);

	auto same = [](const std::string &a, const std::string &b) {
		return pql::ToUpper(a) == pql::ToUpper(b);
	};
	// Only the entity, its children, and the target can influence the model, so
	// nothing else is read at all.
	std::set<std::string> want;
	want.insert(pql::ToUpper(stmt.entity_table));
	// ASSIGN places the entity's rows on the rows of another table; that table
	// is read whole, like the entity, since its text columns take part in ONLY IF.
	const std::string resource_up = stmt.kind == pql::StmtKind::OPTIMIZE && stmt.optimize.Assigning()
	                                    ? pql::ToUpper(stmt.optimize.assign.resources.qualifier)
	                                    : std::string();
	if (!resource_up.empty()) {
		want.insert(resource_up);
	}
	if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
		want.insert(pql::ToUpper(stmt.target.target_table));
	}
	for (const auto &fk : all_fks) {
		if (same(fk.parent_table, stmt.entity_table)) {
			want.insert(pql::ToUpper(fk.child_table));
		}
	}
	// History through a parent: the tables the entity points at and their
	// children, so a panel row reads its customer's transactions without the
	// history being copied per row.
	for (const auto &fk : all_fks) {
		if (!same(fk.child_table, stmt.entity_table) || same(fk.parent_table, stmt.entity_table)) {
			continue;
		}
		want.insert(pql::ToUpper(fk.parent_table));
		for (const auto &fk2 : all_fks) {
			if (same(fk2.parent_table, fk.parent_table) && !same(fk2.child_table, stmt.entity_table)) {
				want.insert(pql::ToUpper(fk2.child_table));
			}
		}
	}
	// HOPS = 2: a child row's other parents are read too (a visit's ad, a
	// result's race), so their columns can be averaged over the entity's history.
	const int hops = (int)(model ? model->spec_stmt.options.Num("HOPS", 1) : stmt.options.Num("HOPS", 1));
	if (hops >= 2) {
		std::set<std::string> far;
		for (const auto &fk : all_fks) {
			if (want.count(pql::ToUpper(fk.child_table)) && !same(fk.child_table, stmt.entity_table)) {
				far.insert(pql::ToUpper(fk.parent_table));
			}
		}
		want.insert(far.begin(), far.end());
	}
	// A child with no timestamp of its own is dated through a foreign key
	// (line_items are dated by their transaction), so the table holding that
	// clock has to be loaded even though it is not itself a child of the entity.
	auto has_time = [&](const TableSchema &t) {
		for (size_t i = 0; i < t.types.size(); i++) {
			if (t.types[i] == pql::ColType::TIMESTAMP) {
				return true;
			}
		}
		for (const auto &c : t.columns) {
			const std::string up = pql::ToUpper(c);
			if (up.find("DATE") != std::string::npos || up.find("TIME") != std::string::npos) {
				return true;
			}
		}
		return false;
	};
	{
		std::set<std::string> clock_tables;
		for (const auto &w : want) {
			const TableSchema *ct = FindSchema(schema, w);
			if (!ct || has_time(*ct)) {
				continue;
			}
			for (const auto &fk : all_fks) {
				if (pql::ToUpper(fk.child_table) != w) {
					continue;
				}
				const TableSchema *pt = FindSchema(schema, fk.parent_table);
				if (pt && has_time(*pt)) {
					clock_tables.insert(pql::ToUpper(fk.parent_table));
				}
			}
		}
		want.insert(clock_tables.begin(), clock_tables.end());
	}
	if (!stmt.graph_tables.empty()) {
		std::set<std::string> allow;
		allow.insert(pql::ToUpper(stmt.entity_table));
		if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
			allow.insert(pql::ToUpper(stmt.target.target_table));
		}
		for (const auto &g : stmt.graph_tables) {
			allow.insert(pql::ToUpper(g));
		}
		std::set<std::string> pruned;
		for (const auto &w : want) {
			if (allow.count(w)) {
				pruned.insert(w);
			}
		}
		want.swap(pruned);
	}

	std::set<std::string> filter_cols;
	CollectFilterColumns(stmt.filter.get(), filter_cols);
	CollectFilterColumns(stmt.target.filter.get(), filter_cols);
	if (!stmt.anchor.name.empty()) {
		filter_cols.insert(pql::ToUpper(stmt.anchor.name));
	}
	if (!stmt.target.ref.name.empty()) {
		filter_cols.insert(pql::ToUpper(stmt.target.ref.name));
	}

	const std::string entity_up = pql::ToUpper(stmt.entity_table);

	// HOPS = 2 also reads the short text columns of those tables (a status, a
	// phase), as shares. Which ones: at TRAIN, those with few distinct values; at
	// PREDICT, exactly the ones the model was built on, whatever they hold now.
	std::set<std::string> text_cols; // "TABLE.COLUMN", upper case
	if (hops >= 2 && model) {
		for (const auto &la : model->features.link_aggs) {
			for (size_t m = 0; m < la.mean_names.size(); m++) {
				if (!la.mean_cat[m].empty()) {
					const std::string tn = la.mean_hop_table[m].empty() ? la.child_table : la.mean_hop_table[m];
					text_cols.insert(pql::ToUpper(tn) + "." + pql::ToUpper(la.mean_names[m]));
				}
			}
		}
	} else if (hops >= 2) {
		for (const auto &t : schema) {
			const std::string tup = pql::ToUpper(t.name);
			if (t.schema.empty() || !want.count(tup) || tup == entity_up) {
				continue;
			}
			std::string select;
			std::vector<size_t> cols;
			for (size_t c = 0; c < t.columns.size(); c++) {
				if (t.types[c] == pql::ColType::CATEGORY) {
					select += std::string(select.empty() ? "" : ", ") + "approx_count_distinct(" +
					          pql::QuoteIdent(t.columns[c]) + ")";
					cols.push_back(c);
				}
			}
			if (cols.empty()) {
				continue;
			}
			auto res = con.Query("SELECT " + select + " FROM " + t.Qualified());
			if (!res || res->HasError()) {
				continue;
			}
			auto chunk = res->Fetch();
			if (!chunk || chunk->size() == 0) {
				continue;
			}
			for (size_t k = 0; k < cols.size(); k++) {
				const Value v = chunk->GetValue(k, 0);
				if (!v.IsNull() && v.GetValue<int64_t>() <= 32) {
					text_cols.insert(tup + "." + pql::ToUpper(t.columns[cols[k]]));
				}
			}
		}
	}

	pql::Database db;
	for (const auto &t : schema) {
		if (t.schema.empty() || !want.count(pql::ToUpper(t.name))) {
			continue;
		}
		// The entity's own text columns are features, so they are read. Elsewhere a
		// text column is still only read when a filter or a key names it.
		bool is_entity = pql::ToUpper(t.name) == entity_up || pql::ToUpper(t.name) == resource_up;
		if (!is_entity && hops >= 2) {
			// A table the entity points at describes the entity's rows (see below),
			// so its text is read like the entity's own.
			for (const auto &fk : all_fks) {
				if (same(fk.child_table, stmt.entity_table) && same(fk.parent_table, t.name)) {
					is_entity = true;
					break;
				}
			}
		}
		std::vector<size_t> keep;
		for (size_t c = 0; c < t.columns.size(); c++) {
			const pql::ColType ty = t.types[c];
			if (ty == pql::ColType::INVALID) {
				continue;
			}
			const std::string up = pql::ToUpper(t.columns[c]);
			bool needed = ty != pql::ColType::CATEGORY || is_entity;
			if (!needed && text_cols.count(pql::ToUpper(t.name) + "." + up)) {
				needed = true;
			}
			if (!needed && filter_cols.count(up)) {
				needed = true;
			}
			if (!needed) {
				for (const auto &fk : all_fks) {
					if ((same(fk.child_table, t.name) && pql::ToUpper(fk.child_column) == up) ||
					    (same(fk.parent_table, t.name) && pql::ToUpper(fk.parent_column) == up)) {
						needed = true;
						break;
					}
				}
			}
			if (needed) {
				keep.push_back(c);
			}
		}
		db.tables.push_back(LoadFrameColumns(con, t, keep));
	}
	for (const auto &t : schema) {
		if (!t.schema.empty() || !want.count(pql::ToUpper(t.name))) {
			continue;
		}
		throw InvalidInputException("pql: '%s' exists in more than one schema and none of them is the current one. "
		                            "SET schema to the one you mean, or rename so the name is unique",
		                            t.name);
	}
	if (db.Find(stmt.entity_table) < 0) {
		throw InvalidInputException("pql: entity table '%s' not found", stmt.entity_table);
	}
	for (const auto &fk : all_fks) {
		if (db.Find(fk.child_table) >= 0 && db.Find(fk.parent_table) >= 0) {
			db.fks.push_back(fk);
		}
	}
	// HOPS = 2: a row that points at a parent is described by the parent's columns
	// as well as its own. A panel row about customer 42 is a row about a customer
	// in Lyon on the premium plan, and saying so should not take a join written by
	// hand. The parent's columns are copied onto the entity under their own names;
	// one the entity already has is left alone. A key the parent holds to a third
	// table comes along as a key, so the row also belongs to the customer's region.
	if (hops >= 2) {
		const int ei = db.Find(stmt.entity_table);
		std::vector<pql::ForeignKey> carried;
		for (const auto &fk : all_fks) {
			const int pi = db.Find(fk.parent_table);
			if (!same(fk.child_table, stmt.entity_table) || same(fk.parent_table, stmt.entity_table) || pi < 0) {
				continue;
			}
			pql::Frame &ent = db.tables[(size_t)ei];
			const pql::Frame &par = db.tables[(size_t)pi];
			const int ck = ent.Find(fk.child_column), pk = par.Find(fk.parent_column);
			if (ck < 0 || pk < 0) {
				continue;
			}
			const pql::Column &ckc = ent.columns[(size_t)ck];
			const pql::Column &pkc = par.columns[(size_t)pk];
			const bool text_key = ckc.type == pql::ColType::CATEGORY && pkc.type == pql::ColType::CATEGORY;
			if (!text_key && (ckc.type == pql::ColType::CATEGORY || pkc.type == pql::ColType::CATEGORY)) {
				continue;
			}
			std::vector<uint32_t> at(ent.nrows, UINT32_MAX);
			if (text_key) {
				std::unordered_map<std::string, uint32_t> rows;
				for (size_t r = 0; r < par.nrows; r++) {
					if (pkc.valid[r]) {
						rows.emplace(pkc.dict.values[pkc.code[r]], (uint32_t)r);
					}
				}
				for (size_t r = 0; r < ent.nrows; r++) {
					if (ckc.valid[r]) {
						auto it = rows.find(ckc.dict.values[ckc.code[r]]);
						if (it != rows.end()) {
							at[r] = it->second;
						}
					}
				}
			} else {
				std::unordered_map<int64_t, uint32_t> rows;
				rows.reserve(par.nrows * 2);
				for (size_t r = 0; r < par.nrows; r++) {
					if (pkc.valid[r]) {
						rows.emplace(pql::NumericKey(pkc.num[r]), (uint32_t)r);
					}
				}
				for (size_t r = 0; r < ent.nrows; r++) {
					if (ckc.valid[r]) {
						auto it = rows.find(pql::NumericKey(ckc.num[r]));
						if (it != rows.end()) {
							at[r] = it->second;
						}
					}
				}
			}
			const size_t npar_cols = par.columns.size();
			for (size_t c = 0; c < npar_cols; c++) {
				const pql::Column &pc = db.tables[(size_t)pi].columns[c];
				// The parent's clocks stay behind: a second timestamp on the entity
				// would compete with its anchor, and none of them is a feature.
				if ((int)c == pk || pc.type == pql::ColType::TIMESTAMP || pc.type == pql::ColType::INVALID ||
				    db.tables[(size_t)ei].Find(pc.name) >= 0) {
					continue;
				}
				pql::Column nc;
				nc.name = pc.name;
				nc.type = pc.type;
				nc.dict = pc.dict;
				const size_t n = db.tables[(size_t)ei].nrows;
				nc.valid.assign(n, 0);
				if (!pc.num.empty()) {
					nc.num.assign(n, 0.0);
				}
				if (!pc.code.empty()) {
					nc.code.assign(n, 0u);
				}
				for (size_t r = 0; r < n; r++) {
					const uint32_t src = at[r];
					if (src == UINT32_MAX || !pc.valid[src]) {
						continue;
					}
					nc.valid[r] = 1;
					if (!pc.num.empty()) {
						nc.num[r] = pc.num[src];
					}
					if (!pc.code.empty()) {
						nc.code[r] = pc.code[src];
					}
				}
				for (const auto &fk2 : all_fks) {
					if (same(fk2.child_table, fk.parent_table) &&
					    pql::ToUpper(fk2.child_column) == pql::ToUpper(pc.name) && db.Find(fk2.parent_table) >= 0 &&
					    !same(fk2.parent_table, stmt.entity_table)) {
						pql::ForeignKey up = fk2;
						up.child_table = db.tables[(size_t)ei].name;
						carried.push_back(up);
					}
				}
				db.tables[(size_t)ei].columns.push_back(std::move(nc));
			}
		}
		db.fks.insert(db.fks.end(), carried.begin(), carried.end());
	}
	db.BuildLinks(stmt.graph_tables);
	return db;
}

//===--------------------------------------------------------------------===//
// pql_exec table function
//===--------------------------------------------------------------------===//

struct PqlBindData : public TableFunctionData {
	vector<Identifier> names;
	vector<LogicalType> types;
	// Result rows are produced during bind and replayed by PqlScan. They go
	// into DuckDB's own columnar row store as they are emitted: kept as a
	// std::vector<Value> per row they cost about ten times their payload (a heap
	// block plus ~64 bytes per cell), which for a PREDICT over millions of
	// entities was more memory than the frames and the dataset together.
	unique_ptr<ColumnDataCollection> rows;
	DataChunk staging;
	idx_t staged = 0;

	// Once the output types are known and before the first Emit.
	void Begin(ClientContext &context) {
		rows = make_uniq<ColumnDataCollection>(context, types);
		staging.Destroy();
		staging.Initialize(Allocator::Get(context), types);
		staged = 0;
	}
	void Emit(const std::vector<Value> &row) {
		for (idx_t c = 0; c < row.size() && c < staging.ColumnCount(); c++) {
			staging.data[c].SetValue(staged, row[c]);
		}
		if (++staged == STANDARD_VECTOR_SIZE) {
			Flush();
		}
	}
	// After the last Emit; a partial staging chunk is appended here.
	void Flush() {
		if (!rows || staged == 0) {
			return;
		}
		staging.SetCardinalityUnsafe(staged);
		rows->Append(staging);
		staging.Reset();
		staged = 0;
	}
};

struct PqlGlobalState : public GlobalTableFunctionState {
	ColumnDataScanState scan;
	bool started = false;
};

// InterruptCheck evaluates the deadline only every 256th call and training calls
// this once per epoch, so max_execution_time is checked here directly.
static void CheckCancelled(ClientContext &context) {
	context.InterruptCheck();
	if (!context.query_deadline.IsValid()) {
		return;
	}
	using namespace std::chrono;
	const auto now = NumericCast<idx_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
	if (now >= context.query_deadline.GetIndex()) {
		throw InterruptException("Query exceeded maximum execution time");
	}
}

// The key column echoed beside every prediction, in its own type. A NULL key
// stays NULL rather than turning into 0 or the empty string.
static LogicalType KeyLogicalType(const pql::Column &kc) {
	switch (kc.type) {
	case pql::ColType::CATEGORY:
		return LogicalType::VARCHAR;
	case pql::ColType::DOUBLE:
		return LogicalType::DOUBLE;
	case pql::ColType::TIMESTAMP:
		return LogicalType::TIMESTAMP;
	default:
		return LogicalType::BIGINT;
	}
}

static Value KeyValue(const pql::Column &kc, size_t row) {
	if (row >= kc.valid.size() || !kc.valid[row]) {
		return Value(KeyLogicalType(kc));
	}
	switch (kc.type) {
	case pql::ColType::CATEGORY: {
		const uint32_t code = kc.code[row];
		return Value(code < kc.dict.values.size() ? kc.dict.values[code] : std::string());
	}
	case pql::ColType::DOUBLE:
		return Value::DOUBLE(kc.num[row]);
	case pql::ColType::TIMESTAMP:
		return Value::TIMESTAMP(timestamp_t((int64_t)kc.num[row]));
	default:
		return Value::BIGINT((int64_t)kc.num[row]);
	}
}

// The column that identifies an entity row in a result, so it can be joined
// back: "id", else "<singular>_id", else any declared parent key on the table.
static int EntityKeyColumn(const pql::Database &db, const pql::Frame &entity) {
	int key_col = entity.Find("id");
	if (key_col < 0) {
		std::string sing = entity.name;
		if (sing.size() > 1 && (sing.back() == 's' || sing.back() == 'S')) {
			sing.pop_back();
		}
		key_col = entity.Find(sing + "_id");
	}
	if (key_col < 0) {
		for (const auto &fk : db.fks) {
			if (pql::ToUpper(fk.parent_table) == pql::ToUpper(entity.name)) {
				key_col = entity.Find(fk.parent_column);
				break;
			}
		}
	}
	return key_col;
}

static void RunTrain(ClientContext &context, pql::Statement &stmt, PqlBindData &bind) {
	// Checked before any work, not after: refusing at the end would mean the user
	// waited for a model that is then thrown away.
	if (!stmt.or_replace) {
		auto entry = GetRegistryEntry(context);
		std::lock_guard<std::mutex> guard(entry->lock);
		if (entry->registry.Get(stmt.model)) {
			throw InvalidInputException(
			    "pql: a model named '%s' already exists. Use TRAIN OR REPLACE MODEL to replace it, "
			    "or DROP MODEL %s first",
			    stmt.model, stmt.model);
		}
	}
	pql::Database db = LoadDatabase(context, stmt);
	pql::Model model;
	model.name = stmt.model;
	auto rep = pql::TrainModel(db, stmt, model, [&context]() { CheckCancelled(context); });
	{
		auto entry = GetRegistryEntry(context);
		std::lock_guard<std::mutex> guard(entry->lock);
		entry->registry.Put(stmt.model, std::move(model));
	}
	bind.names = {Identifier("model"),     Identifier("target"),    Identifier("train_rows"), Identifier("val_rows"),
	              Identifier("test_rows"), Identifier("positives"), Identifier("metric"),     Identifier("val"),
	              Identifier("test"),      Identifier("pr_auc"),    Identifier("baseline"),   Identifier("censored"),
	              Identifier("no_anchor"), Identifier("features"),  Identifier("epochs")};
	bind.types = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT,  LogicalType::BIGINT,
	              LogicalType::BIGINT,  LogicalType::BIGINT,  LogicalType::VARCHAR, LogicalType::DOUBLE,
	              LogicalType::DOUBLE,  LogicalType::DOUBLE,  LogicalType::DOUBLE,  LogicalType::BIGINT,
	              LogicalType::BIGINT,  LogicalType::BIGINT,  LogicalType::BIGINT};
	bind.Begin(context);
	// An undefined metric (single-class fold) surfaces as NULL, not as a number.
	auto metric_value = [](double v) {
		return std::isnan(v) ? Value(LogicalType::DOUBLE) : Value::DOUBLE(v);
	};
	bind.Emit({Value(stmt.model), Value(stmt.target.ToString()), Value::BIGINT((int64_t)rep.n_train),
	           Value::BIGINT((int64_t)rep.n_val), Value::BIGINT((int64_t)rep.n_test),
	           Value::BIGINT((int64_t)rep.n_positives), Value(rep.metric_name), metric_value(rep.val_metric),
	           metric_value(rep.test_metric), metric_value(rep.pr_auc),
	           rep.baseline_metric > 0 ? Value::DOUBLE(rep.baseline_metric) : Value(LogicalType::DOUBLE),
	           Value::BIGINT((int64_t)rep.n_censored), Value::BIGINT((int64_t)rep.n_no_anchor),
	           Value::BIGINT(rep.width), Value::BIGINT(rep.epochs_run)});
}

static void RunPredictStmt(ClientContext &context, pql::Statement &stmt, PqlBindData &bind) {
	std::shared_ptr<const pql::Model> model;
	{
		auto entry = GetRegistryEntry(context);
		std::lock_guard<std::mutex> guard(entry->lock);
		model = entry->registry.Get(stmt.model);
	}
	if (!model) {
		throw InvalidInputException("pql: no model named '%s'; TRAIN it first", stmt.model);
	}
	pql::Statement effective = stmt;
	if (effective.entity_table.empty()) {
		effective.entity_table = model->spec_stmt.entity_table;
	}
	pql::Database db = LoadDatabase(context, effective, model.get());
	auto preds = pql::RunPredict(db, *model, effective);

	// Echo an identifying column alongside the prediction so a result row can be
	// joined back. The entity's first declared key is the natural choice.
	const pql::Frame &entity = db.At(effective.entity_table);
	const int key_col = EntityKeyColumn(db, entity);
	// Emit the key in its own type. Forcing it through a DOUBLE turned every
	// string key into 0.0 and lost precision past 2^53, so the documented
	// join-back silently produced nothing.
	const LogicalType key_logical =
	    key_col >= 0 ? KeyLogicalType(entity.columns[(size_t)key_col]) : LogicalType::BIGINT;
	// Echo the anchor beside the key: a forecast is "for this entity, at this
	// time", and a panel returns one row per as-of date. Without it the result is
	// several numbers with nothing to tell them apart.
	// A model trained on a generated grid has no anchor column, and the entity's
	// own timestamps (first_seen_at and friends) are not the forecast moment.
	const bool generated_anchor = model->spec_stmt.every.present;
	const int anchor_out =
	    (effective.anchor_is_literal || generated_anchor) ? -1 : pql::ResolveAnchorColumn(entity, effective);
	// A generated or explicit anchor has no column to name it after, but it is
	// still the moment the forecast is made from, so it is still reported.
	const bool literal_anchor = (effective.anchor_is_literal || generated_anchor) && !preds.empty();
	const bool with_anchor = anchor_out >= 0 || literal_anchor;
	bind.names = {Identifier("entity"), Identifier("prediction")};
	bind.types = {key_logical, LogicalType::DOUBLE};
	if (with_anchor) {
		bind.names = {Identifier("entity"), Identifier("anchor"), Identifier("prediction")};
		bind.types = {key_logical, LogicalType::TIMESTAMP, LogicalType::DOUBLE};
		if (anchor_out >= 0) {
			bind.names[1] = Identifier(entity.columns[(size_t)anchor_out].name);
		}
	}
	bind.Begin(context);
	if (key_col >= 0) {
		bind.names[0] = Identifier(entity.columns[(size_t)key_col].name);
	}
	for (const auto &p : preds) {
		const Value key_value = key_col < 0 ? Value::BIGINT((int64_t)p.entity_row)
		                                    : KeyValue(entity.columns[(size_t)key_col], p.entity_row);
		if (with_anchor) {
			bind.Emit({key_value, Value::TIMESTAMP(timestamp_t((int64_t)p.anchor)), Value::DOUBLE(p.value)});
		} else {
			bind.Emit({key_value, Value::DOUBLE(p.value)});
		}
	}
}

// Replay a model and show, per row, what it predicted and what happened.
static void RunExplainStmt(ClientContext &context, pql::Statement &stmt, PqlBindData &bind) {
	std::shared_ptr<const pql::Model> model;
	{
		auto entry = GetRegistryEntry(context);
		std::lock_guard<std::mutex> guard(entry->lock);
		model = entry->registry.Get(stmt.model);
	}
	if (!model) {
		throw InvalidInputException("pql: no model named '%s'; TRAIN it first", stmt.model);
	}
	pql::Statement effective = stmt;
	if (effective.entity_table.empty()) {
		effective.entity_table = model->spec_stmt.entity_table;
	}
	pql::Database db = LoadDatabase(context, effective, model.get());
	auto imp = pql::RunExplain(db, *model, effective);
	bind.names = {Identifier("feature"), Identifier("slots"), Identifier("importance")};
	bind.types = {LogicalType::VARCHAR, LogicalType::BIGINT, LogicalType::DOUBLE};
	bind.Begin(context);
	for (const auto &f : imp) {
		bind.Emit({Value(f.feature), Value::BIGINT((int64_t)f.slots),
		           std::isnan(f.drop) ? Value(LogicalType::DOUBLE) : Value::DOUBLE(f.drop)});
	}
}

static void RunBacktestStmt(ClientContext &context, pql::Statement &stmt, PqlBindData &bind) {
	std::shared_ptr<const pql::Model> model;
	{
		auto entry = GetRegistryEntry(context);
		std::lock_guard<std::mutex> guard(entry->lock);
		model = entry->registry.Get(stmt.model);
	}
	if (!model) {
		throw InvalidInputException("pql: no model named '%s'; TRAIN it first", stmt.model);
	}
	pql::Statement effective = stmt;
	if (effective.entity_table.empty()) {
		effective.entity_table = model->spec_stmt.entity_table;
	}
	pql::Database db = LoadDatabase(context, effective, model.get());
	auto rows = pql::RunBacktest(db, *model, effective);

	const pql::Frame &entity = db.At(effective.entity_table);
	const int key_col = EntityKeyColumn(db, entity);
	const LogicalType key_logical =
	    key_col >= 0 ? KeyLogicalType(entity.columns[(size_t)key_col]) : LogicalType::BIGINT;
	bind.names = {Identifier("entity"), Identifier("anchor"), Identifier("predicted"),
	              Identifier("actual"), Identifier("error"),  Identifier("baseline")};
	if (key_col >= 0) {
		bind.names[0] = Identifier(entity.columns[(size_t)key_col].name);
	}
	bind.types = {key_logical,         LogicalType::TIMESTAMP, LogicalType::DOUBLE,
	              LogicalType::DOUBLE, LogicalType::DOUBLE,    LogicalType::DOUBLE};
	bind.Begin(context);
	for (const auto &r : rows) {
		const Value key_value = key_col < 0 ? Value::BIGINT((int64_t)r.entity_row)
		                                    : KeyValue(entity.columns[(size_t)key_col], r.entity_row);
		bind.Emit({key_value, Value::TIMESTAMP(timestamp_t((int64_t)r.anchor)), Value::DOUBLE(r.predicted),
		           Value::DOUBLE(r.actual), Value::DOUBLE(r.predicted - r.actual), Value::DOUBLE(r.baseline)});
	}
}

// ---------------------------------------------------------------------------
// SAMPLE
// ---------------------------------------------------------------------------

// What SAMPLE reads from its tables, in the shape the sampler wants: things
// numbered from zero, and groups and points holding indices into `pairs`.
struct SampleInput {
	std::vector<pql::SamplePair> pairs;
	std::vector<Value> left, right;  // the two MATCH values of each pair, as they were read
	vector<LogicalType> match_types; // and the types of those two columns
	std::vector<pql::SampleGroup> groups;
	std::vector<pql::SamplePoint> points;
	int32_t things = 0;
};

// Reads the tables a SAMPLE statement names, with plain queries: every piece of
// evidence is already a number in a column, so there is nothing to featurize
// and no model to load. The candidate pairs come first, because the other two
// tables refer to them.
class SampleReader {
public:
	SampleReader(ClientContext &context, const pql::SampleSpec &spec, const std::string &pairs_table)
	    : context_(context), spec_(spec), con_(DatabaseInstance::GetDatabase(context)) {
		ReadPairs(pairs_table);
		if (!spec_.groups.empty()) {
			ReadGroups();
		}
		if (!spec_.points.empty()) {
			ReadPoints();
		}
		in.things = (int32_t)thing_id_.size();
	}

	SampleInput in;

private:
	// Runs a query and hands every row to `row(chunk, i)`. Returns the column types.
	template <class F>
	vector<LogicalType> EachRow(const std::string &sql, const char *what, F &&row) {
		auto result = con_.Query(sql);
		if (result->HasError()) {
			throw InvalidInputException("pql: SAMPLE could not read %s: %s", what, result->GetError());
		}
		while (true) {
			auto chunk = result->Fetch();
			if (!chunk || chunk->size() == 0) {
				break;
			}
			for (idx_t i = 0; i < chunk->size(); i++) {
				row(*chunk, i);
			}
		}
		CheckCancelled(context_);
		return result->GetTypes();
	}

	// "SELECT id, a, b, CAST(score AS DOUBLE) FROM table WHERE id IS NOT NULL": the
	// shape of both the TOGETHER and the APART table.
	static std::string SetQuery(const std::string &table, const std::string &id, const std::string &a,
	                            const std::string &b, const std::string &score) {
		const std::string q = pql::QuoteIdent(id);
		return "SELECT " + q + ", " + pql::QuoteIdent(a) + ", " + pql::QuoteIdent(b) + ", CAST(" +
		       pql::QuoteIdent(score) + " AS DOUBLE) FROM " + pql::QuoteIdent(table) + " WHERE " + q + " IS NOT NULL";
	}

	// Things are whatever the two MATCH columns hold; they are numbered as they appear.
	int32_t ThingOf(const Value &v) {
		return thing_id_.emplace(v.ToString(), (int32_t)thing_id_.size()).first->second;
	}
	static uint64_t PairKey(int32_t a, int32_t b) {
		return ((uint64_t)(uint32_t)std::min(a, b) << 32) | (uint64_t)(uint32_t)std::max(a, b);
	}
	// The candidate pair joining these two values, either way round, or -1 when there is none.
	int32_t PairOf(const Value &a, const Value &b) const {
		if (a.IsNull() || b.IsNull()) {
			return -1;
		}
		auto ia = thing_id_.find(a.ToString()), ib = thing_id_.find(b.ToString());
		if (ia == thing_id_.end() || ib == thing_id_.end()) {
			return -1;
		}
		auto it = pair_id_.find(PairKey(ia->second, ib->second));
		return it == pair_id_.end() ? -1 : it->second;
	}
	static double Score(const Value &v, const char *what, const std::string &name) {
		if (v.IsNull() || !std::isfinite(v.GetValue<double>())) {
			throw InvalidInputException("pql: SAMPLE needs a finite score for %s %s", what, name);
		}
		return v.GetValue<double>();
	}

	void ReadPairs(const std::string &table) {
		const std::string sql = "SELECT " + pql::QuoteIdent(spec_.a) + ", " + pql::QuoteIdent(spec_.b) + ", CAST(" +
		                        pql::QuoteIdent(spec_.weight) + " AS DOUBLE) FROM " + pql::QuoteIdent(table);
		in.match_types = EachRow(sql, "the candidate pairs", [&](DataChunk &chunk, idx_t i) {
			const Value va = chunk.GetValue(0, i), vb = chunk.GetValue(1, i), vw = chunk.GetValue(2, i);
			if (va.IsNull() || vb.IsNull()) {
				return; // a row that names no pair proposes nothing
			}
			if (vw.IsNull() || !std::isfinite(vw.GetValue<double>())) {
				throw InvalidInputException("pql: SAMPLE needs a finite weight on every pair; (%s, %s) has none",
				                            va.ToString(), vb.ToString());
			}
			pql::SamplePair p;
			p.a = ThingOf(va);
			p.b = ThingOf(vb);
			p.weight = vw.GetValue<double>();
			if (p.a == p.b) {
				throw InvalidInputException("pql: SAMPLE cannot pair %s with itself", va.ToString());
			}
			if (!pair_id_.emplace(PairKey(p.a, p.b), (int32_t)in.pairs.size()).second) {
				throw InvalidInputException("pql: SAMPLE found the pair (%s, %s) twice; keep one row per pair, for "
				                            "example WHERE %s < %s",
				                            va.ToString(), vb.ToString(), spec_.a, spec_.b);
			}
			in.pairs.push_back(p);
			in.left.push_back(va);
			in.right.push_back(vb);
		});
		in.match_types.resize(2);
	}

	// TOGETHER: one group per value of the group column, its rows read side by
	// side. A group naming a pair that is not a candidate can never be complete,
	// so it is left out whole.
	void ReadGroups() {
		const std::string sql = SetQuery(spec_.groups, spec_.group, spec_.group_a, spec_.group_b, spec_.score) +
		                        " ORDER BY " + pql::QuoteIdent(spec_.group);
		std::string current;
		bool open = false, usable = true;
		auto close = [&]() {
			if (open && !usable) {
				in.groups.pop_back();
			}
		};
		EachRow(sql, "the groups", [&](DataChunk &chunk, idx_t i) {
			const std::string name = chunk.GetValue(0, i).ToString();
			const double score = Score(chunk.GetValue(3, i), "group", name);
			if (!open || name != current) {
				close();
				in.groups.emplace_back();
				in.groups.back().score = score;
				current = name;
				open = usable = true;
			} else if (in.groups.back().score != score) {
				throw InvalidInputException("pql: group %s has two different scores; a group has one", name);
			}
			const int32_t pair = PairOf(chunk.GetValue(1, i), chunk.GetValue(2, i));
			if (pair < 0) {
				usable = false;
			} else {
				in.groups.back().pairs.push_back(pair);
			}
		});
		close();
	}

	// APART: which pairs meet at which point. A row naming a pair that is not a
	// candidate says nothing, since that pair is never chosen.
	void ReadPoints() {
		const std::string sql = SetQuery(spec_.points, spec_.point, spec_.point_a, spec_.point_b, spec_.point_score);
		std::unordered_map<std::string, int32_t> point_id;
		EachRow(sql, "the points", [&](DataChunk &chunk, idx_t i) {
			const std::string name = chunk.GetValue(0, i).ToString();
			const double score = Score(chunk.GetValue(3, i), "point", name);
			auto slot = point_id.emplace(name, (int32_t)in.points.size());
			if (slot.second) {
				in.points.emplace_back();
				in.points.back().score = score;
			} else if (in.points[(size_t)slot.first->second].score != score) {
				throw InvalidInputException("pql: point %s has two different scores; a point has one", name);
			}
			const int32_t pair = PairOf(chunk.GetValue(1, i), chunk.GetValue(2, i));
			if (pair >= 0) {
				in.points[(size_t)slot.first->second].pairs.push_back(pair);
			}
		});
	}

	ClientContext &context_;
	const pql::SampleSpec &spec_;
	Connection con_;
	std::unordered_map<std::string, int32_t> thing_id_;
	std::unordered_map<uint64_t, int32_t> pair_id_; // the two things of a pair -> its index
};

// SAMPLE: read the tables, draw, and return the chosen pairs, one row each. With
// trace = 1 the rows are the winning chain's moves instead.
static void RunSampleStmt(ClientContext &context, pql::Statement &stmt, PqlBindData &bind) {
	const pql::SampleSpec &spec = stmt.sample;
	const SampleInput in = SampleReader(context, spec, stmt.entity_table).in;

	pql::SampleOptions opt;
	opt.chains = (int)spec.chains;
	opt.sweeps = (int)spec.sweeps;
	opt.seed = (uint64_t)spec.seed;
	opt.trace = spec.trace;
	pql::SampleResult out;
	if (!in.pairs.empty()) {
		pql::MatchSampler sampler(in.things, in.pairs, in.groups, in.points);
		out = sampler.Run(opt, [&context]() { CheckCancelled(context); });
	}

	if (spec.trace) {
		bind.names = {Identifier("step"), Identifier("sweep"),  Identifier(spec.a),
		              Identifier(spec.b), Identifier("chosen"), Identifier("objective")};
		bind.types = {LogicalType::BIGINT, LogicalType::BIGINT,  in.match_types[0],
		              in.match_types[1],   LogicalType::BOOLEAN, LogicalType::DOUBLE};
		bind.Begin(context);
		int64_t step = 0;
		for (const pql::SampleMove &m : out.moves) {
			bind.Emit({Value::BIGINT(++step), Value::BIGINT(m.sweep), in.left[(size_t)m.pair], in.right[(size_t)m.pair],
			           Value::BOOLEAN(m.added), Value::DOUBLE(m.objective)});
		}
		return;
	}
	bind.names = {Identifier(spec.a), Identifier(spec.b), Identifier("weight"), Identifier("objective")};
	bind.types = {in.match_types[0], in.match_types[1], LogicalType::DOUBLE, LogicalType::DOUBLE};
	bind.Begin(context);
	for (int32_t r : out.chosen) {
		bind.Emit({in.left[(size_t)r], in.right[(size_t)r], Value::DOUBLE(in.pairs[(size_t)r].weight),
		           Value::DOUBLE(out.objective)});
	}
}

// A plan, or with EXPLAIN its totals. The plan is one row per entity it acts on
// (every candidate when CHOOSE is used, with the value chosen), keyed and
// anchored the way PREDICT's rows are, so it joins back the same way.
static void RunOptimizeStmt(ClientContext &context, pql::Statement &stmt, PqlBindData &bind) {
	// Without USING MODEL the plan stands on the table's own columns.
	std::shared_ptr<const pql::Model> model;
	if (!stmt.model.empty()) {
		auto entry = GetRegistryEntry(context);
		std::lock_guard<std::mutex> guard(entry->lock);
		model = entry->registry.Get(stmt.model);
		if (!model) {
			throw InvalidInputException("pql: no model named '%s'; TRAIN it first", stmt.model);
		}
	}
	// The model's target decides which tables matter, as it does for PREDICT.
	pql::Statement load = stmt;
	if (model) {
		load.target = model->spec_stmt.target;
	}
	pql::Database db = LoadDatabase(context, load, model.get());
	const auto out = pql::RunOptimize(db, model.get(), stmt, [&context]() { CheckCancelled(context); });
	const pql::OptimizeSpec &spec = stmt.optimize;

	if (spec.explain) {
		bind.names = {Identifier("measure"), Identifier("value"), Identifier("bound")};
		bind.types = {LogicalType::VARCHAR, LogicalType::DOUBLE, LogicalType::DOUBLE};
		bind.Begin(context);
		const Value none(LogicalType::DOUBLE);
		bind.Emit({Value("objective"), Value::DOUBLE(out.objective), Value::DOUBLE(out.bound)});
		if (out.has_status_quo) {
			bind.Emit({Value("status quo"), Value::DOUBLE(out.status_quo), none});
		}
		for (size_t j = 0; j < spec.constraints.size(); j++) {
			if (out.assigning) {
				// One row per resource: its usage against its own cap.
				for (size_t r = 0; r < out.resources; r++) {
					bind.Emit({Value(spec.constraints[j].ToString() + " for " + out.choices[r].ToString()),
					           Value::DOUBLE(out.usage_per[j][r]), Value::DOUBLE(out.caps_per[j * out.resources + r])});
				}
				continue;
			}
			bind.Emit({Value(spec.constraints[j].ToString()), Value::DOUBLE(out.usage[j]),
			           Value::DOUBLE(spec.constraints[j].limit.number)});
		}
		bind.Emit({Value("rows"), Value::DOUBLE((double)out.candidates), none});
		if (out.choosing) {
			const pql::Ref &lever_ref = out.assigning ? spec.assign.lever : spec.lever;
			for (size_t k = 0; k < out.choices.size(); k++) {
				bind.Emit({Value(lever_ref.ToString() + " = " + out.choices[k].ToString()),
				           Value::DOUBLE((double)out.counts[k]), none});
			}
		} else {
			bind.Emit({Value("selected"), Value::DOUBLE((double)out.counts[1]), none});
		}
		return;
	}

	const pql::Frame &entity = db.At(stmt.entity_table);
	const int key_col = EntityKeyColumn(db, entity);
	const LogicalType key_logical =
	    key_col >= 0 ? KeyLogicalType(entity.columns[(size_t)key_col]) : LogicalType::BIGINT;
	// The anchor is reported exactly when PREDICT would report it; a plan without a
	// model predicts nothing, so it has none.
	pql::Statement eff = stmt;
	if (model && eff.anchor.name.empty() && !eff.anchor_is_literal) {
		eff.anchor = model->spec_stmt.anchor;
	}
	if (model) {
		eff.every = model->spec_stmt.every;
	}
	const bool generated_anchor = model && model->spec_stmt.every.present;
	const int anchor_out = !model                                        ? -1
	                       : (eff.anchor_is_literal || generated_anchor) ? -1
	                                                                     : pql::ResolveAnchorColumn(entity, eff);
	const bool with_anchor =
	    model && (anchor_out >= 0 || ((eff.anchor_is_literal || generated_anchor) && !out.plan.empty()));
	LogicalType lever_logical = LogicalType::VARCHAR;
	const pql::Column *lever = out.lever_col >= 0 ? &entity.columns[(size_t)out.lever_col] : nullptr;
	if (lever) {
		switch (lever->type) {
		case pql::ColType::CATEGORY:
			lever_logical = LogicalType::VARCHAR;
			break;
		case pql::ColType::INT64:
			lever_logical = LogicalType::BIGINT;
			break;
		case pql::ColType::BOOL:
			lever_logical = LogicalType::BOOLEAN;
			break;
		default:
			lever_logical = LogicalType::DOUBLE;
			break;
		}
	}
	// ASSIGN without a model may name a lever column the table does not have: the
	// plan still says, as text, which resource each task went to.
	const bool lever_out = lever != nullptr || out.assigning;
	auto lever_value = [&](int k) -> Value {
		const pql::Literal &v = out.choices[(size_t)k];
		if (!lever) {
			return Value(v.kind == pql::Literal::Kind::STRING ? v.text : v.ToString());
		}
		switch (lever->type) {
		case pql::ColType::CATEGORY:
			return Value(v.text);
		case pql::ColType::INT64:
			return Value::BIGINT((int64_t)v.number);
		case pql::ColType::BOOL:
			return Value::BOOLEAN(v.number != 0.0);
		default:
			return Value::DOUBLE(v.number);
		}
	};
	bind.names = {Identifier(key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"))};
	bind.types = {key_logical};
	if (with_anchor) {
		bind.names.push_back(
		    Identifier(anchor_out >= 0 ? entity.columns[(size_t)anchor_out].name : std::string("anchor")));
		bind.types.push_back(LogicalType::TIMESTAMP);
	}
	if (lever_out) {
		bind.names.push_back(Identifier(lever ? lever->name : stmt.optimize.assign.lever.name));
		bind.types.push_back(lever_logical);
	}
	if (model) {
		bind.names.push_back(Identifier("prediction"));
		bind.types.push_back(LogicalType::DOUBLE);
	}
	bind.names.push_back(Identifier("objective"));
	bind.types.push_back(LogicalType::DOUBLE);
	if (out.assigning) {
		// Where the task sits on its resource and what the placement cost it.
		bind.names.push_back(Identifier("sequence"));
		bind.types.push_back(LogicalType::BIGINT);
		bind.names.push_back(Identifier("begin"));
		bind.types.push_back(out.begin_is_timestamp ? LogicalType::TIMESTAMP : LogicalType::DOUBLE);
		bind.names.push_back(Identifier("setup"));
		bind.types.push_back(LogicalType::DOUBLE);
		bind.names.push_back(Identifier("duration"));
		bind.types.push_back(LogicalType::DOUBLE);
	}
	bind.Begin(context);
	std::vector<Value> row;
	for (const auto &r : out.plan) {
		row.clear();
		row.push_back(key_col < 0 ? Value::BIGINT((int64_t)r.entity_row)
		                          : KeyValue(entity.columns[(size_t)key_col], r.entity_row));
		if (with_anchor) {
			row.push_back(Value::TIMESTAMP(timestamp_t((int64_t)r.anchor)));
		}
		if (lever_out) {
			row.push_back(lever_value(r.choice));
		}
		if (model) {
			row.push_back(Value::DOUBLE(r.prediction));
		}
		row.push_back(Value::DOUBLE(r.objective));
		if (out.assigning) {
			const bool placed = r.sequence >= 0;
			row.push_back(placed ? Value::BIGINT(r.sequence) : Value(LogicalType::BIGINT));
			if (!placed) {
				row.push_back(Value(out.begin_is_timestamp ? LogicalType::TIMESTAMP : LogicalType::DOUBLE));
			} else if (out.begin_is_timestamp) {
				row.push_back(Value::TIMESTAMP(timestamp_t((int64_t)std::llround(r.begin))));
			} else {
				row.push_back(Value::DOUBLE(r.begin));
			}
			row.push_back(placed ? Value::DOUBLE(r.setup) : Value(LogicalType::DOUBLE));
			row.push_back(placed ? Value::DOUBLE(r.duration) : Value(LogicalType::DOUBLE));
		}
		bind.Emit(row);
	}
}

static void RunShowModels(ClientContext &context, PqlBindData &bind) {
	bind.names = {Identifier("model"), Identifier("target"),   Identifier("entity"),
	              Identifier("kind"),  Identifier("features"), Identifier("statement")};
	bind.types = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
	              LogicalType::VARCHAR, LogicalType::BIGINT,  LogicalType::VARCHAR};
	bind.Begin(context);
	auto entry = GetRegistryEntry(context);
	std::lock_guard<std::mutex> guard(entry->lock);
	for (const auto &m : entry->registry.All()) {
		// The defining statement, echoed back in full. Copy it to retrain, or read
		// it to see exactly what a model was given.
		bind.Emit({Value(m->name), Value(m->spec_stmt.target.ToString()), Value(m->spec_stmt.entity_table),
		           Value(m->target.classification ? "classification" : "regression"), Value::BIGINT(m->features.width),
		           Value(m->spec_stmt.ToString())});
	}
}

static unique_ptr<FunctionData> PqlBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto bind = make_uniq<PqlBindData>();
	if (input.inputs[0].IsNull()) {
		throw InvalidInputException("pql_exec: the statement is NULL");
	}
	const std::string query = input.inputs[0].ToString();
	pql::Statement stmt;
	try {
		stmt = pql::Parse(query);
	} catch (const pql::ParseError &e) {
		throw ParserException("PQL: %s", e.what());
	}
	// Temporal literals are resolved before anything reads them, so a quoted date
	// is a real timestamp rather than epoch zero.
	if (stmt.split.present) {
		ResolveTemporalLiteral(stmt.split.validate_from, "SPLIT VALIDATE FROM");
		ResolveTemporalLiteral(stmt.split.test_from, "SPLIT TEST FROM");
	}
	if (stmt.anchor_is_literal) {
		ResolveTemporalLiteral(stmt.anchor_literal, "AT");
	}
	if (stmt.has_from) {
		ResolveTemporalLiteral(stmt.backtest_from, "BACKTEST FROM");
	}
	if (stmt.has_to) {
		ResolveTemporalLiteral(stmt.backtest_to, "BACKTEST TO");
	}
	if (stmt.kind == pql::StmtKind::TRAIN || stmt.kind == pql::StmtKind::PREDICT ||
	    stmt.kind == pql::StmtKind::OPTIMIZE) {
		Connection probe(DatabaseInstance::GetDatabase(context));
		const std::vector<TableSchema> sch = LoadSchema(probe);
		const TableSchema *entity_schema = FindSchema(sch, stmt.entity_table);
		ResolveFilterTimestamps(stmt.filter.get(), entity_schema);
		if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
			ResolveFilterTimestamps(stmt.target.filter.get(), FindSchema(sch, stmt.target.target_table));
		}
		// OPTIMIZE compares entity columns in its FILTERs and CASE WHENs too.
		ResolveAggregateTimestamps(stmt.optimize.objective, entity_schema);
		for (auto &c : stmt.optimize.constraints) {
			ResolveAggregateTimestamps(c.total, entity_schema);
		}
	}
	switch (stmt.kind) {
	case pql::StmtKind::TRAIN:
		RunTrain(context, stmt, *bind);
		break;
	case pql::StmtKind::PREDICT:
		RunPredictStmt(context, stmt, *bind);
		break;
	case pql::StmtKind::BACKTEST:
		RunBacktestStmt(context, stmt, *bind);
		break;
	case pql::StmtKind::EXPLAIN:
		RunExplainStmt(context, stmt, *bind);
		break;
	case pql::StmtKind::SHOW_MODELS:
		RunShowModels(context, *bind);
		break;
	case pql::StmtKind::OPTIMIZE:
		RunOptimizeStmt(context, stmt, *bind);
		break;
	case pql::StmtKind::SAMPLE:
		RunSampleStmt(context, stmt, *bind);
		break;
	case pql::StmtKind::DROP_MODEL: {
		bool dropped;
		{
			auto entry = GetRegistryEntry(context);
			std::lock_guard<std::mutex> guard(entry->lock);
			dropped = entry->registry.Drop(stmt.model);
		}
		if (!dropped && !stmt.if_exists) {
			throw InvalidInputException("pql: no model named '%s'; use DROP MODEL IF EXISTS to "
			                            "ignore that",
			                            stmt.model);
		}
		bind->names = {Identifier("dropped")};
		bind->types = {LogicalType::BOOLEAN};
		bind->Begin(context);
		bind->Emit({Value::BOOLEAN(dropped)});
		break;
	}
	}
	bind->Flush();
	return_types = bind->types;
	names = bind->names;
	return std::move(bind);
}

// SHOW MODELS cannot reach the parser extension: DuckDB's own SHOW grammar
// accepts it and fails later at catalog lookup. pql_models() is the usable form.
static unique_ptr<FunctionData> PqlModelsBind(ClientContext &context, TableFunctionBindInput &,
                                              vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto bind = make_uniq<PqlBindData>();
	RunShowModels(context, *bind);
	bind->Flush();
	return_types = bind->types;
	names = bind->names;
	return std::move(bind);
}

static unique_ptr<GlobalTableFunctionState> PqlInit(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<PqlGlobalState>();
}

static void PqlScan(ClientContext &, TableFunctionInput &data, DataChunk &output) {
	auto &bind = data.bind_data->Cast<PqlBindData>();
	auto &state = data.global_state->Cast<PqlGlobalState>();
	if (!bind.rows) {
		output.SetCardinalityUnsafe(0);
		return;
	}
	if (!state.started) {
		bind.rows->InitializeScan(state.scan);
		state.started = true;
	}
	// Scan resets the output and leaves it empty once the store is exhausted,
	// which is how the executor learns the function is done.
	bind.rows->Scan(state.scan, output);
}

//===--------------------------------------------------------------------===//
// Parser extension
//===--------------------------------------------------------------------===//

struct PqlParseData : public ParserExtensionParseData {
	explicit PqlParseData(std::string query_p) : query(std::move(query_p)) {
	}
	std::string query;

	unique_ptr<ParserExtensionParseData> Copy() const override {
		return make_uniq<PqlParseData>(query);
	}
	string ToString() const override {
		return query;
	}
};

// Rebuild statement text from the token view. String literals keep their quotes
// when the tokenizer preserved them and are re-quoted otherwise, so the PQL
// parser sees the same literal the user wrote.
static std::string Reassemble(const vector<SimpleToken> &tokens, idx_t upto) {
	std::string out;
	for (idx_t i = 0; i < upto; i++) {
		const auto &t = tokens[i];
		if (!out.empty()) {
			out += ' ';
		}
		if (t.type == TokenType::STRING_LITERAL && (t.text.empty() || t.text[0] != '\'')) {
			out += "'" + t.text + "'";
		} else {
			out += t.text;
		}
	}
	return out;
}

static ParserExtensionParseResult PqlParseFunction(ParserExtensionInfo *, const vector<SimpleToken> &tokens) {
	if (tokens.empty()) {
		return ParserExtensionParseResult();
	}
	const std::string first = pql::ToUpper(tokens[0].text);
	const std::string second = tokens.size() > 1 ? pql::ToUpper(tokens[1].text) : "";
	// EXPLAIN is matched only with MODEL or OPTIMIZE after it, so DuckDB's own
	// EXPLAIN keeps working on every other statement.
	const bool ours = first == "TRAIN" || first == "PREDICT" || first == "OPTIMIZE" || first == "SAMPLE" ||
	                  (first == "BACKTEST" && second == "MODEL") ||
	                  (first == "EXPLAIN" && (second == "MODEL" || second == "OPTIMIZE")) ||
	                  (first == "DROP" && second == "MODEL") || (first == "SHOW" && second == "MODELS");
	if (!ours) {
		return ParserExtensionParseResult();
	}
	// Claim through the statement terminator, or the whole tail if there is none.
	idx_t upto = tokens.size();
	for (idx_t i = 0; i < tokens.size(); i++) {
		if (tokens[i].type == TokenType::TERMINATOR || tokens[i].text == ";") {
			upto = i;
			break;
		}
	}
	const std::string query = Reassemble(tokens, upto);
	try {
		pql::Parse(query); // validate now so errors surface at parse time
	} catch (const pql::ParseError &e) {
		ParserExtensionParseResult err(std::string("PQL: ") + e.what());
		err.consumed_tokens = -1;
		return err;
	}
	ParserExtensionParseResult result(make_uniq<PqlParseData>(query));
	result.consumed_tokens = (int64_t)upto;
	return result;
}

static ParserExtensionPlanResult PqlPlanFunction(ParserExtensionInfo *, ClientContext &context,
                                                 unique_ptr<ParserExtensionParseData> parse_data) {
	auto &data = parse_data->Cast<PqlParseData>();
	ParserExtensionPlanResult result;
	result.function = PqlExecFunction();
	result.parameters.push_back(Value(data.query));
	result.requires_valid_transaction = true;
	result.return_type = StatementReturnType::QUERY_RESULT;
	return result;
}

TableFunction PqlExecFunction() {
	vector<LogicalType> args;
	args.push_back(LogicalType::VARCHAR);
	TableFunction fn("pql_exec", args, PqlScan, PqlBind, PqlInit);
	return fn;
}

// A table function carries no description of its own, so the registry's
// generated page lists it as NULL. Attach one here.
static CreateTableFunctionInfo Described(TableFunction fn, const char *description, const char *example,
                                         vector<string> parameter_names) {
	CreateTableFunctionInfo info(std::move(fn));
	FunctionDescription desc;
	desc.description = description;
	desc.examples.push_back(example);
	desc.parameter_names = std::move(parameter_names);
	desc.categories.push_back("pql");
	info.descriptions.push_back(std::move(desc));
	return info;
}

static void LoadInternal(ExtensionLoader &loader) {
	loader.RegisterFunction(Described(
	    PqlExecFunction(), "Run a PQL statement and return its result as a table.",
	    "SELECT * FROM pql_exec('PREDICT customers.churned FOR customers USING MODEL churn')", {"statement"}));
	TableFunction models("pql_models", vector<LogicalType>(), PqlScan, PqlModelsBind, PqlInit);
	loader.RegisterFunction(Described(std::move(models),
	                                  "List the PQL models trained in this session, with the statement that "
	                                  "defined each one.",
	                                  "SELECT * FROM pql_models()", {}));
	auto &db = loader.GetDatabaseInstance();
	ParserExtension pql_ext;
	pql_ext.parse_function = PqlParseFunction;
	pql_ext.plan_function = PqlPlanFunction;
	ParserExtension::Register(DBConfig::GetConfig(db), pql_ext);
}

void PqlExtension::Load(ExtensionLoader &loader) {
	LoadInternal(loader);
}

std::string PqlExtension::Name() {
	return "pql";
}

std::string PqlExtension::Version() const {
#ifdef EXT_VERSION_PQL
	return EXT_VERSION_PQL;
#else
	return "";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(pql, loader) {
	duckdb::LoadInternal(loader);
}
}
