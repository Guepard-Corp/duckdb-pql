#define DUCKDB_EXTENSION_MAIN

// Built against DuckDB v1.5.5; the `next` branch holds this file's DuckDB v2.0 variant.

#include "pql_extension.hpp"

#include "duckdb.hpp"
#include "duckdb/common/string_util.hpp"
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

#include "pql/classify.hpp"
#include "pql/session.hpp"

#include <mutex>
#include <unordered_map>

namespace duckdb {

TableFunction PqlExecFunction();

struct PqlRegistryEntry : public ObjectCacheEntry {
	static string ObjectType() {
		return "pql_model_registry";
	}
	string GetObjectType() override {
		return ObjectType();
	}
	optional_idx GetEstimatedCacheMemory() const override {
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

static std::string QuoteIdent(const std::string &name) {
	std::string q = "\"";
	for (char c : name) {
		if (c == '"') {
			q += "\"\"";
		} else {
			q.push_back(c);
		}
	}
	return q + "\"";
}

static pql::ColType TypeFromName(const std::string &type_name) {
	const std::string ty = pql::ToUpper(type_name);
	const bool composite = ty.find('[') != std::string::npos || ty.rfind("STRUCT", 0) == 0 || ty.rfind("MAP", 0) == 0 ||
	                       ty.rfind("UNION", 0) == 0 || ty.rfind("LIST", 0) == 0 || ty.rfind("ARRAY", 0) == 0 ||
	                       ty.rfind("INTERVAL", 0) == 0;
	if (composite) {
		return pql::ColType::INVALID;
	}
	if (ty.rfind("ENUM", 0) == 0 || ty == "UUID") {
		return pql::ColType::CATEGORY;
	}
	if (ty.find("TIMESTAMP") != std::string::npos || ty.rfind("DATE", 0) == 0) {
		return pql::ColType::TIMESTAMP;
	}
	if (ty.find("BOOLEAN") != std::string::npos) {
		return pql::ColType::BOOL;
	}
	if (ty.find("HUGEINT") != std::string::npos || ty.find("VARINT") != std::string::npos) {
		return pql::ColType::DOUBLE;
	}
	if (ty.find("DOUBLE") != std::string::npos || ty.find("FLOAT") != std::string::npos ||
	    ty.find("DECIMAL") != std::string::npos || ty.find("REAL") != std::string::npos) {
		return pql::ColType::DOUBLE;
	}
	if (ty.find("INT") != std::string::npos) {
		return pql::ColType::INT64;
	}
	if (ty.find("VARCHAR") != std::string::npos || ty.find("CHAR") != std::string::npos ||
	    ty.find("TEXT") != std::string::npos) {
		return pql::ColType::CATEGORY;
	}
	return pql::ColType::INVALID;
}

class DuckHost : public pql::host::Host,
                 public pql::host::Catalog,
                 public pql::host::Reader,
                 public pql::host::ModelStore {
public:
	explicit DuckHost(ClientContext &context) : context_(context) {
	}

	pql::host::Catalog &catalog() override {
		return *this;
	}
	pql::host::Reader &reader() override {
		return *this;
	}
	pql::host::ModelStore &models() override {
		return *this;
	}

	void CheckInterrupt() override {
		if (context_.IsInterrupted()) {
			throw InterruptException();
		}
	}

	bool ParseTimestamp(const std::string &text, double &micros_out) override {
		Value v(text);
		Value converted;
		string err;
		if (!v.DefaultTryCastAs(LogicalType::TIMESTAMP, converted, &err) || converted.IsNull()) {
			return false;
		}
		micros_out = double(Timestamp::GetEpochMicroSeconds(converted.GetValue<timestamp_t>()));
		return true;
	}

	std::vector<pql::host::TableInfo> Tables() override {
		std::vector<pql::host::TableInfo> out;
		auto r = Con().Query("SELECT t.schema_name, t.table_name, c.column_name, c.data_type "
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
				if (out.empty() || out.back().name != tn || out.back().schema != sn) {
					out.push_back(pql::host::TableInfo {sn, tn, {}, {}});
				}
				out.back().columns.push_back(chunk->GetValue(2, i).ToString());
				out.back().types.push_back(TypeFromName(chunk->GetValue(3, i).ToString()));
			}
		}
		return out;
	}

	std::vector<pql::host::FkInfo> ForeignKeys() override {
		std::vector<pql::host::FkInfo> out;
		auto r = Con().Query("SELECT table_name, constraint_column_names, referenced_table, "
		                     "referenced_column_names FROM duckdb_constraints() "
		                     "WHERE constraint_type = 'FOREIGN KEY'");
		if (r->HasError()) {
			return out;
		}
		while (true) {
			auto chunk = r->Fetch();
			if (!chunk || chunk->size() == 0) {
				break;
			}
			for (idx_t i = 0; i < chunk->size(); i++) {
				pql::host::FkInfo fk;
				const Value child_cols = chunk->GetValue(1, i);
				const Value parent_cols = chunk->GetValue(3, i);
				fk.child_table = chunk->GetValue(0, i).ToString();
				for (auto &v : ListValue::GetChildren(child_cols)) {
					fk.child_columns.push_back(v.ToString());
				}
				fk.parent_table = chunk->GetValue(2, i).ToString();
				for (auto &v : ListValue::GetChildren(parent_cols)) {
					fk.parent_columns.push_back(v.ToString());
				}
				out.push_back(std::move(fk));
			}
		}
		return out;
	}

	std::vector<std::string> SearchPath() override {
		std::string current = "main";
		auto cs = Con().Query("SELECT current_schema()");
		if (cs && !cs->HasError()) {
			auto ch = cs->Fetch();
			if (ch && ch->size() > 0) {
				current = ch->GetValue(0, 0).ToString();
			}
		}
		return {current};
	}

	pql::Frame Load(const pql::host::TableInfo &table, const std::vector<size_t> &keep) override {
		pql::Frame frame;
		frame.name = table.name;
		frame.columns.resize(keep.size());
		std::string select;
		for (size_t k = 0; k < keep.size(); k++) {
			const size_t c = keep[k];
			frame.columns[k].name = table.columns[c];
			frame.columns[k].type = table.types[c];
			if (!select.empty()) {
				select += ", ";
			}
			const std::string q = QuoteIdent(table.columns[c]);
			switch (table.types[c]) {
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
		const std::string qualified = QuoteIdent(table.schema) + "." + QuoteIdent(table.name);
		{
			auto count = Con().Query("SELECT count(*) FROM " + qualified);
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
		auto result = Con().Query("SELECT " + select + " FROM " + qualified);
		if (result->HasError()) {
			throw InvalidInputException("pql: cannot read table '%s': %s", table.name, result->GetError());
		}
		while (true) {
			auto chunk = result->Fetch();
			if (!chunk || chunk->size() == 0) {
				break;
			}
			const idx_t n = chunk->size();
			for (idx_t c = 0; c < frame.columns.size(); c++) {
				pql::Column &dst = frame.columns[c];
				Vector &vec = chunk->data[c];
				vec.Flatten(n);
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
						const bool ok = validity.RowIsValid(r) && (!ts || pql::host::FiniteTimestamp(data[r]));
						dst.valid[base + r] = ok ? 1 : 0;
						dst.num[base + r] = ok ? double(data[r]) : 0.0;
					}
				}
			}
			frame.nrows += n;
		}
		return frame;
	}

	// Approximate, and computed inside DuckDB without materialising the columns.
	std::vector<int64_t> DistinctCounts(const pql::host::TableInfo &table,
	                                    const std::vector<size_t> &columns) override {
		std::vector<int64_t> out(columns.size(), -1);
		std::string select;
		for (const size_t c : columns) {
			select +=
			    std::string(select.empty() ? "" : ", ") + "approx_count_distinct(" + QuoteIdent(table.columns[c]) + ")";
		}
		if (select.empty()) {
			return out;
		}
		auto res = Con().Query("SELECT " + select + " FROM " + QuoteIdent(table.schema) + "." + QuoteIdent(table.name));
		if (!res || res->HasError()) {
			return out;
		}
		auto chunk = res->Fetch();
		if (!chunk || chunk->size() == 0) {
			return out;
		}
		for (size_t k = 0; k < columns.size(); k++) {
			const Value v = chunk->GetValue(k, 0);
			if (!v.IsNull()) {
				out[k] = v.GetValue<int64_t>();
			}
		}
		return out;
	}

	bool ExistsForTrain(const std::string &name) override {
		auto entry = GetRegistryEntry(context_);
		std::lock_guard<std::mutex> guard(entry->lock);
		return entry->registry.Get(name) != nullptr;
	}
	std::shared_ptr<const pql::Model> Get(const std::string &name) override {
		auto entry = GetRegistryEntry(context_);
		std::lock_guard<std::mutex> guard(entry->lock);
		return entry->registry.Get(name);
	}
	void Put(pql::Model &&model, const pql::TrainReport &) override {
		auto entry = GetRegistryEntry(context_);
		std::lock_guard<std::mutex> guard(entry->lock);
		const std::string name = model.name;
		entry->registry.Put(name, std::move(model));
	}
	bool Drop(const std::string &name) override {
		auto entry = GetRegistryEntry(context_);
		std::lock_guard<std::mutex> guard(entry->lock);
		return entry->registry.Drop(name);
	}
	std::vector<std::shared_ptr<const pql::Model>> List() override {
		auto entry = GetRegistryEntry(context_);
		std::lock_guard<std::mutex> guard(entry->lock);
		return entry->registry.All();
	}

private:
	ClientContext &context_;
	unique_ptr<Connection> con_;

	// Training is a function of row order; this connection is ours alone, so the setting reaches nothing else.
	Connection &Con() {
		if (!con_) {
			con_ = make_uniq<Connection>(DatabaseInstance::GetDatabase(context_));
			auto set = con_->Query("SET preserve_insertion_order = true");
			if (set->HasError()) {
				throw InvalidInputException("pql: cannot pin the scan order: %s", set->GetError());
			}
		}
		return *con_;
	}
};

static LogicalType ToLogical(pql::host::OutType t) {
	switch (t) {
	case pql::host::OutType::BOOL:
		return LogicalType::BOOLEAN;
	case pql::host::OutType::BIGINT:
		return LogicalType::BIGINT;
	case pql::host::OutType::DOUBLE:
		return LogicalType::DOUBLE;
	case pql::host::OutType::TIMESTAMP:
		return LogicalType::TIMESTAMP;
	default:
		return LogicalType::VARCHAR;
	}
}

static Value ToValue(const pql::host::OutValue &v) {
	if (v.null) {
		return Value(ToLogical(v.type));
	}
	switch (v.type) {
	case pql::host::OutType::BOOL:
		return Value::BOOLEAN(v.i != 0);
	case pql::host::OutType::BIGINT:
		return Value::BIGINT(v.i);
	case pql::host::OutType::DOUBLE:
		return Value::DOUBLE(v.d);
	case pql::host::OutType::TIMESTAMP:
		return Value::TIMESTAMP(timestamp_t(v.i));
	default:
		return Value(v.s);
	}
}

struct PqlBindData : public TableFunctionData, public pql::host::ResultSink {
	explicit PqlBindData(ClientContext &context_p) : context(context_p) {
	}
	ClientContext &context;
	vector<string> names;
	vector<LogicalType> types;
	unique_ptr<ColumnDataCollection> rows;
	DataChunk staging;
	idx_t staged = 0;

	void Begin(const std::vector<pql::host::OutColumn> &columns) override {
		names.clear();
		types.clear();
		for (const auto &c : columns) {
			names.push_back(c.name);
			types.push_back(ToLogical(c.type));
		}
		rows = make_uniq<ColumnDataCollection>(context, types);
		staging.Destroy();
		staging.Initialize(Allocator::Get(context), types);
		staged = 0;
	}
	void Row(const std::vector<pql::host::OutValue> &row) override {
		for (idx_t c = 0; c < row.size() && c < staging.ColumnCount(); c++) {
			staging.data[c].SetValue(staged, ToValue(row[c]));
		}
		if (++staged == STANDARD_VECTOR_SIZE) {
			Flush();
		}
	}
	void End() override {
		Flush();
	}
	// For a statement answered here in DuckDB's own types: set names and types,
	// then BeginNative, Emit per row, Flush.
	void BeginNative() {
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
	void Flush() {
		if (!rows || staged == 0) {
			return;
		}
		staging.SetCardinality(staged);
		rows->Append(staging);
		staging.Reset();
		staged = 0;
	}
};

struct PqlGlobalState : public GlobalTableFunctionState {
	ColumnDataScanState scan;
	bool started = false;
};

static void CheckCancelled(ClientContext &context) {
	if (context.IsInterrupted()) {
		throw InterruptException();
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

// SAMPLE is answered here and not by the core's session layer, which would
// read the tables in PQL's four column layouts: this way the MATCH columns come
// back in the types they have in the table, and a view works as a table does.
//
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
		return result->types;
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
		bind.names = {"step", "sweep", spec.a, spec.b, "chosen", "objective"};
		bind.types = {LogicalType::BIGINT, LogicalType::BIGINT,  in.match_types[0],
		              in.match_types[1],   LogicalType::BOOLEAN, LogicalType::DOUBLE};
		bind.BeginNative();
		int64_t step = 0;
		for (const pql::SampleMove &m : out.moves) {
			bind.Emit({Value::BIGINT(++step), Value::BIGINT(m.sweep), in.left[(size_t)m.pair], in.right[(size_t)m.pair],
			           Value::BOOLEAN(m.added), Value::DOUBLE(m.objective)});
		}
		return;
	}
	bind.names = {spec.a, spec.b, "weight", "objective"};
	bind.types = {in.match_types[0], in.match_types[1], LogicalType::DOUBLE, LogicalType::DOUBLE};
	bind.BeginNative();
	for (int32_t r : out.chosen) {
		bind.Emit({in.left[(size_t)r], in.right[(size_t)r], Value::DOUBLE(in.pairs[(size_t)r].weight),
		           Value::DOUBLE(out.objective)});
	}
}

static void RunStatement(ClientContext &context, const std::string &query, PqlBindData &bind) {
	DuckHost host(context);
	try {
		pql::Statement stmt = pql::Parse(query);
		if (stmt.kind == pql::StmtKind::SAMPLE) {
			RunSampleStmt(context, stmt, bind);
			bind.Flush();
			return;
		}
		pql::Execute(query, host, bind);
	} catch (const pql::ParseError &e) {
		throw ParserException("PQL: %s", e.what());
	} catch (const pql::InputError &e) {
		throw InvalidInputException(e.what());
	}
}

static unique_ptr<FunctionData> PqlBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, vector<string> &names) {
	auto bind = make_uniq<PqlBindData>(context);
	if (input.inputs[0].IsNull()) {
		throw InvalidInputException("pql_exec: the statement is NULL");
	}
	RunStatement(context, input.inputs[0].ToString(), *bind);
	return_types = bind->types;
	names = bind->names;
	return std::move(bind);
}

static unique_ptr<FunctionData> PqlModelsBind(ClientContext &context, TableFunctionBindInput &,
                                              vector<LogicalType> &return_types, vector<string> &names) {
	auto bind = make_uniq<PqlBindData>(context);
	RunStatement(context, "SHOW MODELS", *bind);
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
		output.SetCardinality(0);
		return;
	}
	if (!state.started) {
		bind.rows->InitializeScan(state.scan);
		state.started = true;
	}
	bind.rows->Scan(state.scan, output);
}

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

static ParserExtensionParseResult PqlParseFunction(ParserExtensionInfo *, const string &query) {
	const std::string text = pql::StripStatement(query);
	if (text.empty() || !pql::IsPqlStatement(text)) {
		return ParserExtensionParseResult();
	}
	try {
		pql::Parse(text);
	} catch (const pql::ParseError &e) {
		ParserExtensionParseResult err(std::string("PQL: ") + e.what());
		err.error_location = e.position;
		return err;
	}
	return ParserExtensionParseResult(make_uniq<PqlParseData>(text));
}

static ParserExtensionPlanResult PqlPlanFunction(ParserExtensionInfo *, ClientContext &context,
                                                 unique_ptr<ParserExtensionParseData> parse_data) {
	auto &data = reinterpret_cast<PqlParseData &>(*parse_data);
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
