#pragma once

#include "pql/host.hpp"

#include <map>
#include <set>

namespace pql {

struct SessionOptions {
	bool stable_shape = false;
	bool pin_model_schemas = false;
};

namespace session {

using host::FkInfo;
using host::OutColumn;
using host::OutType;
using host::OutValue;
using host::TableInfo;

inline bool Same(const std::string &a, const std::string &b) {
	return ToUpper(a) == ToUpper(b);
}

inline void CollectFilterColumns(const FilterNode *f, std::set<std::string> &out) {
	if (!f) {
		return;
	}
	if (f->kind == FilterNode::Kind::CMP) {
		if (!f->prediction) {
			out.insert(ToUpper(f->ref.name));
		}
		return;
	}
	for (const auto &c : f->children) {
		CollectFilterColumns(c.get(), out);
	}
}

inline void ResolveTemporalLiteral(host::Host &h, Literal &lit, const char *what) {
	if (lit.kind != Literal::Kind::STRING) {
		return;
	}
	double micros = 0;
	if (!h.ParseTimestamp(lit.text, micros)) {
		throw InputError(std::string("pql: ") + what + " value '" + lit.text + "' is not a timestamp");
	}
	lit.kind = Literal::Kind::NUMBER;
	lit.number = micros;
}

inline void ResolveFilterTimestamps(host::Host &h, FilterNode *f, const TableInfo *schema) {
	if (!f || !schema) {
		return;
	}
	if (f->kind != FilterNode::Kind::CMP) {
		for (auto &c : f->children) {
			ResolveFilterTimestamps(h, c.get(), schema);
		}
		return;
	}
	if (f->prediction) {
		return;
	}
	const std::string up = ToUpper(f->ref.name);
	for (size_t i = 0; i < schema->columns.size(); i++) {
		if (ToUpper(schema->columns[i]) != up) {
			continue;
		}
		if (schema->types[i] == ColType::TIMESTAMP) {
			for (auto &lit : f->values) {
				ResolveTemporalLiteral(h, lit, "timestamp comparison");
			}
		}
		return;
	}
}

inline void ResolveExprTimestamps(host::Host &h, Expr *e, const TableInfo *schema) {
	if (!e) {
		return;
	}
	for (auto &w : e->when) {
		ResolveFilterTimestamps(h, w.get(), schema);
	}
	for (auto &a : e->args) {
		ResolveExprTimestamps(h, a.get(), schema);
	}
}

inline void ResolveAggregateTimestamps(host::Host &h, OptAggregate &a, const TableInfo *schema) {
	ResolveFilterTimestamps(h, a.filter.get(), schema);
	ResolveExprTimestamps(h, a.expr.get(), schema);
}

inline const TableInfo *FindSchema(const std::vector<TableInfo> &schema, const std::string &name,
                                   const std::string &in_schema = std::string()) {
	for (const auto &t : schema) {
		if (Same(t.name, name) && (in_schema.empty() || Same(t.schema, in_schema))) {
			return &t;
		}
	}
	return nullptr;
}

inline std::vector<ForeignKey> ForeignKeysFromSchema(const std::vector<FkInfo> &declared,
                                                     const std::vector<TableInfo> &schema) {
	std::vector<ForeignKey> fks;
	for (const auto &d : declared) {
		if (d.child_columns.size() != 1 || d.parent_columns.size() != 1) {
			continue;
		}
		ForeignKey fk;
		fk.child_table = d.child_table;
		fk.child_column = d.child_columns[0];
		fk.parent_table = d.parent_table;
		fk.parent_column = d.parent_columns[0];
		fks.push_back(fk);
	}
	auto find_col = [&](const TableInfo &t, const std::string &up) -> int {
		for (size_t i = 0; i < t.columns.size(); i++) {
			if (ToUpper(t.columns[i]) == up) {
				return (int)i;
			}
		}
		return -1;
	};
	for (const auto &t : schema) {
		for (const auto &col : t.columns) {
			const std::string up = ToUpper(col);
			if (up.size() < 3 || up == "ID") {
				continue;
			}
			bool already = false;
			for (const auto &fk : fks) {
				if (ToUpper(fk.child_table) == ToUpper(t.name) && ToUpper(fk.child_column) == up) {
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
				if (ToUpper(other.name) == ToUpper(t.name)) {
					continue;
				}
				const std::string ot = ToUpper(other.name);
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
				int idc = find_col(other, up);
				if (idc < 0) {
					idc = find_col(other, "ID");
				}
				if (idc < 0) {
					continue;
				}
				ForeignKey fk;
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

struct Pins {
	std::map<std::string, std::string> schema_of;
	std::string explicit_table, explicit_schema;
};

inline Pins PinsFor(const Statement &stmt, const Model *model, const SessionOptions &opt) {
	Pins p;
	if (model && opt.pin_model_schemas) {
		for (const auto &ts : model->table_schemas) {
			p.schema_of[ToUpper(ts.first)] = ts.second;
		}
	}
	if (!stmt.entity_schema.empty()) {
		p.explicit_table = ToUpper(stmt.entity_table);
		p.explicit_schema = stmt.entity_schema;
	}
	return p;
}

// An empty schema marks an ambiguous name: an error only if the statement needs that table.
inline std::vector<TableInfo> ResolveNames(std::vector<TableInfo> schema, const std::vector<std::string> &search_path,
                                           const Pins &pins) {
	std::map<std::string, std::vector<size_t>> by_name;
	for (size_t i = 0; i < schema.size(); i++) {
		by_name[ToUpper(schema[i].name)].push_back(i);
	}
	std::vector<TableInfo> resolved;
	for (auto &kv : by_name) {
		std::vector<size_t> cands = kv.second;
		if (kv.first == pins.explicit_table) {
			std::vector<size_t> in;
			for (size_t idx : cands) {
				if (Same(schema[idx].schema, pins.explicit_schema)) {
					in.push_back(idx);
				}
			}
			if (in.empty()) {
				throw InputError("pql: entity table '" + pins.explicit_schema + "." + schema[cands[0]].name +
				                 "' not found");
			}
			cands.swap(in);
		} else {
			auto pin = pins.schema_of.find(kv.first);
			if (pin != pins.schema_of.end()) {
				std::vector<size_t> in;
				for (size_t idx : cands) {
					if (Same(schema[idx].schema, pin->second)) {
						in.push_back(idx);
					}
				}
				if (!in.empty()) {
					cands.swap(in);
				}
			}
		}
		if (cands.size() == 1) {
			resolved.push_back(schema[cands[0]]);
			continue;
		}
		int pick = -1;
		for (const auto &sp : search_path) {
			int found = -1;
			int count = 0;
			for (size_t idx : cands) {
				if (Same(schema[idx].schema, sp)) {
					if (found < 0) {
						found = (int)idx;
					}
					count++;
				}
			}
			if (count > 1) {
				break;
			}
			if (found >= 0) {
				pick = found;
				break;
			}
		}
		if (pick >= 0) {
			resolved.push_back(schema[(size_t)pick]);
			continue;
		}
		TableInfo amb = schema[cands[0]];
		amb.columns.clear();
		amb.types.clear();
		amb.schema.clear();
		resolved.push_back(amb);
	}
	return resolved;
}

inline Frame EmptyFrame(const TableInfo &t, const std::vector<size_t> &keep) {
	Frame frame;
	frame.name = t.name;
	frame.columns.resize(keep.size());
	for (size_t k = 0; k < keep.size(); k++) {
		frame.columns[k].name = t.columns[keep[k]];
		frame.columns[k].type = t.types[keep[k]];
	}
	return frame;
}

inline Database LoadDatabase(host::Host &h, const Statement &stmt, const Model *model, const SessionOptions &opt,
                             bool schema_only, std::vector<std::pair<std::string, std::string>> *loaded = nullptr) {
	std::vector<TableInfo> schema =
	    ResolveNames(h.catalog().Tables(), h.catalog().SearchPath(), PinsFor(stmt, model, opt));
	const std::vector<ForeignKey> all_fks = ForeignKeysFromSchema(h.catalog().ForeignKeys(), schema);

	std::set<std::string> want;
	want.insert(ToUpper(stmt.entity_table));
	const std::string resource_up = stmt.kind == StmtKind::OPTIMIZE && stmt.optimize.Assigning()
	                                    ? ToUpper(stmt.optimize.assign.resources.qualifier)
	                                    : std::string();
	if (!resource_up.empty()) {
		want.insert(resource_up);
	}
	if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
		want.insert(ToUpper(stmt.target.target_table));
	}
	for (const auto &fk : all_fks) {
		if (Same(fk.parent_table, stmt.entity_table)) {
			want.insert(ToUpper(fk.child_table));
		}
	}
	for (const auto &fk : all_fks) {
		if (!Same(fk.child_table, stmt.entity_table) || Same(fk.parent_table, stmt.entity_table)) {
			continue;
		}
		want.insert(ToUpper(fk.parent_table));
		for (const auto &fk2 : all_fks) {
			if (Same(fk2.parent_table, fk.parent_table) && !Same(fk2.child_table, stmt.entity_table)) {
				want.insert(ToUpper(fk2.child_table));
			}
		}
	}
	// HOPS = 2: a child row's other parents are read too (a visit's ad, a
	// result's race), so their columns can be averaged over the entity's history.
	const int hops = (int)(model ? model->spec_stmt.options.Num("HOPS", 1) : stmt.options.Num("HOPS", 1));
	if (hops >= 2) {
		std::set<std::string> far;
		for (const auto &fk : all_fks) {
			if (want.count(ToUpper(fk.child_table)) && !Same(fk.child_table, stmt.entity_table)) {
				far.insert(ToUpper(fk.parent_table));
			}
		}
		want.insert(far.begin(), far.end());
	}
	auto has_time = [&](const TableInfo &t) {
		for (size_t i = 0; i < t.types.size(); i++) {
			if (t.types[i] == ColType::TIMESTAMP) {
				return true;
			}
		}
		for (const auto &c : t.columns) {
			const std::string up = ToUpper(c);
			if (up.find("DATE") != std::string::npos || up.find("TIME") != std::string::npos) {
				return true;
			}
		}
		return false;
	};
	{
		std::set<std::string> clock_tables;
		for (const auto &w : want) {
			const TableInfo *ct = FindSchema(schema, w);
			if (!ct || has_time(*ct)) {
				continue;
			}
			for (const auto &fk : all_fks) {
				if (ToUpper(fk.child_table) != w) {
					continue;
				}
				const TableInfo *pt = FindSchema(schema, fk.parent_table);
				if (pt && has_time(*pt)) {
					clock_tables.insert(ToUpper(fk.parent_table));
				}
			}
		}
		want.insert(clock_tables.begin(), clock_tables.end());
	}
	if (!stmt.graph_tables.empty()) {
		std::set<std::string> allow;
		allow.insert(ToUpper(stmt.entity_table));
		if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
			allow.insert(ToUpper(stmt.target.target_table));
		}
		for (const auto &g : stmt.graph_tables) {
			allow.insert(ToUpper(g));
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
		filter_cols.insert(ToUpper(stmt.anchor.name));
	}
	if (!stmt.target.ref.name.empty()) {
		filter_cols.insert(ToUpper(stmt.target.ref.name));
	}

	const std::string entity_up = ToUpper(stmt.entity_table);

	// HOPS = 2 also reads the short text columns of those tables (a status, a
	// phase), as shares. Which ones: at TRAIN, those with few distinct values; at
	// PREDICT, exactly the ones the model was built on, whatever they hold now.
	std::set<std::string> text_cols; // "TABLE.COLUMN", upper case
	if (hops >= 2 && model) {
		for (const auto &la : model->features.link_aggs) {
			for (size_t m = 0; m < la.mean_names.size(); m++) {
				if (!la.mean_cat[m].empty()) {
					const std::string tn = la.mean_hop_table[m].empty() ? la.child_table : la.mean_hop_table[m];
					text_cols.insert(ToUpper(tn) + "." + ToUpper(la.mean_names[m]));
				}
			}
		}
	} else if (hops >= 2 && !schema_only) {
		for (const auto &t : schema) {
			const std::string tup = ToUpper(t.name);
			if (t.schema.empty() || !want.count(tup) || tup == entity_up) {
				continue;
			}
			std::vector<size_t> cols;
			for (size_t c = 0; c < t.columns.size(); c++) {
				if (t.types[c] == ColType::CATEGORY) {
					cols.push_back(c);
				}
			}
			if (cols.empty()) {
				continue;
			}
			h.CheckInterrupt();
			const std::vector<int64_t> counts = h.reader().DistinctCounts(t, cols);
			for (size_t k = 0; k < cols.size() && k < counts.size(); k++) {
				if (counts[k] >= 0 && counts[k] <= 32) {
					text_cols.insert(tup + "." + ToUpper(t.columns[cols[k]]));
				}
			}
		}
	}

	Database db;
	for (const auto &t : schema) {
		if (t.schema.empty() || !want.count(ToUpper(t.name))) {
			continue;
		}
		// The entity's own text columns are features, so they are read. Elsewhere a
		// text column is still only read when a filter or a key names it.
		bool is_entity = ToUpper(t.name) == entity_up || ToUpper(t.name) == resource_up;
		if (!is_entity && hops >= 2) {
			// A table the entity points at describes the entity's rows (see below),
			// so its text is read like the entity's own.
			for (const auto &fk : all_fks) {
				if (Same(fk.child_table, stmt.entity_table) && Same(fk.parent_table, t.name)) {
					is_entity = true;
					break;
				}
			}
		}
		std::vector<size_t> keep;
		for (size_t c = 0; c < t.columns.size(); c++) {
			const ColType ty = t.types[c];
			if (ty == ColType::INVALID) {
				continue;
			}
			const std::string up = ToUpper(t.columns[c]);
			bool needed = ty != ColType::CATEGORY || is_entity;
			if (!needed && text_cols.count(ToUpper(t.name) + "." + up)) {
				needed = true;
			}
			if (!needed && filter_cols.count(up)) {
				needed = true;
			}
			if (!needed) {
				for (const auto &fk : all_fks) {
					if ((Same(fk.child_table, t.name) && ToUpper(fk.child_column) == up) ||
					    (Same(fk.parent_table, t.name) && ToUpper(fk.parent_column) == up)) {
						needed = true;
						break;
					}
				}
			}
			if (needed) {
				keep.push_back(c);
			}
		}
		h.CheckInterrupt();
		db.tables.push_back(schema_only ? EmptyFrame(t, keep) : h.reader().Load(t, keep));
		if (loaded) {
			loaded->emplace_back(t.name, t.schema);
		}
	}
	for (const auto &t : schema) {
		if (!t.schema.empty() || !want.count(ToUpper(t.name))) {
			continue;
		}
		throw InputError("pql: '" + t.name +
		                 "' exists in more than one schema and none of them is the current one. "
		                 "SET schema to the one you mean, or rename so the name is unique");
	}
	if (db.Find(stmt.entity_table) < 0) {
		throw InputError("pql: entity table '" + stmt.entity_table + "' not found");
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
		std::vector<ForeignKey> carried;
		for (const auto &fk : all_fks) {
			const int pi = db.Find(fk.parent_table);
			if (!Same(fk.child_table, stmt.entity_table) || Same(fk.parent_table, stmt.entity_table) || pi < 0) {
				continue;
			}
			Frame &ent = db.tables[(size_t)ei];
			const Frame &par = db.tables[(size_t)pi];
			const int ck = ent.Find(fk.child_column), pk = par.Find(fk.parent_column);
			if (ck < 0 || pk < 0) {
				continue;
			}
			const Column &ckc = ent.columns[(size_t)ck];
			const Column &pkc = par.columns[(size_t)pk];
			const bool text_key = ckc.type == ColType::CATEGORY && pkc.type == ColType::CATEGORY;
			if (!text_key && (ckc.type == ColType::CATEGORY || pkc.type == ColType::CATEGORY)) {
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
						rows.emplace(NumericKey(pkc.num[r]), (uint32_t)r);
					}
				}
				for (size_t r = 0; r < ent.nrows; r++) {
					if (ckc.valid[r]) {
						auto it = rows.find(NumericKey(ckc.num[r]));
						if (it != rows.end()) {
							at[r] = it->second;
						}
					}
				}
			}
			const size_t npar_cols = par.columns.size();
			for (size_t c = 0; c < npar_cols; c++) {
				const Column &pc = db.tables[(size_t)pi].columns[c];
				// The parent's clocks stay behind: a second timestamp on the entity
				// would compete with its anchor, and none of them is a feature.
				if ((int)c == pk || pc.type == ColType::TIMESTAMP || pc.type == ColType::INVALID ||
				    db.tables[(size_t)ei].Find(pc.name) >= 0) {
					continue;
				}
				Column nc;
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
					if (Same(fk2.child_table, fk.parent_table) && ToUpper(fk2.child_column) == ToUpper(pc.name) &&
					    db.Find(fk2.parent_table) >= 0 && !Same(fk2.parent_table, stmt.entity_table)) {
						ForeignKey up = fk2;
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

inline OutType KeyOutType(const Column &kc) {
	switch (kc.type) {
	case ColType::CATEGORY:
		return OutType::VARCHAR;
	case ColType::DOUBLE:
		return OutType::DOUBLE;
	case ColType::TIMESTAMP:
		return OutType::TIMESTAMP;
	default:
		return OutType::BIGINT;
	}
}

inline OutValue KeyValue(const Column &kc, size_t row) {
	if (row >= kc.valid.size() || !kc.valid[row]) {
		return OutValue::Null(KeyOutType(kc));
	}
	switch (kc.type) {
	case ColType::CATEGORY: {
		const uint32_t code = kc.code[row];
		return OutValue::Text(code < kc.dict.values.size() ? kc.dict.values[code] : std::string());
	}
	case ColType::DOUBLE:
		return OutValue::Double(kc.num[row]);
	case ColType::TIMESTAMP:
		return OutValue::Timestamp((int64_t)kc.num[row]);
	default:
		return OutValue::BigInt((int64_t)kc.num[row]);
	}
}

inline int EntityKeyColumn(const Database &db, const Frame &entity) {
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
			if (ToUpper(fk.parent_table) == ToUpper(entity.name)) {
				key_col = entity.Find(fk.parent_column);
				break;
			}
		}
	}
	return key_col;
}

inline OutValue Metric(double v) {
	return std::isnan(v) ? OutValue::Null(OutType::DOUBLE) : OutValue::Double(v);
}

class Runner {
public:
	Runner(host::Host &h, const SessionOptions &opt) : h_(h), opt_(opt) {
	}

	std::vector<OutColumn> Describe(const std::string &query) {
		Statement stmt = Prepare(query);
		Dispatch(stmt, nullptr);
		return columns_;
	}

	void Execute(const std::string &query, host::ResultSink &sink) {
		Statement stmt = Prepare(query);
		Dispatch(stmt, &sink);
		if (!began_) {
			sink.Begin(columns_);
		}
		sink.End();
	}

private:
	host::Host &h_;
	SessionOptions opt_;
	host::ResultSink *sink_ = nullptr;
	std::vector<OutColumn> columns_;
	bool began_ = false;

	CancelCheck Cancel() {
		return [this]() { h_.CheckInterrupt(); };
	}

	bool Describing() const {
		return sink_ == nullptr;
	}

	void Begin(std::vector<OutColumn> cols) {
		columns_ = std::move(cols);
		if (sink_) {
			sink_->Begin(columns_);
			began_ = true;
		}
	}
	void Emit(const std::vector<OutValue> &row) {
		sink_->Row(row);
	}

	Statement Prepare(const std::string &query) {
		Statement stmt = Parse(query);
		if (stmt.split.present) {
			ResolveTemporalLiteral(h_, stmt.split.validate_from, "SPLIT VALIDATE FROM");
			ResolveTemporalLiteral(h_, stmt.split.test_from, "SPLIT TEST FROM");
		}
		if (stmt.anchor_is_literal) {
			ResolveTemporalLiteral(h_, stmt.anchor_literal, "AT");
		}
		if (stmt.has_from) {
			ResolveTemporalLiteral(h_, stmt.backtest_from, "BACKTEST FROM");
		}
		if (stmt.has_to) {
			ResolveTemporalLiteral(h_, stmt.backtest_to, "BACKTEST TO");
		}
		if (stmt.kind == StmtKind::TRAIN || stmt.kind == StmtKind::PREDICT || stmt.kind == StmtKind::OPTIMIZE) {
			const std::vector<TableInfo> sch = h_.catalog().Tables();
			const TableInfo *entity_schema = FindSchema(sch, stmt.entity_table, stmt.entity_schema);
			ResolveFilterTimestamps(h_, stmt.filter.get(), entity_schema);
			if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
				ResolveFilterTimestamps(h_, stmt.target.filter.get(), FindSchema(sch, stmt.target.target_table));
			}
			ResolveAggregateTimestamps(h_, stmt.optimize.objective, entity_schema);
			for (auto &c : stmt.optimize.constraints) {
				ResolveAggregateTimestamps(h_, c.total, entity_schema);
			}
		}
		return stmt;
	}

	void Dispatch(Statement &stmt, host::ResultSink *sink) {
		sink_ = sink;
		switch (stmt.kind) {
		case StmtKind::TRAIN:
			RunTrain(stmt);
			break;
		case StmtKind::PREDICT:
			RunPredict(stmt);
			break;
		case StmtKind::BACKTEST:
			RunBacktest(stmt);
			break;
		case StmtKind::EXPLAIN:
			RunExplainModel(stmt);
			break;
		case StmtKind::SHOW_MODELS:
			RunShowModels();
			break;
		case StmtKind::OPTIMIZE:
			RunOptimizeStmt(stmt);
			break;
		case StmtKind::SAMPLE:
			RunSampleStmt(stmt);
			break;
		case StmtKind::DROP_MODEL:
			RunDrop(stmt);
			break;
		}
	}

	std::shared_ptr<const Model> RequireModel(const std::string &name) {
		auto model = h_.models().Get(name);
		if (!model) {
			throw InputError("pql: no model named '" + name + "'; TRAIN it first");
		}
		return model;
	}

	void RunTrain(Statement &stmt) {
		const std::vector<OutColumn> cols = {
		    {"model", OutType::VARCHAR},     {"target", OutType::VARCHAR},   {"train_rows", OutType::BIGINT},
		    {"val_rows", OutType::BIGINT},   {"test_rows", OutType::BIGINT}, {"positives", OutType::BIGINT},
		    {"metric", OutType::VARCHAR},    {"val", OutType::DOUBLE},       {"test", OutType::DOUBLE},
		    {"pr_auc", OutType::DOUBLE},     {"baseline", OutType::DOUBLE},  {"censored", OutType::BIGINT},
		    {"no_anchor", OutType::BIGINT},  {"features", OutType::BIGINT},  {"epochs", OutType::BIGINT}};
		if (Describing()) {
			columns_ = cols;
			return;
		}
		if (h_.models().ExistsForTrain(stmt.model) && !stmt.or_replace) {
			throw InputError("pql: a model named '" + stmt.model +
			                 "' already exists. Use TRAIN OR REPLACE MODEL to replace it, or DROP MODEL " +
			                 stmt.model + " first");
		}
		std::vector<std::pair<std::string, std::string>> loaded;
		Database db = LoadDatabase(h_, stmt, nullptr, opt_, false, &loaded);
		Model model;
		model.name = stmt.model;
		auto rep = TrainModel(db, stmt, model, Cancel());
		model.table_schemas = loaded;
		h_.models().Put(std::move(model), rep);
		Begin(cols);
		Emit({OutValue::Text(stmt.model), OutValue::Text(stmt.target.ToString()),
		      OutValue::BigInt((int64_t)rep.n_train), OutValue::BigInt((int64_t)rep.n_val),
		      OutValue::BigInt((int64_t)rep.n_test), OutValue::BigInt((int64_t)rep.n_positives),
		      OutValue::Text(rep.metric_name), Metric(rep.val_metric), Metric(rep.test_metric), Metric(rep.pr_auc),
		      rep.baseline_metric > 0 ? OutValue::Double(rep.baseline_metric) : OutValue::Null(OutType::DOUBLE),
		      OutValue::BigInt((int64_t)rep.n_censored), OutValue::BigInt((int64_t)rep.n_no_anchor),
		      OutValue::BigInt(rep.width), OutValue::BigInt(rep.epochs_run)});
	}

	Statement WithModelEntity(const Statement &stmt, const Model &model) {
		Statement effective = stmt;
		if (effective.entity_table.empty()) {
			effective.entity_table = model.spec_stmt.entity_table;
			effective.entity_schema = model.spec_stmt.entity_schema;
		}
		return effective;
	}

	void RunPredict(Statement &stmt) {
		auto model = RequireModel(stmt.model);
		Statement effective = WithModelEntity(stmt, *model);
		Database db = LoadDatabase(h_, effective, model.get(), opt_, Describing());
		std::vector<Prediction> preds;
		if (!Describing()) {
			preds = pql::RunPredict(db, *model, effective, Cancel());
		}
		const Frame &entity = db.At(effective.entity_table);
		const int key_col = EntityKeyColumn(db, entity);
		const OutType key_type = key_col >= 0 ? KeyOutType(entity.columns[(size_t)key_col]) : OutType::BIGINT;
		const bool generated_anchor = model->spec_stmt.every.present;
		const int anchor_out =
		    (effective.anchor_is_literal || generated_anchor) ? -1 : ResolveAnchorColumn(entity, effective);
		const bool literal_anchor =
		    (effective.anchor_is_literal || generated_anchor) && (!preds.empty() || opt_.stable_shape || Describing());
		const bool with_anchor = anchor_out >= 0 || literal_anchor;
		std::vector<OutColumn> cols;
		cols.push_back({key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"), key_type});
		if (with_anchor) {
			cols.push_back(
			    {anchor_out >= 0 ? entity.columns[(size_t)anchor_out].name : std::string("anchor"), OutType::TIMESTAMP});
		}
		cols.push_back({"prediction", OutType::DOUBLE});
		Begin(cols);
		if (Describing()) {
			return;
		}
		for (const auto &p : preds) {
			OutValue key = key_col < 0 ? OutValue::BigInt((int64_t)p.entity_row)
			                           : KeyValue(entity.columns[(size_t)key_col], p.entity_row);
			if (with_anchor) {
				Emit({key, OutValue::Timestamp((int64_t)p.anchor), OutValue::Double(p.value)});
			} else {
				Emit({key, OutValue::Double(p.value)});
			}
		}
	}

	void RunExplainModel(Statement &stmt) {
		const std::vector<OutColumn> cols = {
		    {"feature", OutType::VARCHAR}, {"slots", OutType::BIGINT}, {"importance", OutType::DOUBLE}};
		auto model = RequireModel(stmt.model);
		if (Describing()) {
			columns_ = cols;
			return;
		}
		Statement effective = WithModelEntity(stmt, *model);
		Database db = LoadDatabase(h_, effective, model.get(), opt_, false);
		auto imp = pql::RunExplain(db, *model, effective, Cancel());
		Begin(cols);
		for (const auto &f : imp) {
			Emit({OutValue::Text(f.feature), OutValue::BigInt((int64_t)f.slots), Metric(f.drop)});
		}
	}

	void RunBacktest(Statement &stmt) {
		auto model = RequireModel(stmt.model);
		Statement effective = WithModelEntity(stmt, *model);
		Database db = LoadDatabase(h_, effective, model.get(), opt_, Describing());
		std::vector<BacktestRow> rows;
		if (!Describing()) {
			rows = pql::RunBacktest(db, *model, effective, Cancel());
		}
		const Frame &entity = db.At(effective.entity_table);
		const int key_col = EntityKeyColumn(db, entity);
		const OutType key_type = key_col >= 0 ? KeyOutType(entity.columns[(size_t)key_col]) : OutType::BIGINT;
		Begin({{key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"), key_type},
		       {"anchor", OutType::TIMESTAMP},
		       {"predicted", OutType::DOUBLE},
		       {"actual", OutType::DOUBLE},
		       {"error", OutType::DOUBLE},
		       {"baseline", OutType::DOUBLE}});
		if (Describing()) {
			return;
		}
		for (const auto &r : rows) {
			OutValue key = key_col < 0 ? OutValue::BigInt((int64_t)r.entity_row)
			                           : KeyValue(entity.columns[(size_t)key_col], r.entity_row);
			Emit({key, OutValue::Timestamp((int64_t)r.anchor), OutValue::Double(r.predicted),
			      OutValue::Double(r.actual), OutValue::Double(r.predicted - r.actual), OutValue::Double(r.baseline)});
		}
	}

	struct OptimizeShape {
		bool choosing = false;
		bool assigning = false;
		int lever_col = -1;
		bool begin_is_timestamp = false;
		bool has_plan = false;
	};

	OptimizeShape DescribeOptimize(const Database &db, const Frame &entity, const Statement &stmt) {
		OptimizeShape s;
		const OptimizeSpec &spec = stmt.optimize;
		s.assigning = spec.Assigning();
		s.choosing = s.assigning || spec.Choosing();
		if (s.choosing) {
			s.lever_col = entity.Find(s.assigning ? spec.assign.lever.name : spec.lever.name);
		}
		if (s.assigning && spec.assign.sequenced) {
			const AssignSpec &a = spec.assign;
			if (a.has_window) {
				const int wf = entity.Find(a.window_from.name);
				s.begin_is_timestamp = wf >= 0 && entity.columns[(size_t)wf].type == ColType::TIMESTAMP;
			}
			if (!a.free_from.name.empty()) {
				const int rt = db.Find(a.resources.qualifier);
				if (rt >= 0) {
					const Frame &res = db.tables[(size_t)rt];
					const int ff = res.Find(a.free_from.name);
					if (ff >= 0) {
						s.begin_is_timestamp = res.columns[(size_t)ff].type == ColType::TIMESTAMP;
					}
				}
			}
		}
		return s;
	}

	void RunOptimizeStmt(Statement &stmt) {
		std::shared_ptr<const Model> model;
		if (!stmt.model.empty()) {
			model = RequireModel(stmt.model);
		}
		const OptimizeSpec &spec = stmt.optimize;
		if (spec.explain) {
			const std::vector<OutColumn> cols = {
			    {"measure", OutType::VARCHAR}, {"value", OutType::DOUBLE}, {"bound", OutType::DOUBLE}};
			if (Describing()) {
				columns_ = cols;
				return;
			}
		}
		Statement load = stmt;
		if (model) {
			load.target = model->spec_stmt.target;
		}
		Database db = LoadDatabase(h_, load, model.get(), opt_, Describing());
		OptimizeOutcome out;
		OptimizeShape shape;
		if (Describing()) {
			shape = DescribeOptimize(db, db.At(stmt.entity_table), stmt);
		} else {
			out = pql::RunOptimize(db, model.get(), stmt, Cancel());
			shape.choosing = out.choosing;
			shape.assigning = out.assigning;
			shape.lever_col = out.lever_col;
			shape.begin_is_timestamp = out.begin_is_timestamp;
			shape.has_plan = !out.plan.empty();
		}

		if (spec.explain) {
			Begin({{"measure", OutType::VARCHAR}, {"value", OutType::DOUBLE}, {"bound", OutType::DOUBLE}});
			const OutValue none = OutValue::Null(OutType::DOUBLE);
			Emit({OutValue::Text("objective"), OutValue::Double(out.objective), OutValue::Double(out.bound)});
			if (out.has_status_quo) {
				Emit({OutValue::Text("status quo"), OutValue::Double(out.status_quo), none});
			}
			for (size_t j = 0; j < spec.constraints.size(); j++) {
				if (out.assigning) {
					for (size_t r = 0; r < out.resources; r++) {
						Emit({OutValue::Text(spec.constraints[j].ToString() + " for " + out.choices[r].ToString()),
						      OutValue::Double(out.usage_per[j][r]),
						      OutValue::Double(out.caps_per[j * out.resources + r])});
					}
					continue;
				}
				Emit({OutValue::Text(spec.constraints[j].ToString()), OutValue::Double(out.usage[j]),
				      OutValue::Double(spec.constraints[j].limit.number)});
			}
			Emit({OutValue::Text("rows"), OutValue::Double((double)out.candidates), none});
			if (out.choosing) {
				const Ref &lever_ref = out.assigning ? spec.assign.lever : spec.lever;
				for (size_t k = 0; k < out.choices.size(); k++) {
					Emit({OutValue::Text(lever_ref.ToString() + " = " + out.choices[k].ToString()),
					      OutValue::Double((double)out.counts[k]), none});
				}
			} else {
				Emit({OutValue::Text("selected"), OutValue::Double((double)out.counts[1]), none});
			}
			return;
		}

		const Frame &entity = db.At(stmt.entity_table);
		const int key_col = EntityKeyColumn(db, entity);
		const OutType key_type = key_col >= 0 ? KeyOutType(entity.columns[(size_t)key_col]) : OutType::BIGINT;
		Statement eff = stmt;
		if (model && eff.anchor.name.empty() && !eff.anchor_is_literal) {
			eff.anchor = model->spec_stmt.anchor;
		}
		if (model) {
			eff.every = model->spec_stmt.every;
		}
		const bool generated_anchor = model && model->spec_stmt.every.present;
		const int anchor_out = !model                                        ? -1
		                       : (eff.anchor_is_literal || generated_anchor) ? -1
		                                                                     : ResolveAnchorColumn(entity, eff);
		const bool with_anchor =
		    model && (anchor_out >= 0 || ((eff.anchor_is_literal || generated_anchor) &&
		                                  (shape.has_plan || opt_.stable_shape || Describing())));
		OutType lever_type = OutType::VARCHAR;
		const Column *lever = shape.lever_col >= 0 ? &entity.columns[(size_t)shape.lever_col] : nullptr;
		if (lever) {
			switch (lever->type) {
			case ColType::CATEGORY:
				lever_type = OutType::VARCHAR;
				break;
			case ColType::INT64:
				lever_type = OutType::BIGINT;
				break;
			case ColType::BOOL:
				lever_type = OutType::BOOL;
				break;
			default:
				lever_type = OutType::DOUBLE;
				break;
			}
		}
		const bool lever_out = lever != nullptr || shape.assigning;
		auto lever_value = [&](int k) -> OutValue {
			const Literal &v = out.choices[(size_t)k];
			if (!lever) {
				return OutValue::Text(v.kind == Literal::Kind::STRING ? v.text : v.ToString());
			}
			switch (lever->type) {
			case ColType::CATEGORY:
				return OutValue::Text(v.text);
			case ColType::INT64:
				return OutValue::BigInt((int64_t)v.number);
			case ColType::BOOL:
				return OutValue::Bool(v.number != 0.0);
			default:
				return OutValue::Double(v.number);
			}
		};
		const OutType begin_type = shape.begin_is_timestamp ? OutType::TIMESTAMP : OutType::DOUBLE;
		std::vector<OutColumn> cols;
		cols.push_back({key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"), key_type});
		if (with_anchor) {
			cols.push_back(
			    {anchor_out >= 0 ? entity.columns[(size_t)anchor_out].name : std::string("anchor"), OutType::TIMESTAMP});
		}
		if (lever_out) {
			cols.push_back({lever ? lever->name : stmt.optimize.assign.lever.name, lever_type});
		}
		if (model) {
			cols.push_back({"prediction", OutType::DOUBLE});
		}
		cols.push_back({"objective", OutType::DOUBLE});
		if (shape.assigning) {
			cols.push_back({"sequence", OutType::BIGINT});
			cols.push_back({"begin", begin_type});
			cols.push_back({"setup", OutType::DOUBLE});
			cols.push_back({"duration", OutType::DOUBLE});
		}
		Begin(cols);
		if (Describing()) {
			return;
		}
		std::vector<OutValue> row;
		for (const auto &r : out.plan) {
			row.clear();
			row.push_back(key_col < 0 ? OutValue::BigInt((int64_t)r.entity_row)
			                          : KeyValue(entity.columns[(size_t)key_col], r.entity_row));
			if (with_anchor) {
				row.push_back(OutValue::Timestamp((int64_t)r.anchor));
			}
			if (lever_out) {
				row.push_back(lever_value(r.choice));
			}
			if (model) {
				row.push_back(OutValue::Double(r.prediction));
			}
			row.push_back(OutValue::Double(r.objective));
			if (out.assigning) {
				const bool placed = r.sequence >= 0;
				row.push_back(placed ? OutValue::BigInt(r.sequence) : OutValue::Null(OutType::BIGINT));
				if (!placed) {
					row.push_back(OutValue::Null(begin_type));
				} else if (out.begin_is_timestamp) {
					row.push_back(OutValue::Timestamp((int64_t)std::llround(r.begin)));
				} else {
					row.push_back(OutValue::Double(r.begin));
				}
				row.push_back(placed ? OutValue::Double(r.setup) : OutValue::Null(OutType::DOUBLE));
				row.push_back(placed ? OutValue::Double(r.duration) : OutValue::Null(OutType::DOUBLE));
			}
			Emit(row);
		}
	}

	// ---- SAMPLE -----------------------------------------------------------
	//
	// SAMPLE reads up to three tables through the host's reader: every piece of
	// evidence is already a number in a column, so there is nothing to featurize
	// and no model to load. The candidate pairs come first, because the other two
	// tables refer to them.

	// A table SAMPLE names, with the columns it asked for, in the order asked.
	struct SampleTable {
		Frame frame;
		std::vector<int> col; // per requested column: its index in `frame`
	};

	const TableInfo *SampleInfo(const std::vector<TableInfo> &schema, const std::string &table, const char *what) {
		const TableInfo *t = FindSchema(schema, table);
		if (!t) {
			throw InputError(std::string("pql: SAMPLE could not read ") + what + ": there is no table '" + table +
			                 "'");
		}
		if (t->schema.empty()) {
			throw InputError("pql: '" + t->name +
			                 "' exists in more than one schema and none of them is the current one. "
			                 "SET schema to the one you mean, or rename so the name is unique");
		}
		return t;
	}

	static int SampleColumn(const TableInfo &t, const std::string &name, const char *what) {
		for (size_t i = 0; i < t.columns.size(); i++) {
			if (Same(t.columns[i], name)) {
				if (t.types[i] == ColType::INVALID) {
					throw InputError(std::string("pql: SAMPLE could not read ") + what + ": column '" + name +
					                 "' of '" + t.name + "' has a type it cannot use");
				}
				return (int)i;
			}
		}
		throw InputError(std::string("pql: SAMPLE could not read ") + what + ": '" + t.name + "' has no column '" +
		                 name + "'");
	}

	SampleTable LoadSampleTable(const TableInfo &t, const std::vector<std::string> &names, const char *what,
	                            bool schema_only) {
		SampleTable out;
		std::vector<size_t> keep;
		for (const auto &n : names) {
			const size_t c = (size_t)SampleColumn(t, n, what);
			size_t at = 0;
			while (at < keep.size() && keep[at] != c) {
				at++;
			}
			if (at == keep.size()) {
				keep.push_back(c);
			}
			out.col.push_back((int)at);
		}
		h_.CheckInterrupt();
		out.frame = schema_only ? EmptyFrame(t, keep) : h_.reader().Load(t, keep);
		return out;
	}

	static OutType CellType(const Column &c) {
		switch (c.type) {
		case ColType::CATEGORY:
			return OutType::VARCHAR;
		case ColType::DOUBLE:
			return OutType::DOUBLE;
		case ColType::TIMESTAMP:
			return OutType::TIMESTAMP;
		case ColType::BOOL:
			return OutType::BOOL;
		default:
			return OutType::BIGINT;
		}
	}
	static OutValue CellValue(const Column &c, size_t row) {
		if (row >= c.valid.size() || !c.valid[row]) {
			return OutValue::Null(CellType(c));
		}
		switch (c.type) {
		case ColType::CATEGORY:
			return OutValue::Text(c.code[row] < c.dict.values.size() ? c.dict.values[c.code[row]] : std::string());
		case ColType::DOUBLE:
			return OutValue::Double(c.num[row]);
		case ColType::TIMESTAMP:
			return OutValue::Timestamp((int64_t)c.num[row]);
		case ColType::BOOL:
			return OutValue::Bool(c.num[row] != 0.0);
		default:
			return OutValue::BigInt((int64_t)c.num[row]);
		}
	}
	// How a value reads: two values are the same thing when they print the same.
	static std::string CellText(const Column &c, size_t row) {
		switch (c.type) {
		case ColType::CATEGORY:
			return c.code[row] < c.dict.values.size() ? c.dict.values[c.code[row]] : std::string();
		case ColType::BOOL:
			return c.num[row] != 0.0 ? "true" : "false";
		case ColType::DOUBLE: {
			const double v = c.num[row];
			char buf[40];
			if (v == std::floor(v) && std::fabs(v) < 1e15) {
				std::snprintf(buf, sizeof(buf), "%.1f", v);
			} else {
				std::snprintf(buf, sizeof(buf), "%.17g", v);
			}
			return buf;
		}
		default:
			return std::to_string((int64_t)c.num[row]);
		}
	}
	static double SampleNumber(const Column &c, size_t row, bool &ok) {
		ok = c.type != ColType::CATEGORY && row < c.valid.size() && c.valid[row] && std::isfinite(c.num[row]);
		return ok ? c.num[row] : 0.0;
	}

	void RunSampleStmt(Statement &stmt) {
		const SampleSpec &spec = stmt.sample;
		const std::vector<TableInfo> schema = ResolveNames(h_.catalog().Tables(), h_.catalog().SearchPath(), Pins());
		const TableInfo *pairs_info = SampleInfo(schema, stmt.entity_table, "the candidate pairs");
		const SampleTable pt =
		    LoadSampleTable(*pairs_info, {spec.a, spec.b, spec.weight}, "the candidate pairs", Describing());
		const Column &ca = pt.frame.columns[(size_t)pt.col[0]];
		const Column &cb = pt.frame.columns[(size_t)pt.col[1]];
		const Column &cw = pt.frame.columns[(size_t)pt.col[2]];
		if (spec.trace) {
			Begin({{"step", OutType::BIGINT},
			       {"sweep", OutType::BIGINT},
			       {spec.a, CellType(ca)},
			       {spec.b, CellType(cb)},
			       {"chosen", OutType::BOOL},
			       {"objective", OutType::DOUBLE}});
		} else {
			Begin({{spec.a, CellType(ca)},
			       {spec.b, CellType(cb)},
			       {"weight", OutType::DOUBLE},
			       {"objective", OutType::DOUBLE}});
		}
		if (Describing()) {
			return;
		}

		// Things are whatever the two MATCH columns hold; they are numbered as they appear.
		std::unordered_map<std::string, int32_t> thing_id;
		std::unordered_map<uint64_t, int32_t> pair_id; // the two things of a pair -> its index
		auto pair_key = [](int32_t a, int32_t b) {
			return ((uint64_t)(uint32_t)std::min(a, b) << 32) | (uint64_t)(uint32_t)std::max(a, b);
		};
		std::vector<SamplePair> pairs;
		std::vector<uint32_t> pair_row; // the row of the candidates table each pair came from
		for (size_t r = 0; r < pt.frame.nrows; r++) {
			if (!ca.valid[r] || !cb.valid[r]) {
				continue; // a row that names no pair proposes nothing
			}
			const std::string ta = CellText(ca, r), tb = CellText(cb, r);
			bool ok = false;
			const double w = SampleNumber(cw, r, ok);
			if (!ok) {
				throw InputError("pql: SAMPLE needs a finite weight on every pair; (" + ta + ", " + tb + ") has none");
			}
			SamplePair p;
			p.a = thing_id.emplace(ta, (int32_t)thing_id.size()).first->second;
			p.b = thing_id.emplace(tb, (int32_t)thing_id.size()).first->second;
			p.weight = w;
			if (p.a == p.b) {
				throw InputError("pql: SAMPLE cannot pair " + ta + " with itself");
			}
			if (!pair_id.emplace(pair_key(p.a, p.b), (int32_t)pairs.size()).second) {
				throw InputError("pql: SAMPLE found the pair (" + ta + ", " + tb +
				                 ") twice; keep one row per pair, for example WHERE " + spec.a + " < " + spec.b);
			}
			pairs.push_back(p);
			pair_row.push_back((uint32_t)r);
		}
		// The candidate pair joining these two values, either way round, or -1 when there is none.
		auto pair_of = [&](const Column &xa, const Column &xb, size_t r) -> int32_t {
			if (!xa.valid[r] || !xb.valid[r]) {
				return -1;
			}
			auto ia = thing_id.find(CellText(xa, r)), ib = thing_id.find(CellText(xb, r));
			if (ia == thing_id.end() || ib == thing_id.end()) {
				return -1;
			}
			auto it = pair_id.find(pair_key(ia->second, ib->second));
			return it == pair_id.end() ? -1 : it->second;
		};
		auto score_of = [&](const Column &sc, size_t r, const char *what, const std::string &name) {
			bool ok = false;
			const double v = SampleNumber(sc, r, ok);
			if (!ok) {
				throw InputError(std::string("pql: SAMPLE needs a finite score for ") + what + " " + name);
			}
			return v;
		};

		// TOGETHER: one group per value of the group column. A group naming a pair
		// that is not a candidate can never be complete, so it is left out whole.
		std::vector<SampleGroup> groups;
		if (!spec.groups.empty()) {
			const TableInfo *gi = SampleInfo(schema, spec.groups, "the groups");
			const SampleTable gt =
			    LoadSampleTable(*gi, {spec.group, spec.group_a, spec.group_b, spec.score}, "the groups", false);
			const Column &gid = gt.frame.columns[(size_t)gt.col[0]];
			const Column &ga = gt.frame.columns[(size_t)gt.col[1]];
			const Column &gb = gt.frame.columns[(size_t)gt.col[2]];
			const Column &gs = gt.frame.columns[(size_t)gt.col[3]];
			std::vector<uint32_t> order;
			for (size_t r = 0; r < gt.frame.nrows; r++) {
				if (gid.valid[r]) {
					order.push_back((uint32_t)r);
				}
			}
			// In the order of the group column, the way ORDER BY would give it.
			std::stable_sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) {
				if (gid.type == ColType::CATEGORY) {
					return gid.dict.values[gid.code[x]] < gid.dict.values[gid.code[y]];
				}
				return gid.num[x] < gid.num[y];
			});
			std::string current;
			bool open = false, usable = true;
			auto close = [&]() {
				if (open && !usable) {
					groups.pop_back();
				}
			};
			for (const uint32_t r : order) {
				const std::string name = CellText(gid, r);
				const double score = score_of(gs, r, "group", name);
				if (!open || name != current) {
					close();
					groups.emplace_back();
					groups.back().score = score;
					current = name;
					open = usable = true;
				} else if (groups.back().score != score) {
					throw InputError("pql: group " + name + " has two different scores; a group has one");
				}
				const int32_t pair = pair_of(ga, gb, r);
				if (pair < 0) {
					usable = false;
				} else {
					groups.back().pairs.push_back(pair);
				}
			}
			close();
		}

		// APART: which pairs meet at which point. A row naming a pair that is not a
		// candidate says nothing, since that pair is never chosen.
		std::vector<SamplePoint> points;
		if (!spec.points.empty()) {
			const TableInfo *pi = SampleInfo(schema, spec.points, "the points");
			const SampleTable qt = LoadSampleTable(
			    *pi, {spec.point, spec.point_a, spec.point_b, spec.point_score}, "the points", false);
			const Column &qid = qt.frame.columns[(size_t)qt.col[0]];
			const Column &qa = qt.frame.columns[(size_t)qt.col[1]];
			const Column &qb = qt.frame.columns[(size_t)qt.col[2]];
			const Column &qs = qt.frame.columns[(size_t)qt.col[3]];
			std::unordered_map<std::string, int32_t> point_id;
			for (size_t r = 0; r < qt.frame.nrows; r++) {
				if (!qid.valid[r]) {
					continue;
				}
				const std::string name = CellText(qid, r);
				const double score = score_of(qs, r, "point", name);
				auto slot = point_id.emplace(name, (int32_t)points.size());
				if (slot.second) {
					points.emplace_back();
					points.back().score = score;
				} else if (points[(size_t)slot.first->second].score != score) {
					throw InputError("pql: point " + name + " has two different scores; a point has one");
				}
				const int32_t pair = pair_of(qa, qb, r);
				if (pair >= 0) {
					points[(size_t)slot.first->second].pairs.push_back(pair);
				}
			}
		}

		SampleOptions sopt;
		sopt.chains = (int)spec.chains;
		sopt.sweeps = (int)spec.sweeps;
		sopt.seed = (uint64_t)spec.seed;
		sopt.trace = spec.trace;
		SampleResult res;
		if (!pairs.empty()) {
			MatchSampler sampler((int32_t)thing_id.size(), pairs, groups, points);
			res = sampler.Run(sopt, Cancel());
		}
		if (spec.trace) {
			int64_t step = 0;
			for (const SampleMove &m : res.moves) {
				const size_t r = pair_row[(size_t)m.pair];
				Emit({OutValue::BigInt(++step), OutValue::BigInt(m.sweep), CellValue(ca, r), CellValue(cb, r),
				      OutValue::Bool(m.added), OutValue::Double(m.objective)});
			}
			return;
		}
		for (const int32_t p : res.chosen) {
			const size_t r = pair_row[(size_t)p];
			Emit({CellValue(ca, r), CellValue(cb, r), OutValue::Double(pairs[(size_t)p].weight),
			      OutValue::Double(res.objective)});
		}
	}

	void RunShowModels() {
		Begin({{"model", OutType::VARCHAR},
		       {"target", OutType::VARCHAR},
		       {"entity", OutType::VARCHAR},
		       {"kind", OutType::VARCHAR},
		       {"features", OutType::BIGINT},
		       {"statement", OutType::VARCHAR}});
		if (Describing()) {
			return;
		}
		for (const auto &m : h_.models().List()) {
			Emit({OutValue::Text(m->name), OutValue::Text(m->spec_stmt.target.ToString()),
			      OutValue::Text(m->spec_stmt.entity_table),
			      OutValue::Text(m->target.classification ? "classification" : "regression"),
			      OutValue::BigInt(m->features.width), OutValue::Text(m->spec_stmt.ToString())});
		}
	}

	void RunDrop(Statement &stmt) {
		Begin({{"dropped", OutType::BOOL}});
		if (Describing()) {
			return;
		}
		const bool dropped = h_.models().Drop(stmt.model);
		if (!dropped && !stmt.if_exists) {
			throw InputError("pql: no model named '" + stmt.model + "'; use DROP MODEL IF EXISTS to ignore that");
		}
		Emit({OutValue::Bool(dropped)});
	}
};

} // namespace session

inline void Execute(const std::string &query, host::Host &h, host::ResultSink &sink,
                    const SessionOptions &opt = SessionOptions()) {
	session::Runner(h, opt).Execute(query, sink);
}

inline std::vector<host::OutColumn> Describe(const std::string &query, host::Host &h,
                                             const SessionOptions &opt = SessionOptions()) {
	return session::Runner(h, opt).Describe(query);
}

} // namespace pql
