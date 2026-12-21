#pragma once

#include "pql/pql.hpp"

namespace pql {

// 2: tree and blended learners, two-hop and share aggregates, label history.
static const uint32_t kArtifactFormat = 2;
static const char kArtifactMagic[4] = {'P', 'Q', 'L', 'M'};

class ArtifactWriter {
public:
	std::string bytes;

	void U8(uint8_t v) {
		bytes.push_back((char)v);
	}
	void U32(uint32_t v) {
		for (int i = 0; i < 4; i++) {
			bytes.push_back((char)((v >> (8 * i)) & 0xFF));
		}
	}
	void U64(uint64_t v) {
		for (int i = 0; i < 8; i++) {
			bytes.push_back((char)((v >> (8 * i)) & 0xFF));
		}
	}
	void I32(int32_t v) {
		U32((uint32_t)v);
	}
	void F64(double v) {
		uint64_t u;
		std::memcpy(&u, &v, 8);
		U64(u);
	}
	void F32(float v) {
		uint32_t u;
		std::memcpy(&u, &v, 4);
		U32(u);
	}
	void Bool(bool v) {
		U8(v ? 1 : 0);
	}
	void Str(const std::string &s) {
		U64(s.size());
		bytes.append(s);
	}
	void Floats(const std::vector<float> &v) {
		U64(v.size());
		for (float f : v) {
			F32(f);
		}
	}
	void Doubles(const std::vector<double> &v) {
		U64(v.size());
		for (double d : v) {
			F64(d);
		}
	}
	void Ints(const std::vector<int> &v) {
		U64(v.size());
		for (int i : v) {
			I32(i);
		}
	}
	void Strs(const std::vector<std::string> &v) {
		U64(v.size());
		for (const auto &s : v) {
			Str(s);
		}
	}
};

class ArtifactReader {
public:
	explicit ArtifactReader(const std::string &b) : b_(b) {
	}

	uint8_t U8() {
		Need(1);
		return (uint8_t)b_[p_++];
	}
	uint32_t U32() {
		Need(4);
		uint32_t v = 0;
		for (int i = 0; i < 4; i++) {
			v |= (uint32_t)(uint8_t)b_[p_++] << (8 * i);
		}
		return v;
	}
	uint64_t U64() {
		Need(8);
		uint64_t v = 0;
		for (int i = 0; i < 8; i++) {
			v |= (uint64_t)(uint8_t)b_[p_++] << (8 * i);
		}
		return v;
	}
	int32_t I32() {
		return (int32_t)U32();
	}
	double F64() {
		const uint64_t u = U64();
		double v;
		std::memcpy(&v, &u, 8);
		return v;
	}
	float F32() {
		const uint32_t u = U32();
		float v;
		std::memcpy(&v, &u, 4);
		return v;
	}
	bool Bool() {
		return U8() != 0;
	}
	size_t Count(size_t elem_bytes) {
		const uint64_t n = U64();
		if (elem_bytes && n > (b_.size() - p_) / elem_bytes) {
			Corrupt();
		}
		return (size_t)n;
	}
	std::string Str() {
		const size_t n = Count(1);
		std::string s = b_.substr(p_, n);
		p_ += n;
		return s;
	}
	std::vector<float> Floats() {
		std::vector<float> v(Count(4));
		for (auto &f : v) {
			f = F32();
		}
		return v;
	}
	std::vector<double> Doubles() {
		std::vector<double> v(Count(8));
		for (auto &d : v) {
			d = F64();
		}
		return v;
	}
	std::vector<int> Ints() {
		std::vector<int> v(Count(4));
		for (auto &i : v) {
			i = I32();
		}
		return v;
	}
	std::vector<std::string> Strs() {
		std::vector<std::string> v(Count(8));
		for (auto &s : v) {
			s = Str();
		}
		return v;
	}
	bool AtEnd() const {
		return p_ == b_.size();
	}

private:
	const std::string &b_;
	size_t p_ = 0;

	void Need(size_t n) {
		if (b_.size() - p_ < n) {
			Corrupt();
		}
	}
	[[noreturn]] static void Corrupt() {
		throw std::runtime_error("pql: the stored model is truncated or corrupt");
	}
};

namespace artifact {

inline void CollectFilterLiterals(FilterNode *f, std::vector<Literal *> &out) {
	if (!f) {
		return;
	}
	for (auto &v : f->values) {
		out.push_back(&v);
	}
	for (auto &c : f->children) {
		CollectFilterLiterals(c.get(), out);
	}
}

inline std::vector<Literal *> StatementLiterals(Statement &s) {
	std::vector<Literal *> out = {&s.anchor_literal, &s.split.validate_from, &s.split.test_from, &s.backtest_from,
	                              &s.backtest_to};
	CollectFilterLiterals(s.filter.get(), out);
	CollectFilterLiterals(s.target.filter.get(), out);
	return out;
}

inline void WriteCat(ArtifactWriter &w, const FeatureSpec::CatCol &c) {
	w.I32(c.index);
	w.Str(c.name);
	w.Bool(c.one_hot);
	w.Bool(c.has_other);
	w.Strs(c.labels);
	w.Doubles(c.freqs);
	w.F64(c.freq_other);
	w.F64(c.freq_mean);
	w.F64(c.freq_sd);
}

inline FeatureSpec::CatCol ReadCat(ArtifactReader &r) {
	FeatureSpec::CatCol c;
	c.index = r.I32();
	c.name = r.Str();
	c.one_hot = r.Bool();
	c.has_other = r.Bool();
	c.labels = r.Strs();
	c.freqs = r.Doubles();
	c.freq_other = r.F64();
	c.freq_mean = r.F64();
	c.freq_sd = r.F64();
	return c;
}

inline void WriteFeatures(ArtifactWriter &w, const FeatureSpec &f) {
	w.U64(f.self_cols.size());
	for (const auto &sc : f.self_cols) {
		w.I32(sc.index);
		w.Str(sc.name);
		w.F64(sc.mean);
		w.F64(sc.sd);
	}
	w.U64(f.cat_cols.size());
	for (const auto &cc : f.cat_cols) {
		WriteCat(w, cc);
	}
	w.U64(f.link_aggs.size());
	for (const auto &la : f.link_aggs) {
		w.I32(la.link);
		w.Str(la.child_table);
		w.Str(la.child_key);
		w.Str(la.via_table);
		w.Str(la.via_key);
		w.Ints(la.mean_cols);
		w.Strs(la.mean_names);
		w.Doubles(la.mean_mu);
		w.Doubles(la.mean_sd);
		w.Strs(la.mean_hop_table);
		w.Strs(la.mean_hop_key);
		w.Strs(la.mean_cat);
	}
	w.U64(f.label_lags.size());
	for (const auto &ll : f.label_lags) {
		w.Str(ll.via_table);
		w.Str(ll.via_key);
		w.Str(ll.cat_name);
		w.Str(ll.label_name);
		w.Str(ll.anchor_name);
		w.F64(ll.horizon);
		w.F64(ll.mu);
		w.F64(ll.sd);
	}
	w.Bool(f.anchor_cycles);
	w.I32(f.width);
}

inline FeatureSpec ReadFeatures(ArtifactReader &r) {
	FeatureSpec f;
	f.self_cols.resize(r.Count(0));
	for (auto &sc : f.self_cols) {
		sc.index = r.I32();
		sc.name = r.Str();
		sc.mean = r.F64();
		sc.sd = r.F64();
	}
	const size_t ncat = r.Count(0);
	for (size_t i = 0; i < ncat; i++) {
		f.cat_cols.push_back(ReadCat(r));
	}
	f.link_aggs.resize(r.Count(0));
	for (auto &la : f.link_aggs) {
		la.link = r.I32();
		la.child_table = r.Str();
		la.child_key = r.Str();
		la.via_table = r.Str();
		la.via_key = r.Str();
		la.mean_cols = r.Ints();
		la.mean_names = r.Strs();
		la.mean_mu = r.Doubles();
		la.mean_sd = r.Doubles();
		la.mean_hop_table = r.Strs();
		la.mean_hop_key = r.Strs();
		la.mean_cat = r.Strs();
		// The entries are parallel vectors; a stored model that disagrees with
		// itself would index past the end of one of them.
		const size_t n = la.mean_names.size();
		if (la.mean_cols.size() != n || la.mean_mu.size() != n || la.mean_sd.size() != n ||
		    la.mean_hop_table.size() != n || la.mean_hop_key.size() != n || la.mean_cat.size() != n) {
			throw std::runtime_error("pql: the stored model is truncated or corrupt");
		}
		// Resolved against the frames of each statement by Rebind.
		la.mean_code.assign(n, 0u);
		la.mean_hop.assign(n, -1);
	}
	f.label_lags.resize(r.Count(0));
	for (auto &ll : f.label_lags) {
		ll.via_table = r.Str();
		ll.via_key = r.Str();
		ll.cat_name = r.Str();
		ll.label_name = r.Str();
		ll.anchor_name = r.Str();
		ll.horizon = r.F64();
		ll.mu = r.F64();
		ll.sd = r.F64();
	}
	f.anchor_cycles = r.Bool();
	f.width = r.I32();
	return f;
}

inline void WriteMlp(ArtifactWriter &w, const MlpLearner &m) {
	w.I32(m.hidden);
	w.I32(m.best_epoch);
	w.Floats(m.w1);
	w.Floats(m.b1);
	w.Floats(m.w2);
	w.Floats(m.b2);
	w.Floats(m.w3);
	w.Floats(m.b3);
}

inline void ReadMlpInto(ArtifactReader &r, MlpLearner &m) {
	m.hidden = r.I32();
	m.best_epoch = r.I32();
	m.w1 = r.Floats();
	m.b1 = r.Floats();
	m.w2 = r.Floats();
	m.b2 = r.Floats();
	m.w3 = r.Floats();
	m.b3 = r.Floats();
}

inline std::unique_ptr<Learner> ReadMlp(ArtifactReader &r) {
	std::unique_ptr<MlpLearner> m(new MlpLearner());
	ReadMlpInto(r, *m);
	return std::unique_ptr<Learner>(m.release());
}

inline void WriteGbt(ArtifactWriter &w, const GbtLearner &g) {
	w.F64(g.init);
	w.F64(g.at_least);
	w.U64(g.roots.size());
	for (const uint32_t root : g.roots) {
		w.U32(root);
	}
	w.U64(g.nodes.size());
	for (const auto &n : g.nodes) {
		w.I32(n.feat);
		w.F32(n.thr);
		w.I32(n.left);
		w.I32(n.right);
		w.F32(n.value);
	}
}

// `width` is the number of features the model reads: a split on a feature past
// it, or a child past the last node, would read outside a row or a tree.
inline void ReadGbtInto(ArtifactReader &r, GbtLearner &g, int width) {
	g.init = r.F64();
	g.at_least = r.F64();
	g.roots.resize(r.Count(4));
	for (auto &root : g.roots) {
		root = r.U32();
	}
	g.nodes.resize(r.Count(20));
	for (auto &n : g.nodes) {
		n.feat = r.I32();
		n.thr = r.F32();
		n.left = r.I32();
		n.right = r.I32();
		n.value = r.F32();
	}
	const int64_t nn = (int64_t)g.nodes.size();
	for (const uint32_t root : g.roots) {
		if ((int64_t)root >= nn) {
			throw std::runtime_error("pql: the stored model is truncated or corrupt");
		}
	}
	for (int64_t i = 0; i < nn; i++) {
		const auto &n = g.nodes[(size_t)i];
		// Children are always created after their parent, which is also what keeps
		// a walk down a tree from looping.
		if (n.feat >= 0 && (n.feat >= width || n.left <= i || n.right <= i || n.left >= nn || n.right >= nn)) {
			throw std::runtime_error("pql: the stored model is truncated or corrupt");
		}
	}
}

inline void WriteBlend(ArtifactWriter &w, const BlendLearner &b) {
	w.F64(b.w_trees);
	w.Bool(b.use_ladder);
	w.U64(b.mlp.nets.size());
	for (const auto &n : b.mlp.nets) {
		WriteMlp(w, n);
	}
	WriteGbt(w, b.gbt);
	w.Doubles(b.ladder.levels);
	w.U64(b.ladder.rungs.size());
	for (const auto &g : b.ladder.rungs) {
		WriteGbt(w, g);
	}
}

inline std::unique_ptr<Learner> ReadBlend(ArtifactReader &r, int width) {
	std::unique_ptr<BlendLearner> b(new BlendLearner());
	b->w_trees = r.F64();
	b->use_ladder = r.Bool();
	b->mlp.nets.resize(r.Count(0));
	for (auto &n : b->mlp.nets) {
		ReadMlpInto(r, n);
	}
	ReadGbtInto(r, b->gbt, width);
	b->ladder.levels = r.Doubles();
	b->ladder.rungs.resize(r.Count(0));
	for (auto &g : b->ladder.rungs) {
		ReadGbtInto(r, g, width);
	}
	if (b->use_ladder && b->ladder.levels.size() != b->ladder.rungs.size() + 1) {
		throw std::runtime_error("pql: the stored model is truncated or corrupt");
	}
	return std::unique_ptr<Learner>(b.release());
}

inline void WriteSage(ArtifactWriter &w, const SageLearner &s) {
	w.I32(s.layers);
	w.U64(s.spec.nodes.size());
	for (const auto &n : s.spec.nodes) {
		w.I32(n.table);
		w.Str(n.table_name);
		w.Strs(n.col_names);
		w.Ints(n.cols);
		w.Doubles(n.mu);
		w.Doubles(n.sd);
		w.U64(n.cats.size());
		for (const auto &c : n.cats) {
			WriteCat(w, c);
		}
		w.I32(n.dim);
	}
	w.U64(s.spec.edges.size());
	for (const auto &e : s.spec.edges) {
		w.I32(e.link);
		w.I32(e.src_node);
		w.I32(e.dst_node);
		w.Str(e.child_key);
	}
	w.I32(s.spec.entity_node);
	const SageParams &p = s.params;
	w.I32(p.channels);
	w.I32(p.self_dim);
	w.Ints(p.src_dim);
	w.Floats(p.w_self);
	w.U64(p.w_neigh.size());
	for (const auto &x : p.w_neigh) {
		w.Floats(x);
	}
	w.Floats(p.bias);
	w.Floats(p.w_out);
	w.F32(p.b_out);
	const SageChildParams &c = s.child;
	w.I32(c.channels);
	w.Ints(c.self_dim);
	w.U64(c.w_self.size());
	for (const auto &x : c.w_self) {
		w.Floats(x);
	}
	w.U64(c.bias.size());
	for (const auto &x : c.bias) {
		w.Floats(x);
	}
	w.U64(c.gc_link.size());
	for (const auto &x : c.gc_link) {
		w.Ints(x);
	}
	w.U64(c.gc_dim.size());
	for (const auto &x : c.gc_dim) {
		w.Ints(x);
	}
	w.U64(c.w_gc.size());
	for (const auto &per_edge : c.w_gc) {
		w.U64(per_edge.size());
		for (const auto &x : per_edge) {
			w.Floats(x);
		}
	}
}

inline std::unique_ptr<Learner> ReadSage(ArtifactReader &r) {
	std::unique_ptr<SageLearner> s(new SageLearner());
	s->layers = r.I32();
	s->spec.nodes.resize(r.Count(0));
	for (auto &n : s->spec.nodes) {
		n.table = r.I32();
		n.table_name = r.Str();
		n.col_names = r.Strs();
		n.cols = r.Ints();
		n.mu = r.Doubles();
		n.sd = r.Doubles();
		const size_t ncat = r.Count(0);
		for (size_t i = 0; i < ncat; i++) {
			n.cats.push_back(ReadCat(r));
		}
		n.dim = r.I32();
	}
	s->spec.edges.resize(r.Count(0));
	for (auto &e : s->spec.edges) {
		e.link = r.I32();
		e.src_node = r.I32();
		e.dst_node = r.I32();
		e.child_key = r.Str();
	}
	s->spec.entity_node = r.I32();
	SageParams &p = s->params;
	p.channels = r.I32();
	p.self_dim = r.I32();
	p.src_dim = r.Ints();
	p.w_self = r.Floats();
	p.w_neigh.resize(r.Count(0));
	for (auto &x : p.w_neigh) {
		x = r.Floats();
	}
	p.bias = r.Floats();
	p.w_out = r.Floats();
	p.b_out = r.F32();
	SageChildParams &c = s->child;
	c.channels = r.I32();
	c.self_dim = r.Ints();
	c.w_self.resize(r.Count(0));
	for (auto &x : c.w_self) {
		x = r.Floats();
	}
	c.bias.resize(r.Count(0));
	for (auto &x : c.bias) {
		x = r.Floats();
	}
	c.gc_link.resize(r.Count(0));
	for (auto &x : c.gc_link) {
		x = r.Ints();
	}
	c.gc_dim.resize(r.Count(0));
	for (auto &x : c.gc_dim) {
		x = r.Ints();
	}
	c.w_gc.resize(r.Count(0));
	for (auto &per_edge : c.w_gc) {
		per_edge.resize(r.Count(0));
		for (auto &x : per_edge) {
			x = r.Floats();
		}
	}
	return std::unique_ptr<Learner>(s.release());
}

} // namespace artifact

inline std::string SerializeModel(const Model &m) {
	ArtifactWriter w;
	w.bytes.append(kArtifactMagic, 4);
	w.U32(kArtifactFormat);
	w.Str(m.name);
	Statement stmt = m.spec_stmt;
	w.Str(stmt.ToString());
	const auto lits = artifact::StatementLiterals(stmt);
	w.U64(lits.size());
	for (const Literal *l : lits) {
		w.U8((uint8_t)l->kind);
		w.F64(l->number);
		w.Str(l->text);
	}
	w.U64(m.table_schemas.size());
	for (const auto &ts : m.table_schemas) {
		w.Str(ts.first);
		w.Str(ts.second);
	}
	artifact::WriteFeatures(w, m.features);
	w.Bool(m.target.classification);
	w.Bool(m.target.residual);
	w.Bool(m.target.nonnegative);
	w.Bool(m.target.log_target);
	w.F64(m.target.mean);
	w.F64(m.target.sd);
	const std::string arch = m.learner ? m.learner->Arch() : "";
	w.Str(arch);
	if (arch == "mlp") {
		artifact::WriteMlp(w, static_cast<const MlpLearner &>(*m.learner));
	} else if (arch == "sage") {
		artifact::WriteSage(w, static_cast<const SageLearner &>(*m.learner));
	} else if (arch == "gbt") {
		artifact::WriteGbt(w, static_cast<const GbtLearner &>(*m.learner));
	} else if (arch == "auto") {
		artifact::WriteBlend(w, static_cast<const BlendLearner &>(*m.learner));
	} else {
		throw std::runtime_error("pql: cannot store a model with learner '" + arch + "'");
	}
	return w.bytes;
}

inline uint32_t ArtifactFormat(const std::string &bytes) {
	if (bytes.size() < 8 || std::memcmp(bytes.data(), kArtifactMagic, 4) != 0) {
		throw std::runtime_error("pql: the stored model is not a PQL model artifact");
	}
	ArtifactReader r(bytes);
	for (int i = 0; i < 4; i++) {
		r.U8();
	}
	return r.U32();
}

inline Model DeserializeModel(const std::string &bytes) {
	const uint32_t format = ArtifactFormat(bytes);
	if (format != kArtifactFormat) {
		throw std::runtime_error("pql: the stored model uses artifact format " + std::to_string(format) +
		                         ", this build reads format " + std::to_string(kArtifactFormat) + "; retrain it");
	}
	ArtifactReader r(bytes);
	for (int i = 0; i < 8; i++) {
		r.U8();
	}
	Model m;
	m.name = r.Str();
	m.spec_stmt = Parse(r.Str());
	auto lits = artifact::StatementLiterals(m.spec_stmt);
	const size_t n = r.Count(0);
	if (n != lits.size()) {
		throw std::runtime_error("pql: the stored model's statement does not match its literals");
	}
	for (Literal *l : lits) {
		l->kind = (Literal::Kind)r.U8();
		l->number = r.F64();
		l->text = r.Str();
	}
	const size_t nts = r.Count(0);
	for (size_t i = 0; i < nts; i++) {
		std::string t = r.Str();
		std::string s = r.Str();
		m.table_schemas.emplace_back(std::move(t), std::move(s));
	}
	m.features = artifact::ReadFeatures(r);
	m.target.classification = r.Bool();
	m.target.residual = r.Bool();
	m.target.nonnegative = r.Bool();
	m.target.log_target = r.Bool();
	m.target.mean = r.F64();
	m.target.sd = r.F64();
	const std::string arch = r.Str();
	if (arch == "mlp") {
		m.learner = artifact::ReadMlp(r);
	} else if (arch == "sage") {
		m.learner = artifact::ReadSage(r);
	} else if (arch == "gbt") {
		std::unique_ptr<GbtLearner> g(new GbtLearner());
		artifact::ReadGbtInto(r, *g, m.features.width);
		m.learner = std::unique_ptr<Learner>(g.release());
	} else if (arch == "auto") {
		m.learner = artifact::ReadBlend(r, m.features.width);
	} else {
		throw std::runtime_error("pql: the stored model has an unknown learner '" + arch + "'");
	}
	if (!r.AtEnd()) {
		throw std::runtime_error("pql: the stored model has trailing bytes");
	}
	return m;
}

} // namespace pql
