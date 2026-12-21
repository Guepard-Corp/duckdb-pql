// gbt.hpp — Gradient-boosted trees on the dense feature vector (arch = 'gbt').
//
// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
//
// The features PQL builds are counts, recencies and means over windows: a table
// of unrelated columns on unrelated scales, many of them zero for most rows.
// That is the shape of data on which trees are hard to beat. A split asks one
// column one question and is indifferent to the column's scale, to a heavy tail
// and to a neighbour column that carries nothing; a dense layer mixes every
// column into every unit and has to learn to ignore the ones that do not help,
// out of however few rows there are.
//
// What is here: histogram trees grown leaf by leaf, each feature cut into at
// most 255 bins once, the sibling of a split obtained by subtraction rather than
// a second pass. A classifier descends the logistic loss. A regression descends
// the absolute error, since the reported metric is MAE: the trees are grown on
// the sign of the residual and each leaf is then set to the median residual of
// its rows, which is the value that minimises absolute error there. The number
// of trees is chosen by the validation fold, as an epoch is for the network.
#pragma once

#include "pql/learner.hpp"

#include <atomic>
#include <thread>

namespace pql {

struct GbtLearner : Learner {
	struct Node {
		int32_t feat = -1; // -1 marks a leaf
		float thr = 0;     // a row goes left when x[feat] <= thr
		int32_t left = -1, right = -1;
		float value = 0;
	};
	std::vector<Node> nodes;
	std::vector<uint32_t> roots;
	double init = 0;
	bool exact_trees = false; // grow TREES trees, no fewer: the count was chosen already
	// Set by MedianLadder: fit "is the outcome at least this much?" in place of the
	// target itself. A classifier whatever the target is, kept at the tree count
	// with the lowest validation log loss, because its probability is compared
	// with one half and has to mean what it says.
	double at_least = std::numeric_limits<double>::quiet_NaN();

	double Prob(const float *x) const {
		return 1.0 / (1.0 + std::exp(-Raw(x)));
	}

	const char *Arch() const override {
		return "gbt";
	}
	bool Explainable() const override {
		return true;
	}
	size_t ParamBytes() const override {
		return nodes.size() * sizeof(Node) + roots.size() * sizeof(uint32_t);
	}
	void EntityInputs(const FeatureSpec &features, std::vector<std::string> &numeric,
	                  const std::vector<FeatureSpec::CatCol> *&cats) const override {
		for (const auto &sc : features.self_cols) {
			numeric.push_back(sc.name);
		}
		cats = &features.cat_cols;
	}

	double TreeValue(uint32_t root, const float *x) const {
		const Node *nd = &nodes[root];
		while (nd->feat >= 0) {
			nd = &nodes[(size_t)(x[nd->feat] <= nd->thr ? nd->left : nd->right)];
		}
		return nd->value;
	}
	double Raw(const float *x) const {
		double s = init;
		for (const uint32_t r : roots) {
			s += TreeValue(r, x);
		}
		return s;
	}
	void Score(const ScoreContext &ctx, const std::vector<size_t> &rows, std::vector<double> &out) const override {
		out.assign(rows.size(), 0.0);
		for (size_t i = 0; i < rows.size(); i++) {
			if (ctx.cancelled && (i & 4095) == 0) {
				ctx.cancelled();
			}
			out[i] = ctx.target.Decode(Raw(ctx.ds.Row(rows[i])), ctx.ds.examples[rows[i]].base);
		}
	}

	struct HistBin {
		double g = 0, h = 0;
		uint32_t c = 0;
	};
	struct Leaf {
		uint32_t begin = 0, count = 0;
		double G = 0, H = 0;
		int32_t node = -1;
		std::vector<HistBin> hist;
		// The best split found for this leaf.
		double gain = 0;
		int32_t feat = -1, bin = -1;
	};

	void Refit(const FitContext &all, TrainReport &rep) override {
		if (roots.empty()) {
			return;
		}
		// More rows carry more trees: the count validation chose, scaled by how
		// much the training fold grew.
		const double grew = rep.n_train > 0 ? double(all.train.size()) / double(rep.n_train) : 1.0;
		Statement st = all.stmt;
		SetOption(st, "TREES", std::ceil(double(roots.size()) * std::max(1.0, grew)));
		TrainReport second = rep;
		exact_trees = true;
		Fit(WithStatement(all, st), second);
		exact_trees = false;
		AdoptTest(second, rep);
	}

	void Fit(const FitContext &ctx, TrainReport &rep) override {
		const Dataset &ds = ctx.ds;
		const Statement &stmt = ctx.stmt;
		const Target &t = ctx.target;
		const bool rung = !std::isnan(at_least);
		const bool binary = t.classification || rung;
		const std::vector<size_t> &tr = ctx.train, &va = ctx.val, &te = ctx.test;
		const int width = ctx.features.width;
		const size_t n = tr.size();
		rep.width = width;
		nodes.clear();
		roots.clear();
		init = 0;

		const int max_trees = (int)stmt.options.Num("TREES", 2000);
		const int max_leaves = (int)stmt.options.Num("LEAVES", 31);
		const double lr = stmt.options.Has("LR") ? stmt.options.Num("LR", 0.05) : 0.05;
		const double lambda = stmt.options.Has("L2") ? stmt.options.Num("L2", 1.0) : 1.0;
		const uint32_t min_leaf = 20;
		const double feature_fraction = 0.8, bag_fraction = 0.8;
		const int patience = 100;
		// Without a validation fold nothing says when to stop, so stop early.
		const int blind_trees = exact_trees ? max_trees : std::min(max_trees, 200);

		// ---- labels, and the constant the first tree corrects
		std::vector<double> y(n);
		for (size_t i = 0; i < n; i++) {
			const double l = ds.examples[tr[i]].label;
			if (rung) {
				y[i] =
				    t.Truth(ds.examples[tr[i]]) >= at_least ? 1.0 : 0.0; // one rung of a ladder: "at least this many?"
			} else {
				y[i] = binary ? (l > 0.5 ? 1.0 : 0.0) : t.Encode(l);
			}
		}
		if (n > 0) {
			if (binary) {
				double p = 0;
				for (const double v : y) {
					p += v;
				}
				p = std::min(1.0 - 1e-6, std::max(1e-6, p / double(n)));
				init = std::log(p / (1.0 - p));
			} else {
				std::vector<double> s = y;
				std::nth_element(s.begin(), s.begin() + (ptrdiff_t)(n / 2), s.end());
				init = s[n / 2];
			}
		}

		// ---- bins: each feature cut once, at quantiles of the training fold
		const int kMaxBins = 255;
		std::vector<std::vector<float>> upper((size_t)width); // bin b holds x <= upper[b]; the last bin the rest
		std::vector<uint32_t> off((size_t)width + 1, 0);
		std::vector<uint8_t> bins((size_t)width * n);
		{
			const size_t sample = std::min<size_t>(n, 200000);
			std::vector<float> v(sample);
			for (int f = 0; f < width; f++) {
				for (size_t i = 0; i < sample; i++) {
					const float x = ds.Row(tr[sample == n ? i : (i * n) / sample])[f];
					v[i] = std::isnan(x) ? std::numeric_limits<float>::infinity() : x;
				}
				std::sort(v.begin(), v.end());
				std::vector<float> &up = upper[(size_t)f];
				// A cut after position p falls midway between v[p] and the next larger value.
				auto cut_after = [&](size_t p) {
					const auto nxt = std::upper_bound(v.begin() + (ptrdiff_t)p, v.end(), v[p]);
					if (nxt == v.end()) {
						return;
					}
					const float mid = std::isfinite(*nxt) ? v[p] + (*nxt - v[p]) * 0.5f : v[p];
					const float c = (mid >= v[p] && mid < *nxt) ? mid : v[p];
					if (up.empty() || c > up.back()) {
						up.push_back(c);
					}
				};
				size_t ndist = 0;
				for (size_t i = 0; i < sample; i++) {
					ndist += (i == 0 || v[i] != v[i - 1]) ? 1 : 0;
					if (ndist > (size_t)kMaxBins) {
						break;
					}
				}
				if (ndist <= (size_t)kMaxBins) {
					for (size_t i = 0; i + 1 < sample; i++) {
						if (v[i] != v[i + 1]) {
							cut_after(i);
						}
					}
				} else {
					for (int k = 1; k < kMaxBins; k++) {
						cut_after(((size_t)k * sample) / (size_t)kMaxBins);
					}
				}
				off[(size_t)f + 1] = off[(size_t)f] + (uint32_t)up.size() + 1;
				uint8_t *col = &bins[(size_t)f * n];
				for (size_t i = 0; i < n; i++) {
					float x = ds.Row(tr[i])[f];
					if (std::isnan(x)) {
						x = std::numeric_limits<float>::infinity();
					}
					col[i] = (uint8_t)(std::lower_bound(up.begin(), up.end(), x) - up.begin());
				}
			}
		}
		const size_t total_bins = off[(size_t)width];

		// ---- state
		std::vector<double> F(n, init), g(n), h(n);
		std::vector<double> Fv(va.size(), init), scores;
		std::vector<uint32_t> idx(n), scratch_idx(n);
		std::vector<int> used; // the features this tree may split on
		std::vector<Leaf> leaves((size_t)max_leaves);
		std::vector<std::vector<HistBin>> pool;
		std::vector<double> med;

		uint64_t rng = (ctx.seed * 0x9E3779B97F4A7C15ULL) | 1ULL;
		auto rnd = [&]() {
			rng ^= rng << 13;
			rng ^= rng >> 7;
			rng ^= rng << 17;
			return double(rng >> 11) / double(1ULL << 53);
		};
		const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));

		auto build_hist = [&](Leaf &lf) {
			if (lf.hist.size() != total_bins) {
				lf.hist.assign(total_bins, HistBin());
			} else {
				std::fill(lf.hist.begin(), lf.hist.end(), HistBin());
			}
			const uint32_t *rows = &idx[lf.begin];
			const uint32_t cnt = lf.count;
			// Features are handed out one at a time, so a slow core takes fewer of
			// them rather than holding everyone up at the end.
			std::atomic<size_t> next {0};
			auto work = [&]() {
				for (size_t u = next.fetch_add(1); u < used.size(); u = next.fetch_add(1)) {
					const int f = used[u];
					const uint8_t *col = &bins[(size_t)f * n];
					HistBin *hb = &lf.hist[off[(size_t)f]];
					for (uint32_t i = 0; i < cnt; i++) {
						const uint32_t r = rows[i];
						HistBin &x = hb[col[r]];
						x.g += g[r];
						x.h += h[r];
						x.c++;
					}
				}
			};
			const size_t cost = (size_t)cnt * used.size();
			if (hw > 1 && cost >= (size_t)2000000 && used.size() >= hw) {
				std::vector<std::thread> th;
				for (unsigned k = 1; k < hw; k++) {
					th.emplace_back(work);
				}
				work();
				for (auto &x : th) {
					x.join();
				}
			} else {
				work();
			}
		};
		auto score_of = [&](double G, double H) {
			return G * G / (H + lambda);
		};
		auto find_best = [&](Leaf &lf) {
			lf.gain = 0;
			lf.feat = -1;
			lf.bin = -1;
			if (lf.count < 2 * min_leaf) {
				return;
			}
			const double parent = score_of(lf.G, lf.H);
			for (const int f : used) {
				const uint32_t nb = off[(size_t)f + 1] - off[(size_t)f];
				if (nb < 2) {
					continue;
				}
				const HistBin *hb = &lf.hist[off[(size_t)f]];
				double GL = 0, HL = 0;
				uint32_t CL = 0;
				for (uint32_t b = 0; b + 1 < nb; b++) {
					GL += hb[b].g;
					HL += hb[b].h;
					CL += hb[b].c;
					if (CL < min_leaf) {
						continue;
					}
					if (lf.count - CL < min_leaf) {
						break;
					}
					const double HR = lf.H - HL;
					if (HL < 1e-3 || HR < 1e-3) {
						continue;
					}
					const double gain = score_of(GL, HL) + score_of(lf.G - GL, HR) - parent;
					if (gain > lf.gain + 1e-12) {
						lf.gain = gain;
						lf.feat = f;
						lf.bin = (int32_t)b;
					}
				}
			}
		};

		double best_m = -std::numeric_limits<double>::infinity();
		size_t best_trees = 0, best_nodes = 0;
		bool have_val = false;
		const int eval_every = binary ? (int)std::max<size_t>(1, va.size() / 20000) : 1;
		int built = 0;

		for (int it = 0; it < max_trees && n > 0; it++) {
			if (ctx.cancelled) {
				ctx.cancelled();
			}
			// gradients of the loss at the current scores
			for (size_t i = 0; i < n; i++) {
				if (binary) {
					const double p = 1.0 / (1.0 + std::exp(-F[i]));
					g[i] = p - y[i];
					h[i] = std::max(p * (1.0 - p), 1e-16);
				} else {
					const double d = F[i] - y[i];
					g[i] = d > 0 ? 1.0 : (d < 0 ? -1.0 : 0.0);
					h[i] = 1.0;
				}
			}
			// this tree's rows and columns
			uint32_t m = 0;
			for (size_t i = 0; i < n; i++) {
				if (rnd() < bag_fraction) {
					idx[m++] = (uint32_t)i;
				}
			}
			if (m < 2 * min_leaf) {
				m = (uint32_t)n;
				for (size_t i = 0; i < n; i++) {
					idx[i] = (uint32_t)i;
				}
			}
			used.clear();
			for (int f = 0; f < width; f++) {
				if (off[(size_t)f + 1] - off[(size_t)f] >= 2 && rnd() < feature_fraction) {
					used.push_back(f);
				}
			}
			if (used.empty()) {
				for (int f = 0; f < width; f++) {
					if (off[(size_t)f + 1] - off[(size_t)f] >= 2) {
						used.push_back(f);
					}
				}
			}

			const uint32_t root = (uint32_t)nodes.size();
			nodes.emplace_back();
			size_t n_leaves = 1;
			{
				Leaf &lf = leaves[0];
				lf.begin = 0;
				lf.count = m;
				lf.node = (int32_t)root;
				lf.G = lf.H = 0;
				for (uint32_t i = 0; i < m; i++) {
					lf.G += g[idx[i]];
					lf.H += h[idx[i]];
				}
				build_hist(lf);
				find_best(lf);
			}
			while (n_leaves < (size_t)max_leaves) {
				size_t pick = n_leaves;
				double best_gain = 1e-9;
				for (size_t l = 0; l < n_leaves; l++) {
					if (leaves[l].feat >= 0 && leaves[l].gain > best_gain) {
						best_gain = leaves[l].gain;
						pick = l;
					}
				}
				if (pick == n_leaves) {
					break;
				}
				Leaf &par = leaves[pick];
				Leaf &other = leaves[n_leaves];
				const int f = par.feat;
				const uint8_t cut = (uint8_t)par.bin;
				const uint8_t *col = &bins[(size_t)f * n];
				// stable partition of the leaf's rows: left first
				uint32_t nl = 0, nr = 0;
				double GL = 0, HL = 0;
				for (uint32_t i = 0; i < par.count; i++) {
					const uint32_t r = idx[par.begin + i];
					if (col[r] <= cut) {
						idx[par.begin + nl++] = r;
						GL += g[r];
						HL += h[r];
					} else {
						scratch_idx[nr++] = r;
					}
				}
				std::copy(scratch_idx.begin(), scratch_idx.begin() + nr, idx.begin() + par.begin + nl);

				const int32_t ln = (int32_t)nodes.size();
				nodes.emplace_back();
				nodes.emplace_back();
				Node &pn = nodes[(size_t)par.node];
				pn.feat = f;
				pn.thr = upper[(size_t)f][cut];
				pn.left = ln;
				pn.right = ln + 1;

				// `par` becomes the larger child and keeps the histogram, less the
				// smaller child's, which is the only one counted from rows.
				const bool left_small = nl <= nr;
				const uint32_t pbegin = par.begin;
				const double PG = par.G, PH = par.H;
				other.hist.swap(par.hist); // other holds the parent's histogram for now
				Leaf &small = par, &large = other;
				small.begin = left_small ? pbegin : pbegin + nl;
				small.count = left_small ? nl : nr;
				small.G = left_small ? GL : PG - GL;
				small.H = left_small ? HL : PH - HL;
				small.node = left_small ? ln : ln + 1;
				large.begin = left_small ? pbegin + nl : pbegin;
				large.count = left_small ? nr : nl;
				large.G = PG - small.G;
				large.H = PH - small.H;
				large.node = left_small ? ln + 1 : ln;
				build_hist(small);
				for (const int uf : used) {
					const uint32_t a = off[(size_t)uf], b = off[(size_t)uf + 1];
					for (uint32_t k = a; k < b; k++) {
						large.hist[k].g -= small.hist[k].g;
						large.hist[k].h -= small.hist[k].h;
						large.hist[k].c -= small.hist[k].c;
					}
				}
				find_best(small);
				find_best(large);
				n_leaves++;
			}
			// leaf values
			for (size_t l = 0; l < n_leaves; l++) {
				const Leaf &lf = leaves[l];
				double v;
				if (binary) {
					v = -lf.G / (lf.H + lambda);
				} else {
					med.resize(lf.count);
					for (uint32_t i = 0; i < lf.count; i++) {
						const uint32_t r = idx[lf.begin + i];
						med[i] = y[r] - F[r];
					}
					if (med.empty()) {
						v = 0;
					} else {
						std::nth_element(med.begin(), med.begin() + (ptrdiff_t)(med.size() / 2), med.end());
						v = med[med.size() / 2];
					}
				}
				nodes[(size_t)lf.node].value = (float)(v * lr);
			}
			roots.push_back(root);
			built++;
			for (size_t i = 0; i < n; i++) {
				F[i] += TreeValue(root, ds.Row(tr[i]));
			}
			if (va.empty()) {
				if (built >= blind_trees) {
					break;
				}
				continue;
			}
			for (size_t j = 0; j < va.size(); j++) {
				Fv[j] += TreeValue(root, ds.Row(va[j]));
			}
			if (built % eval_every != 0 && it + 1 < max_trees) {
				continue;
			}
			double metric;
			if (rung) {
				double ll = 0;
				for (size_t j = 0; j < va.size(); j++) {
					const double p = std::min(1.0 - 1e-12, std::max(1e-12, 1.0 / (1.0 + std::exp(-Fv[j]))));
					ll += t.Truth(ds.examples[va[j]]) >= at_least ? std::log(p) : std::log(1.0 - p);
				}
				metric = ll / double(va.size());
			} else {
				scores.resize(va.size());
				for (size_t j = 0; j < va.size(); j++) {
					scores[j] = t.Decode(Fv[j], ds.examples[va[j]].base);
				}
				metric = FoldMetric(ds, va, scores, t);
			}
			if (!std::isnan(metric) && metric > best_m) {
				best_m = metric;
				best_trees = roots.size();
				best_nodes = nodes.size();
				have_val = true;
			}
			if (have_val ? (int)(roots.size() - best_trees) >= patience : built >= blind_trees) {
				break;
			}
		}
		if (have_val) {
			roots.resize(best_trees);
			nodes.resize(best_nodes);
			rep.val_metric = binary ? best_m : -best_m;
		}
		nodes.shrink_to_fit();
		rep.epochs_run = (int)roots.size();
		if (!te.empty() && !rung) {
			scores.assign(te.size(), 0.0);
			for (size_t j = 0; j < te.size(); j++) {
				scores[j] = t.Decode(Raw(ds.Row(te[j])), ds.examples[te[j]].base);
			}
			ReportTest(ds, te, scores, t, rep);
		}
	}
};

// The median of a count, asked for as a ladder of yes/no questions (LADDER = 1).
//
// MAE is minimised by the median, and the trees find it by descending the
// absolute error: every row pulls with the same force, up or down. When most
// outcomes are one value (nobody attended anything this week) that is a weak
// signal to split on, and a leaf's answer is the median of a handful of
// residuals. "Is it at least 1?", "at least 2?" are ordinary classifications
// with a smooth loss, and the median is exactly the number of rungs whose answer
// is more likely yes than no.
//
// It applies when the training labels take a few distinct values (up to 16):
// one rung per value above the lowest, and the answer is the highest value still
// more likely reached than not. Validation decides whether that answer replaces
// the other learners'. A single rung for a label with many values, most of them
// zero ("anything at all?", the others' answer above it) was tried and dropped:
// it helped one task by 1% and cost another 7% on test after winning validation.
struct MedianLadder {
	std::vector<double> levels; // levels[0] is the lowest value; rung k asks for levels[k + 1]
	std::vector<GbtLearner> rungs;

	size_t ParamBytes() const {
		size_t b = 0;
		for (const auto &r : rungs) {
			b += r.ParamBytes();
		}
		return b;
	}
	// Whether the training labels have that shape, and the rungs if so.
	bool Plan(const FitContext &ctx) {
		levels.clear();
		rungs.clear();
		if (ctx.target.classification || ctx.train.size() < 200) {
			return false;
		}
		std::vector<double> v;
		v.reserve(ctx.train.size());
		for (const size_t i : ctx.train) {
			v.push_back(ctx.target.Truth(ctx.ds.examples[i]));
		}
		std::sort(v.begin(), v.end());
		std::vector<std::pair<double, size_t>> distinct; // value, rows at or above it
		for (size_t i = 0; i < v.size(); i++) {
			if (i == 0 || v[i] != v[i - 1]) {
				distinct.emplace_back(v[i], v.size() - i);
			}
		}
		if (distinct.size() < 2 || distinct.size() > 16) {
			return false;
		}
		const size_t min_side = 30;
		levels.push_back(distinct[0].first);
		for (size_t k = 1; k < distinct.size() && distinct[k].second >= min_side; k++) {
			levels.push_back(distinct[k].first);
		}
		if (levels.size() < 2) {
			levels.clear();
			return false;
		}
		rungs.assign(levels.size() - 1, GbtLearner());
		for (size_t k = 0; k < rungs.size(); k++) {
			rungs[k].at_least = levels[k + 1];
		}
		return true;
	}
	void Fit(const FitContext &ctx) {
		for (auto &r : rungs) {
			TrainReport scratch;
			r.Fit(ctx, scratch);
		}
	}
	void Refit(const FitContext &all, const TrainReport &rep) {
		for (auto &r : rungs) {
			TrainReport scratch = rep;
			r.Refit(all, scratch);
		}
	}
	void Score(const ScoreContext &ctx, const std::vector<size_t> &rows, std::vector<double> &out) const {
		out.resize(rows.size());
		for (size_t i = 0; i < rows.size(); i++) {
			const float *x = ctx.ds.Row(rows[i]);
			size_t k = 0;
			while (k < rungs.size() && rungs[k].Prob(x) > 0.5) {
				k++;
			}
			out[i] = levels[k];
		}
	}
};

} // namespace pql
