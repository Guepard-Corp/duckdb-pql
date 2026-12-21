// blend.hpp — Both learners, weighed against each other (arch = 'auto').
//
// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
//
// The network and the trees fail differently. Trees take a table of unrelated
// columns as it comes and are hard to beat on skewed regression targets; the
// network is smoother, and on small data or where the signal is spread thinly
// over many weak columns it ranks better. Which one a task wants is not
// something to guess, and it does not have to be: the validation fold that
// already picks an epoch and a tree count can pick the mixture too.
//
// So this fits both and scores the validation fold with five mixtures of their
// answers, from all network to all trees. The best one is the model. When one
// learner is simply better, the mixture is that learner and nothing is lost but
// the time it took to fit the other.
#pragma once

#include "pql/gbt.hpp"
#include "pql/mlp.hpp"

namespace pql {

// Several networks, differing only in their seed, answering together (ENSEMBLE).
// A small network's answer depends a good deal on where its weights started and
// the order its batches came in; the average of a few depends on neither much,
// and costs a few more of the cheapest fit there is. The trees are left single:
// they are the expensive half, and bagging rows and columns per tree already
// averages inside one model.
struct MlpBag {
	std::vector<MlpLearner> nets;

	size_t ParamBytes() const {
		size_t b = 0;
		for (const auto &n : nets) {
			b += n.ParamBytes();
		}
		return b;
	}
	void EntityInputs(const FeatureSpec &features, std::vector<std::string> &numeric,
	                  const std::vector<FeatureSpec::CatCol> *&cats) const {
		MlpLearner().EntityInputs(features, numeric, cats);
	}
	static FitContext Seeded(const FitContext &c, size_t i) {
		// The same fit in every respect but the seed.
		FitContext seeded = c;
		seeded.seed = c.seed + 7919ULL * (uint64_t)i;
		return seeded;
	}
	void Fit(const FitContext &ctx, TrainReport &rep) {
		const size_t k = (size_t)std::max(1.0, ctx.stmt.options.Num("ENSEMBLE", 1));
		nets.assign(k, MlpLearner());
		for (size_t i = 0; i < k; i++) {
			TrainReport r = rep;
			nets[i].Fit(Seeded(ctx, i), r);
			if (i == 0) {
				rep = r;
			}
		}
	}
	void Refit(const FitContext &all, TrainReport &rep) {
		for (size_t i = 0; i < nets.size(); i++) {
			TrainReport r = rep;
			nets[i].Refit(Seeded(all, i), r);
		}
	}
	void Score(const ScoreContext &ctx, const std::vector<size_t> &rows, std::vector<double> &out) const {
		out.assign(rows.size(), 0.0);
		std::vector<double> one;
		for (const auto &n : nets) {
			n.Score(ctx, rows, one);
			for (size_t i = 0; i < out.size(); i++) {
				out[i] += one[i] / double(nets.size());
			}
		}
	}
};

struct BlendLearner : Learner {
	MlpBag mlp;
	GbtLearner gbt;
	double w_trees = 0.5; // the share of the trees' answer in the mixture
	MedianLadder ladder;  // LADDER = 1, and only when validation preferred it
	bool use_ladder = false;

	const char *Arch() const override {
		return "auto";
	}
	bool Explainable() const override {
		return true;
	}
	size_t ParamBytes() const override {
		return mlp.ParamBytes() + gbt.ParamBytes() + (use_ladder ? ladder.ParamBytes() : 0);
	}
	void EntityInputs(const FeatureSpec &features, std::vector<std::string> &numeric,
	                  const std::vector<FeatureSpec::CatCol> *&cats) const override {
		mlp.EntityInputs(features, numeric, cats);
	}
	void Score(const ScoreContext &ctx, const std::vector<size_t> &rows, std::vector<double> &out) const override {
		if (use_ladder) {
			ladder.Score(ctx, rows, out);
			return;
		}
		Mixture(ctx, rows, out);
	}
	void Mixture(const ScoreContext &ctx, const std::vector<size_t> &rows, std::vector<double> &out) const {
		if (w_trees <= 0.0) {
			mlp.Score(ctx, rows, out);
			return;
		}
		if (w_trees >= 1.0) {
			gbt.Score(ctx, rows, out);
			return;
		}
		std::vector<double> a;
		mlp.Score(ctx, rows, a);
		gbt.Score(ctx, rows, out);
		for (size_t i = 0; i < out.size(); i++) {
			out[i] = (1.0 - w_trees) * a[i] + w_trees * out[i];
		}
	}

	void Refit(const FitContext &all, TrainReport &rep) override {
		TrainReport rm = rep, rt = rep;
		if (!use_ladder && w_trees < 1.0) {
			mlp.Refit(all, rm);
		}
		if (!use_ladder && w_trees > 0.0) {
			gbt.Refit(all, rt);
		}
		if (use_ladder) {
			ladder.Refit(all, rep);
		}
		if (!all.test.empty()) {
			const std::string name = "auto";
			const ScoreContext sctx {all.db, all.entity, all.features, all.ds, all.target, name, all.cancelled};
			std::vector<double> scores;
			Score(sctx, all.test, scores);
			ReportTest(all.ds, all.test, scores, all.target, rep);
		}
	}

	void Fit(const FitContext &ctx, TrainReport &rep) override {
		TrainReport rm = rep, rt = rep;
		mlp.Fit(ctx, rm);
		gbt.Fit(ctx, rt);
		rep.width = rm.width;
		rep.epochs_run = rm.epochs_run;
		const std::string name = "auto";
		const ScoreContext sctx {ctx.db, ctx.entity, ctx.features, ctx.ds, ctx.target, name, ctx.cancelled};
		w_trees = 0.5;
		if (!ctx.val.empty()) {
			std::vector<double> a, b, mix;
			mlp.Score(sctx, ctx.val, a);
			gbt.Score(sctx, ctx.val, b);
			mix.resize(a.size());
			double best = -std::numeric_limits<double>::infinity();
			bool any = false;
			for (int step = 0; step <= 4; step++) {
				const double w = 0.25 * step;
				for (size_t i = 0; i < a.size(); i++) {
					mix[i] = (1.0 - w) * a[i] + w * b[i];
				}
				const double m = FoldMetric(ctx.ds, ctx.val, mix, ctx.target);
				if (!std::isnan(m) && m > best) {
					best = m;
					w_trees = w;
					any = true;
				}
			}
			use_ladder = false;
			if (ctx.stmt.options.Num("LADDER", 0) > 0 && ladder.Plan(ctx)) {
				ladder.Fit(ctx);
				std::vector<double> stepped;
				ladder.Score(sctx, ctx.val, stepped);
				const double m = FoldMetric(ctx.ds, ctx.val, stepped, ctx.target);
				if (!std::isnan(m) && m > best) {
					best = m;
					use_ladder = true;
					any = true;
				} else {
					ladder = MedianLadder();
				}
			}
			if (any) {
				rep.val_metric = ctx.target.classification ? best : -best;
			}
		}
		if (!ctx.test.empty()) {
			std::vector<double> scores;
			Score(sctx, ctx.test, scores);
			ReportTest(ctx.ds, ctx.test, scores, ctx.target, rep);
		}
	}
};

} // namespace pql
