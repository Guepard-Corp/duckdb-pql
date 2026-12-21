// sample.hpp — SAMPLE: a matching drawn by a Gibbs sampler.
//
// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
//
// OPTIMIZE scores each row by itself. Some problems are not like that: whether a
// pair belongs in the answer depends on which other pairs are in it. Three
// pieces of a torn page meet at a corner only if all three joins are made, and
// no single join says so. SAMPLE is for those.
//
// The model, in four parts:
//
//   candidates   one row per pair of things that might belong together, with a
//                weight: the log of how plausible that pair is by itself.
//   matching     a thing is in at most one chosen pair, on either side.
//   groups       sets of pairs that mean something together (TOGETHER). When
//                every pair of a group is chosen its score is added: positive
//                for pairs that confirm each other, negative for pairs that
//                cannot both hold.
//   points       places where pairs meet (APART). Two chosen pairs at one point
//                that no group joins get the point's score. This is the rule
//                "what meets here must belong together", said once per point;
//                listing every two pairs it rules out as a group would grow
//                with the square of the pairs at a point.
//
// The objective of a world (a set of chosen pairs) is the sum of all three: the
// weights of its pairs, the scores of its complete groups, and the scores of its
// points, once for every two unjoined pairs that meet there.
//
// The sampler keeps one world and redraws it one thing at a time: take a thing,
// weigh every pair it could be in, and "no pair", given all the other pairs as
// they stand, and draw one (DrawPair). A second move completes a whole group at
// once (DrawGroup), because a group that only pays when complete is otherwise
// reached by luck. One pass over every thing is a sweep. The temperature falls
// from sweep to sweep so the world settles on a plausible one; several chains
// start from nothing, each with its own random stream, and the best world is
// kept. It is a sampler: the world it returns is good, not proven best.
//
// Every move is tried and taken back before one is drawn, so the change in the
// objective is computed by the same code that makes the move (Add, Remove,
// Undo) and the two cannot drift apart.
//
// Nothing here knows what the things are. All evidence arrives as weights and
// scores, computed once and stored in tables, so drawing is lookups only.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pql {

// A candidate: two things that might belong together.
struct SamplePair {
	int32_t a = 0, b = 0; // the two things, as dense ids
	double weight = 0;
};

// TOGETHER: pairs that score as a set, once all of them are chosen.
struct SampleGroup {
	std::vector<int32_t> pairs; // indices into the candidate pairs
	double score = 0;
};

// APART: a place where pairs meet, and what two unrelated ones there cost.
struct SamplePoint {
	std::vector<int32_t> pairs; // the candidate pairs that touch this point
	double score = 0;           // added for every two chosen pairs here that share no group
};

struct SampleOptions {
	int chains = 8;
	int sweeps = 100;
	uint64_t seed = 1;    // the same seed draws the same world, on any number of threads
	double t_start = 2.0; // temperature of the first sweep
	double t_end = 0.05;  // and of the last
	bool trace = false;   // keep every move each chain makes
};

// One change a chain made to its world, for a trace.
struct SampleMove {
	int32_t pair;
	bool added; // chosen, or let go
	int32_t sweep;
	double objective; // after the draw this move was part of
};

struct SampleResult {
	std::vector<int32_t> chosen;   // indices of the chosen pairs, ascending
	double objective = 0;          // weights of the chosen pairs, scores of the complete groups, scores at the points
	int64_t draws = 0;             // over every chain
	std::vector<SampleMove> moves; // of the winning chain, when a trace was asked for
};

class MatchSampler {
public:
	// `things` is how many things there are; pairs name them 0 .. things - 1.
	// Groups and points hold indices into `pairs`.
	MatchSampler(int32_t things, const std::vector<SamplePair> &pairs, const std::vector<SampleGroup> &groups,
	             const std::vector<SamplePoint> &points = {})
	    : n_(things), pairs_(pairs) {
		of_thing_.resize((size_t)n_);
		for (size_t r = 0; r < pairs_.size(); r++) {
			const SamplePair &p = pairs_[r];
			if (p.a < 0 || p.b < 0 || p.a >= n_ || p.b >= n_ || p.a == p.b) {
				throw std::invalid_argument("SAMPLE: a candidate pair must join two different things");
			}
			of_thing_[(size_t)p.a].push_back((int32_t)r);
			of_thing_[(size_t)p.b].push_back((int32_t)r);
		}
		of_pair_.resize(pairs_.size());
		for (const SampleGroup &g : groups) {
			// A group whose own pairs share a thing can never be complete: drop it.
			bool possible = !g.pairs.empty();
			for (size_t i = 0; i < g.pairs.size() && possible; i++) {
				for (size_t j = i + 1; j < g.pairs.size() && possible; j++) {
					const SamplePair &p = pairs_[(size_t)g.pairs[i]], &q = pairs_[(size_t)g.pairs[j]];
					possible = g.pairs[i] != g.pairs[j] && p.a != q.a && p.a != q.b && p.b != q.a && p.b != q.b;
				}
			}
			if (!possible) {
				continue;
			}
			const int32_t id = (int32_t)size_.size();
			size_.push_back((int32_t)g.pairs.size());
			score_.push_back(g.score);
			first_.push_back((int32_t)members_.size());
			for (int32_t r : g.pairs) {
				members_.push_back(r);
				of_pair_[(size_t)r].push_back(id);
			}
		}
		first_.push_back((int32_t)members_.size());

		// Which pairs a group joins, so that two pairs meeting at a point can be
		// told apart from two that belong together there.
		joined_.resize(pairs_.size());
		for (size_t g = 0; g < size_.size(); g++) {
			for (int32_t i = first_[g]; i < first_[g + 1]; i++) {
				for (int32_t j = first_[g]; j < first_[g + 1]; j++) {
					if (i != j) {
						joined_[(size_t)members_[(size_t)i]].push_back(members_[(size_t)j]);
					}
				}
			}
		}
		for (auto &j : joined_) {
			std::sort(j.begin(), j.end());
			j.erase(std::unique(j.begin(), j.end()), j.end());
		}
		points_of_.resize(pairs_.size());
		for (const SamplePoint &p : points) {
			const int32_t id = (int32_t)point_score_.size();
			point_score_.push_back(p.score);
			for (int32_t r : p.pairs) {
				auto &mine = points_of_[(size_t)r];
				if (std::find(mine.begin(), mine.end(), id) == mine.end()) {
					mine.push_back(id);
				}
			}
		}
	}

	// Chains do not talk to each other, so they run side by side, each on its
	// own copy of the world. The answer does not depend on how many threads
	// there are: the best chain wins, and of equal chains the earliest.
	SampleResult Run(const SampleOptions &opt, const std::function<void()> &check_cancelled = nullptr) {
		const int chains = std::max(1, opt.chains);
		const int workers = std::max(1, std::min(chains, (int)std::thread::hardware_concurrency()));
		std::vector<SampleResult> found((size_t)chains);
		std::atomic<int> next(0);
		std::atomic<bool> stop(false);
		auto work = [&](MatchSampler &world) {
			for (int c = next.fetch_add(1); c < chains && !stop.load(); c = next.fetch_add(1)) {
				found[(size_t)c] = world.RunChain(opt, c, stop);
			}
		};
		if (workers == 1) {
			for (int c = 0; c < chains; c++) {
				if (check_cancelled) {
					check_cancelled();
				}
				found[(size_t)c] = RunChain(opt, c, stop);
			}
		} else {
			std::vector<MatchSampler> worlds((size_t)workers, *this);
			std::vector<std::thread> threads;
			std::atomic<int> running(workers);
			for (int w = 0; w < workers; w++) {
				threads.emplace_back([&, w] {
					work(worlds[(size_t)w]);
					running.fetch_sub(1);
				});
			}
			// Only this thread may ask whether the query was cancelled.
			try {
				while (running.load() > 0) {
					std::this_thread::sleep_for(std::chrono::milliseconds(5));
					if (check_cancelled) {
						check_cancelled();
					}
				}
			} catch (...) {
				stop.store(true);
				for (auto &t : threads) {
					t.join();
				}
				throw;
			}
			for (auto &t : threads) {
				t.join();
			}
		}
		SampleResult best;
		best.objective = -1e300;
		for (SampleResult &r : found) {
			best.draws += r.draws;
			if (r.objective > best.objective) {
				best.objective = r.objective;
				best.chosen = std::move(r.chosen);
				best.moves = std::move(r.moves);
			}
		}
		return best;
	}

	// One chain, from an empty world, cooled over the sweeps.
	SampleResult RunChain(const SampleOptions &opt, int chain, const std::atomic<bool> &stop) {
		SampleResult result;
		std::mt19937_64 rng(opt.seed * 1000003ULL + (uint64_t)chain);
		Reset();
		trace_ = opt.trace ? &result.moves : nullptr;
		std::vector<int32_t> order((size_t)n_);
		for (int32_t i = 0; i < n_; i++) {
			order[(size_t)i] = i;
		}
		const int sweeps = std::max(1, opt.sweeps);
		for (int s = 0; s < sweeps && !stop.load(); s++) {
			const double frac = sweeps > 1 ? (double)s / (double)(sweeps - 1) : 1.0;
			const double temp = opt.t_start * std::pow(opt.t_end / opt.t_start, frac);
			sweep_ = s + 1;
			std::shuffle(order.begin(), order.end(), rng);
			for (int32_t thing : order) {
				DrawPair(thing, temp, rng);
				if (pair_of_[(size_t)thing] >= 0) {
					DrawGroup(pair_of_[(size_t)thing], temp, rng);
				}
				result.draws += 2;
			}
		}
		trace_ = nullptr;
		result.objective = total_;
		for (size_t r = 0; r < pairs_.size(); r++) {
			if (chosen_[r]) {
				result.chosen.push_back((int32_t)r);
			}
		}
		return result;
	}

private:
	// One change to the world, kept so that it can be taken back.
	struct Step {
		int32_t pair;
		bool added;
	};

	void Reset() {
		pair_of_.assign((size_t)n_, -1);
		chosen_.assign(pairs_.size(), 0);
		count_.assign(size_.size(), 0);
		at_point_.assign(point_score_.size(), {});
		total_ = 0;
		log_.clear();
	}

	// Both return the change in the objective and record themselves for Undo.
	double Remove(int32_t r) {
		const SamplePair &p = pairs_[(size_t)r];
		double d = -p.weight;
		for (int32_t g : of_pair_[(size_t)r]) {
			if (count_[(size_t)g] == size_[(size_t)g]) {
				d -= score_[(size_t)g];
			}
			count_[(size_t)g]--;
		}
		d -= Leave(r);
		chosen_[(size_t)r] = 0;
		pair_of_[(size_t)p.a] = pair_of_[(size_t)p.b] = -1;
		log_.push_back({r, false});
		return d;
	}
	// A pair arrives at, or leaves, each point it touches. Both return what the
	// pair owes there: the point's score for every chosen pair it shares no group with.
	double Arrive(int32_t r) {
		double d = 0;
		for (int32_t p : points_of_[(size_t)r]) {
			for (int32_t q : at_point_[(size_t)p]) {
				if (!std::binary_search(joined_[(size_t)r].begin(), joined_[(size_t)r].end(), q)) {
					d += point_score_[(size_t)p];
				}
			}
			at_point_[(size_t)p].push_back(r);
		}
		return d;
	}
	double Leave(int32_t r) {
		double d = 0;
		for (int32_t p : points_of_[(size_t)r]) {
			auto &here = at_point_[(size_t)p];
			here.erase(std::find(here.begin(), here.end(), r));
			for (int32_t q : here) {
				if (!std::binary_search(joined_[(size_t)r].begin(), joined_[(size_t)r].end(), q)) {
					d += point_score_[(size_t)p];
				}
			}
		}
		return d;
	}
	double Add(int32_t r) {
		const SamplePair &p = pairs_[(size_t)r];
		double d = 0;
		// Whoever these two things were paired with is released first.
		if (pair_of_[(size_t)p.a] >= 0) {
			d += Remove(pair_of_[(size_t)p.a]);
		}
		if (pair_of_[(size_t)p.b] >= 0) {
			d += Remove(pair_of_[(size_t)p.b]);
		}
		d += p.weight;
		for (int32_t g : of_pair_[(size_t)r]) {
			if (++count_[(size_t)g] == size_[(size_t)g]) {
				d += score_[(size_t)g];
			}
		}
		d += Arrive(r);
		chosen_[(size_t)r] = 1;
		pair_of_[(size_t)p.a] = pair_of_[(size_t)p.b] = r;
		log_.push_back({r, true});
		return d;
	}
	// Takes back every change since the log was `mark` long, newest first.
	void Undo(size_t mark) {
		while (log_.size() > mark) {
			const Step s = log_.back();
			log_.pop_back();
			const SamplePair &p = pairs_[(size_t)s.pair];
			if (s.added) {
				for (int32_t g : of_pair_[(size_t)s.pair]) {
					count_[(size_t)g]--;
				}
				Leave(s.pair);
				chosen_[(size_t)s.pair] = 0;
				pair_of_[(size_t)p.a] = pair_of_[(size_t)p.b] = -1;
			} else {
				for (int32_t g : of_pair_[(size_t)s.pair]) {
					count_[(size_t)g]++;
				}
				Arrive(s.pair);
				chosen_[(size_t)s.pair] = 1;
				pair_of_[(size_t)p.a] = pair_of_[(size_t)p.b] = s.pair;
			}
		}
	}

	// Draws one of the moves in delta_, each with probability proportional to
	// exp(its change in the objective / temperature).
	size_t Pick(double temp, std::mt19937_64 &rng) {
		double top = -1e300;
		for (double d : delta_) {
			top = std::max(top, d);
		}
		double sum = 0;
		for (double &d : delta_) {
			d = std::exp((d - top) / temp);
			sum += d;
		}
		double r = std::uniform_real_distribution<double>(0.0, sum)(rng), acc = 0;
		for (size_t i = 0; i < delta_.size(); i++) {
			acc += delta_[i];
			if (r <= acc) {
				return i;
			}
		}
		return delta_.size() - 1;
	}

	// The die of one thing: every pair it could be in, and no pair.
	void DrawPair(int32_t thing, double temp, std::mt19937_64 &rng) {
		const std::vector<int32_t> &faces = of_thing_[(size_t)thing];
		const int32_t now = pair_of_[(size_t)thing];
		delta_.clear();
		log_.clear();
		delta_.push_back(now >= 0 ? Remove(now) : 0.0);
		Undo(0);
		for (int32_t r : faces) {
			delta_.push_back(r == now ? 0.0 : Add(r));
			Undo(0);
		}
		const size_t k = Pick(temp, rng);
		double d = 0;
		if (k == 0) {
			d = now >= 0 ? Remove(now) : 0.0;
		} else if (faces[k - 1] != now) {
			d = Add(faces[k - 1]);
		}
		total_ += d;
		Keep();
	}

	// A group this pair is in, completed in one move, or left as it is.
	void DrawGroup(int32_t pair, double temp, std::mt19937_64 &rng) {
		open_.clear();
		for (int32_t g : of_pair_[(size_t)pair]) {
			if (score_[(size_t)g] > 0 && count_[(size_t)g] < size_[(size_t)g]) {
				open_.push_back(g);
			}
		}
		if (open_.empty()) {
			return;
		}
		delta_.clear();
		delta_.push_back(0.0);
		log_.clear();
		for (int32_t g : open_) {
			delta_.push_back(Complete(g));
			Undo(0);
		}
		const size_t k = Pick(temp, rng);
		if (k > 0) {
			total_ += Complete(open_[k - 1]);
		}
		Keep();
	}
	// The draw is made: what it changed goes to the trace, if there is one.
	void Keep() {
		if (trace_) {
			for (const Step &s : log_) {
				trace_->push_back({s.pair, s.added, sweep_, total_});
			}
		}
		log_.clear();
	}
	// Chooses every pair of a group that is not chosen yet.
	double Complete(int32_t g) {
		double d = 0;
		for (int32_t i = first_[(size_t)g]; i < first_[(size_t)g + 1]; i++) {
			if (!chosen_[(size_t)members_[(size_t)i]]) {
				d += Add(members_[(size_t)i]);
			}
		}
		return d;
	}

	int32_t n_;
	std::vector<SamplePair> pairs_;
	std::vector<std::vector<int32_t>> of_thing_; // thing -> candidate pairs it is in
	std::vector<std::vector<int32_t>> of_pair_;  // pair -> groups it is in
	std::vector<int32_t> size_, first_, members_;
	std::vector<double> score_;
	std::vector<std::vector<int32_t>> joined_;    // pair -> pairs it shares a group with, sorted
	std::vector<std::vector<int32_t>> points_of_; // pair -> points it touches
	std::vector<double> point_score_;
	// The world.
	std::vector<int32_t> pair_of_; // thing -> its chosen pair, or -1
	std::vector<uint8_t> chosen_;
	std::vector<int32_t> count_;                 // group -> how many of its pairs are chosen
	std::vector<std::vector<int32_t>> at_point_; // point -> chosen pairs touching it
	double total_ = 0;
	std::vector<SampleMove> *trace_ = nullptr;
	int32_t sweep_ = 0;
	// Scratch.
	std::vector<Step> log_;
	std::vector<double> delta_;
	std::vector<int32_t> open_;
};

} // namespace pql
