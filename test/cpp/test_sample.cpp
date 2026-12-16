// The SAMPLE sampler, on its own: against brute force on tiny problems, for
// repeatability, and for a trace that plays back to the answer it stands for.
#include "pql/pql.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace pql;

static int g_failed = 0;
#define CHECK(cond, ...)                                                                                               \
	do {                                                                                                               \
		if (!(cond)) {                                                                                                 \
			g_failed++;                                                                                                \
			printf("   FAIL: ");                                                                                       \
			printf(__VA_ARGS__);                                                                                       \
			printf("\n");                                                                                              \
		}                                                                                                              \
	} while (0)

struct Problem {
	int32_t things = 0;
	std::vector<SamplePair> pairs;
	std::vector<SampleGroup> groups;
	std::vector<SamplePoint> points;
};

// A random problem small enough to try every subset of its pairs.
static Problem Random(std::mt19937_64 &rng, int32_t things, size_t npairs, size_t ngroups, size_t npoints) {
	std::uniform_real_distribution<double> weight(-1.0, 3.0), score(1.0, 5.0);
	Problem P;
	P.things = things;
	std::vector<uint8_t> used((size_t)(things * things), 0);
	while (P.pairs.size() < npairs) {
		const int32_t a = (int32_t)(rng() % (uint64_t)things), b = (int32_t)(rng() % (uint64_t)things);
		if (a == b || used[(size_t)(std::min(a, b) * things + std::max(a, b))]) {
			continue;
		}
		used[(size_t)(std::min(a, b) * things + std::max(a, b))] = 1;
		SamplePair p;
		p.a = a;
		p.b = b;
		p.weight = weight(rng);
		P.pairs.push_back(p);
	}
	for (size_t g = 0; g < ngroups; g++) {
		SampleGroup group;
		const size_t size = 2 + rng() % 2;
		for (size_t i = 0; i < size; i++) {
			group.pairs.push_back((int32_t)(rng() % npairs));
		}
		group.score = (rng() % 4 == 0 ? -1.0 : 1.0) * score(rng);
		P.groups.push_back(group);
	}
	for (size_t q = 0; q < npoints; q++) {
		SamplePoint point;
		const size_t size = 2 + rng() % 3;
		for (size_t i = 0; i < size; i++) {
			point.pairs.push_back((int32_t)(rng() % npairs));
		}
		point.score = -score(rng);
		P.points.push_back(point);
	}
	return P;
}

static bool SharesThing(const SamplePair &p, const SamplePair &q) {
	return p.a == q.a || p.a == q.b || p.b == q.a || p.b == q.b;
}

// The objective of a set of pairs, written out from the definition and sharing
// no code with the sampler. Returns false when the set is not a matching.
static bool Objective(const Problem &P, uint32_t set, double &total) {
	const size_t n = P.pairs.size();
	auto in = [&](int32_t r) {
		return (set >> r) & 1u;
	};
	total = 0;
	for (size_t i = 0; i < n; i++) {
		if (!in((int32_t)i)) {
			continue;
		}
		total += P.pairs[i].weight;
		for (size_t j = i + 1; j < n; j++) {
			if (in((int32_t)j) && SharesThing(P.pairs[i], P.pairs[j])) {
				return false;
			}
		}
	}
	// A group counts once all of its pairs are chosen. One that repeats a pair,
	// or whose own pairs share a thing, can never be complete.
	std::vector<std::vector<uint8_t>> joined(n, std::vector<uint8_t>(n, 0));
	for (const SampleGroup &g : P.groups) {
		bool possible = true, complete = true;
		for (size_t i = 0; i < g.pairs.size(); i++) {
			complete = complete && in(g.pairs[i]);
			for (size_t j = i + 1; j < g.pairs.size(); j++) {
				possible = possible && g.pairs[i] != g.pairs[j] &&
				           !SharesThing(P.pairs[(size_t)g.pairs[i]], P.pairs[(size_t)g.pairs[j]]);
			}
		}
		if (!possible) {
			continue;
		}
		for (int32_t a : g.pairs) {
			for (int32_t b : g.pairs) {
				joined[(size_t)a][(size_t)b] = 1;
			}
		}
		if (complete) {
			total += g.score;
		}
	}
	// A point charges every two chosen pairs it holds that no group joins.
	for (const SamplePoint &q : P.points) {
		std::vector<int32_t> here;
		for (int32_t r : q.pairs) {
			if (in(r) && std::find(here.begin(), here.end(), r) == here.end()) {
				here.push_back(r);
			}
		}
		for (size_t i = 0; i < here.size(); i++) {
			for (size_t j = i + 1; j < here.size(); j++) {
				if (!joined[(size_t)here[i]][(size_t)here[j]]) {
					total += q.score;
				}
			}
		}
	}
	return true;
}

static uint32_t AsSet(const std::vector<int32_t> &chosen) {
	uint32_t set = 0;
	for (int32_t r : chosen) {
		set |= 1u << r;
	}
	return set;
}

int main() {
	printf("== the objective it reports is the objective of what it returns, and the best there is\n");
	{
		std::mt19937_64 rng(11);
		int best_found = 0, problems = 0;
		for (int trial = 0; trial < 300; trial++) {
			const Problem P = Random(rng, 6 + (int32_t)(trial % 3), 8 + (size_t)(trial % 5), (size_t)(trial % 4),
			                         (size_t)(trial % 3));
			double best = -1e300;
			for (uint32_t set = 0; set < (1u << P.pairs.size()); set++) {
				double total;
				if (Objective(P, set, total)) {
					best = std::max(best, total);
				}
			}
			SampleOptions opt;
			opt.seed = (uint64_t)trial + 1;
			MatchSampler sampler(P.things, P.pairs, P.groups, P.points);
			const SampleResult out = sampler.Run(opt);
			double total = 0;
			const bool matching = Objective(P, AsSet(out.chosen), total);
			CHECK(matching, "trial %d: a thing is in two chosen pairs", trial);
			CHECK(std::fabs(total - out.objective) < 1e-9, "trial %d: reports %.6f, its pairs are worth %.6f", trial,
			      out.objective, total);
			CHECK(out.objective <= best + 1e-9, "trial %d: reports %.6f, above the best possible %.6f", trial,
			      out.objective, best);
			problems++;
			best_found += std::fabs(out.objective - best) < 1e-9 ? 1 : 0;
		}
		printf("   %d of %d tiny problems solved to the brute-force best\n", best_found, problems);
		// It is a sampler, so this is a rate and not a promise: 289 of 300 when this
		// was written. The checks above hold for every problem; this one only
		// guards against the search getting much worse.
		CHECK(best_found >= problems * 9 / 10, "only %d of %d reached the best", best_found, problems);
	}

	printf("== the same seed gives the same answer; a trace changes nothing and plays back to it\n");
	{
		std::mt19937_64 rng(5);
		for (int trial = 0; trial < 40; trial++) {
			const Problem P = Random(rng, 30, 20, 6, 6);
			SampleOptions opt;
			opt.chains = 5;
			opt.sweeps = 30;
			opt.seed = 100 + (uint64_t)trial;
			MatchSampler first(P.things, P.pairs, P.groups, P.points), second(P.things, P.pairs, P.groups, P.points);
			const SampleResult a = first.Run(opt), b = second.Run(opt);
			CHECK(a.chosen == b.chosen && a.objective == b.objective, "trial %d: two runs differ", trial);

			opt.trace = true;
			MatchSampler traced(P.things, P.pairs, P.groups, P.points);
			const SampleResult t = traced.Run(opt);
			CHECK(t.chosen == a.chosen && t.objective == a.objective, "trial %d: tracing changed the answer", trial);
			std::vector<uint8_t> held(P.pairs.size(), 0);
			bool sound = true;
			for (const SampleMove &m : t.moves) {
				sound = sound && held[(size_t)m.pair] != (m.added ? 1 : 0); // never chosen twice, never let go unheld
				held[(size_t)m.pair] = m.added ? 1 : 0;
			}
			std::vector<int32_t> end;
			for (size_t r = 0; r < held.size(); r++) {
				if (held[r]) {
					end.push_back((int32_t)r);
				}
			}
			CHECK(sound, "trial %d: the trace chooses a held pair or lets go of one that is not", trial);
			CHECK(end == t.chosen, "trial %d: the trace does not end in the answer", trial);
			CHECK(t.moves.empty() || std::fabs(t.moves.back().objective - t.objective) < 1e-9,
			      "trial %d: the trace's last objective is not the answer's", trial);
		}
	}

	printf("== edges of the input\n");
	{
		MatchSampler nothing(0, {}, {}, {});
		const SampleResult out = nothing.Run(SampleOptions());
		CHECK(out.chosen.empty() && out.objective == 0, "no pairs should give no answer");

		// Every pair worth less than nothing: the best matching is the empty one.
		std::vector<SamplePair> bad(3);
		for (int32_t i = 0; i < 3; i++) {
			bad[(size_t)i].a = 2 * i;
			bad[(size_t)i].b = 2 * i + 1;
			bad[(size_t)i].weight = -2.0;
		}
		MatchSampler unwanted(6, bad, {}, {});
		CHECK(unwanted.Run(SampleOptions()).chosen.empty(), "pairs with negative weights were chosen");

		bool refused = false;
		try {
			std::vector<SamplePair> self(1);
			self[0].a = self[0].b = 0;
			MatchSampler broken(1, self, {}, {});
		} catch (const std::invalid_argument &) {
			refused = true;
		}
		CHECK(refused, "a thing paired with itself was accepted");
	}

	printf("\n%s\n", g_failed ? "FAILED" : "all passed");
	return g_failed ? 1 : 0;
}
