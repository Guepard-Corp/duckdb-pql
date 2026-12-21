# How it works

## Leakage is structural

Features are drawn from `(-inf, anchor]` and labels from
`(anchor, anchor + horizon]`. Disjoint by construction, so a forecast cannot see
its own answer.

PQL enforces the corners rather than trusting them. A forecast over a child
table with no clock is refused, because every row would fall inside every window
and the label would collapse into a lifetime total that is also a feature.
Timestamps on the entity other than the anchor are excluded, because a column
like `last_seen_at` records the future. Labels whose window runs past the end of
the data are dropped and counted in `censored`, rather than scored against
outcomes that have not happened yet.

The same discipline shows up in the errors. Each of these was once accepted and
produced a plausible-looking, meaningless model:

- a text column as a target (it was being regressed as a dictionary code);
- an entity with no usable features (a constant model);
- non-unique entity keys (children attributed to one arbitrary row);
- `HORIZON 0`, unknown or out-of-range `OPTIONS`;
- a filter qualifier naming a relation it is not evaluated on;
- a `SPLIT` whose boundaries leave no training rows.

## Features

Per foreign-key link and per window of 7/30/90/365/all days: a count, a recency,
how evenly the events are spaced, and means of the most informative child
columns, computed exactly by prefix sums over time-sorted children, so a
windowed statistic is two array lookups rather than a scan.

Spacing is the coefficient of variation of the gaps between consecutive events,
divided by the mean gap so it says nothing about the rate the count already
carries. A member who returns every nine days and one who arrives in two bursts
have the same count, the same recency and the same window totals, and nothing
else separates them.

The anchor contributes where it falls in the week and in the year, as sine and
cosine pairs. Its raw value is deliberately not a feature: that is a straight
line through the training era, and a model that leans on it extrapolates
nonsense past the end of the data. Its phase within a cycle is a different thing,
and it is known at prediction time by definition.

Text columns are features too. A category is stored as a dictionary code, and a
code is an arbitrary integer, so feeding it in as a number would tell the model
that `basic` sits between `premium` and `trial`. Instead a column with few enough
values gets one slot per value, and a column with too many gets how often its
value occurs. Neither looks at the label, so neither can leak, and both are
counted over the training fold only. `MAX_CATEGORIES` sets the boundary, 16 by
default.

Two cases are left alone: a column holding one value everywhere carries nothing,
and a column with nearly one value per row is an identifier or free text rather
than a category. A value that appears only after training lands in the spare slot
when training had one, and otherwise sets no slot at all, so an unfamiliar
category gets no answer rather than an arbitrary one.

Foreign keys come from declared constraints, and otherwise from the `<table>_id`
convention (including `categories` → `category`). Text keys match as text. If a
child table has no clock, PQL follows a foreign key to find one (`line_items`
dated by its `transaction`, for instance), so you rarely need to denormalize by
hand.

## The learners

`arch = 'mlp'` (default) runs a small dense network over the entity's columns
plus those aggregates. Cheap: 30 features on the tutorial dataset.

`L2` adds decoupled weight decay, applied to weights and not to biases. It
defaults to 0, and on the tasks measured here it made no difference either way;
it is there for wide schemas, where the feature count grows with every linked
table.

`arch = 'sage'` is a heterogeneous GraphSAGE, one `W_self` per node type and one
`W_neigh` per edge type:

```
h_v = ReLU( W_self . x_v  +  SUM_r W_r . [ mean_{u in N_r(v)} x_u ; log1p(deg_r(v)) ] )
```

Because the neighbour arena is sorted by time, the neighbours visible at an
anchor are a *prefix* of a slice, so a running sum makes the mean of any prefix
a subtraction of two rows. That is both the exact-temporal guarantee and an O(C)
aggregation instead of O(degree × C).

Degree travels with the mean because a mean alone cannot tell how many
neighbours produced it, and on relational data the count is usually the signal:
mean alone scored 0.541 on a task whose ceiling is 0.833, mean plus degree
scored 0.755.

`OPTIONS (layers = 2)` adds a second hop, with each child embedded at its own
timestamp. On a task where the signal sits two hops out and one hop provably
cannot reach it, one hop scores 0.495 and two score 0.850.

Which one wins depends on the shape of the data, and it is worth trying both.
On the tutorial's spend forecast the dense model is ahead (56.13 MAE
against 61.80, persistence 94.98) while carrying 30 features to `sage`'s 641
parameters. `sage` earns its keep where structure reaches further than one hop,
which is what the two-hop number above measures.

### Trees, and letting validation choose

`arch = 'gbt'` fits gradient-boosted trees on the same features as `mlp`
([`gbt.hpp`](../pql-core/include/pql/gbt.hpp)): histograms of at most 255 bins per
feature, trees grown leaf by leaf, a logistic loss for a yes/no target and
absolute error for a number, with each leaf of a regression tree reset to the
median of its residuals. The validation fold decides how many trees are kept.
Trees do not care how a feature is scaled and split cleanly on "never
happened", which is where a small network struggles: skewed amounts, counts
that are mostly zero.

`arch = 'auto'` fits both and mixes them ([`blend.hpp`](../pql-core/include/pql/blend.hpp)).
The weight on the network is one of 0, ¼, ½, ¾, 1, whichever scores best on
the validation fold, so `auto` is never worse on validation than either half.
`ENSEMBLE = k` averages k networks from different seeds inside the mix, and
`REFIT = 1` fits once more on the training and validation rows together once
validation has chosen how long to train.

`LADDER = 1` adds a third answer for a number that is really a count. Absolute
error is minimised by the median, and trees look for it by nudging every row
up or down with equal force, which is a weak signal when most rows are the
same value. So `auto` also asks a ladder of yes/no questions, "at least 1?",
"at least 2?", one tree model per rung: the median is the number of rungs more
likely yes than no. It applies when the training labels take at most 16
distinct values, and it replaces the mixture only when it scores better on the
validation fold.

## More of the database: panels and `HOPS`

Two things widen what a row is described by; both are in the
[reference](reference.md#a-panel-one-question-asked-of-the-same-things-at-many-dates).

When the entity table is a panel (one row per entity per date, the answer in a
column) and the statement declares `HORIZON`, the earlier answers of the same
entity become features: the newest few, their mean, how old they are. An
answer describes `(date, date + HORIZON]`, so it is read only once that window
has closed before the row's own date. That rule is what keeps it from being a
leak.

`HOPS = 2` reads one table further in each direction: the columns of the table
the entity row points at, and the columns of the other tables its child rows
point at (a visit's ad, a review's product), averaged over the same windows as
everything else.

Features are measured back from the row's date, or from the end of the data
when the row's date is later than anything the database holds. A row asked
about next quarter is then described the way the training rows were, instead
of as an entity that has been silent for three months.

## Deciding: `OPTIMIZE`

`OPTIMIZE` turns predictions into a plan. It is one statement with three forms,
and two solvers behind them:

| form | decision | solver |
|---|---|---|
| plain `OPTIMIZE` | act on a row or not | the knapsack below (`solver.hpp`) |
| `OPTIMIZE ... CHOOSE` | one value of a column per row | the knapsack below (`solver.hpp`) |
| `OPTIMIZE ... ASSIGN` | a resource per row, optionally in sequence | the assignment search further down (`assign.hpp`), bounded through the knapsack |

In the first two forms each candidate row takes one of a few options, and the
plan maximises a total under linear limits over the whole plan. That is the
multiple-choice knapsack problem, which is NP-hard, so the solver is built to say
how good its answer is. `ASSIGN` is different in kind: a row's value depends on
what else its resource does, so it is solved as a constraint model of its own.

**What a choice changes** is asked of the model directly: the lever column is
set to each value in turn for every candidate row, and the rows are predicted
again through the same path `PREDICT` uses. Nothing else about a row moves, so
the difference between two of its predictions is what the model thinks the
lever does. The column is put back afterwards, whatever happens.

**The solver** tries, in order:

1. If every row taking its own best option already meets the limits, that is the
   answer.
2. A problem small enough to enumerate is enumerated.
3. Limits whose coefficients are whole at some power of ten (counts, budgets in
   whole units) are solved exactly by dynamic programming over their totals,
   when the table fits. When the costs are not whole, the same table is built
   twice on a grid: with costs rounded up, any plan that fits also fits the real
   limits; with costs rounded down, every real plan fits, so its best value
   bounds them all.
4. Otherwise the linear relaxation is solved by column generation over a small
   simplex. Its dual is a price per unit of each limit, and at any prices p the
   value `SUM_i max_k (v - p.a) + p.b` bounds every plan, whether or not the
   relaxation converged. A plan is read off at those prices, repaired if it
   breaks a limit, and improved a row at a time.
5. A depth-first search then runs over the rows those prices leave open. An
   option whose shortfall against its row's best at p exceeds the gap to the best
   plan so far cannot be in a better one, which fixes most rows outright.
   Finishing the search proves the plan optimal; running out of nodes leaves it
   and the bound as they were.

The tests hold the solver to brute force on thousands of random problems, along
each of these paths with the ones before it switched off, to exact programmes on
larger knapsacks, and the simplex to an optimality certificate on every answer.

**Tasks on resources: `OPTIMIZE ... ASSIGN`.** The knapsack above decides one
option per row under global totals. `ASSIGN` is for plans where a placement's value depends on
the rest of the resource's plan: a truck's second load starts where the first
ended, a machine pays a changeover between two products. It is a constraint
model, solved the way such models are in practice (`assign.hpp`):

1. *Ruin.* A task is picked at random, and from the resources of its nearest
   neighbours a short string of consecutive tasks is taken out (sometimes with
   a few kept in the middle). Strings, not scattered tasks, are what free up
   room: the slack lets a reinsertion reorder a whole stretch. This is SISR,
   "slack induction by string removals" (Christiaens and Vanden Berghe, 2020),
   among the strongest known methods for routing with time windows.
2. *Recreate.* The removed tasks, and unplaced tasks near them, go back one at
   a time where each adds the most, in an order drawn from a few rules (random,
   most valuable, earliest window), each position skipped with a small chance.
   A task worth more on nothing stays on nothing. Every position keeps the
   latest moment its task may begin without making a later one late, so an
   insertion is checked in constant time.
3. *Accept* by simulated annealing on a cooling schedule; deterministic for a
   seed. A copy of every new best is polished by local search (exchange the
   ends of two resources' sequences, swap two tasks, move one, swap a placed
   task for an unplaced one) and kept as the answer.
4. *Bound.* With sequencing relaxed (every task at its cheapest possible
   setup) the problem is a multiple-choice knapsack over the per-resource
   limits, which the first solver bounds from above; no plan beats that bound,
   and `EXPLAIN` reports it beside the plan. It is loose when setups matter.

The model is asked once per resource and once for `ELSE`, exactly as `CHOOSE`
asks it per value, so `prediction` is the value of *this task on this resource*.

## Choices that depend on each other: `SAMPLE`

`OPTIMIZE` works because each row has a value of its own and the limits are
totals. Some problems have no such value: a pair is right or wrong depending on
which other pairs are chosen. Three pieces of a torn page meet at a corner only
if all three joins are made, and no single join says so.

`SAMPLE` states such a problem as tables of numbers and searches it:

- every candidate pair has a **weight**, its evidence by itself;
- a thing is in **at most one** chosen pair;
- a **group** of pairs (`TOGETHER`) adds its score when all of them are chosen;
- a **point** (`APART`) adds its score for every two chosen pairs that meet
  there without a group joining them.

The sum of those is the objective. The search is a Gibbs sampler: it holds one
set of chosen pairs and repeatedly takes one thing, computes the objective for
each pair that thing could be in, and for no pair, with everything else held
still, and draws one with probability proportional to
`exp(objective / temperature)`. A second kind of move completes a whole group
at once, since a group that only pays when complete would otherwise be reached
by luck. The temperature falls from 2.0 on the first sweep to 0.05 on the last,
so the search wanders early and settles late.

Three choices in the implementation are worth knowing:

1. **One code path for trying and doing.** A move's effect on the objective is
   found by making the move and taking it back, with the same functions that
   make it for real. There is no separate formula to keep in step.
2. **Chains are independent.** Each starts from nothing with its own random
   stream, derived from the seed and the chain's number. They run in parallel
   and the best one wins, ties going to the lowest number, so the result is the
   same on one core as on sixteen.
3. **Evidence is precomputed.** The sampler knows nothing about what the things
   are. Everything it uses is a lookup, which is why a problem with thousands
   of candidate pairs takes well under a second.

It lives in [`sample.hpp`](../pql-core/include/pql/sample.hpp); the syntax is in the
[reference](reference.md#sample-choices-that-depend-on-each-other).

## Performance

The language lives in self-contained headers under
[`pql-core/include/pql/`](../pql-core/include/pql/), one per part (grammar, data,
features, each learner, training, prediction, the optimiser, the sampler),
pulled in by
[`pql.hpp`](../pql-core/include/pql/pql.hpp); none of them includes a DuckDB header.
A learning algorithm is one header behind the `Learner` interface in
`learner.hpp`, picked by `ARCH`.

Children live in a CSR arena: one flat array per link, contiguous per-parent
slices, and the child layer's own features and gate masks are permuted into that
same order so a batch reads them in one sweep. Buckets already in time order skip
sorting entirely; the rest are radix sorted. Per-step buffers come from a single
arena sized up front from `(batch, channels, relation widths)`.

The linear algebra is three kernels, each holding a block of the *output* in
vector registers and reducing on an outer loop. That is the opposite of writing
a dot product per output element, which ends in a horizontal reduction and
reloads the weight row once per row of the batch; the difference is roughly ten
times. Block shapes are compile-time constants, chosen per K by measurement
rather than by rule, and a weight matrix is transposed when the reduction axis
would otherwise be the wrong one: K*N writes against B*K*N multiply-adds.

The loader consults the catalog first and reads only the tables and columns that
can influence the model, straight from `DataChunk` buffers with no per-cell
`Value`. Adding 2.5M rows of unrelated tables leaves training time unchanged.

---

## Worked examples

[`examples/tutorial.sql`](../examples/tutorial.sql) is the dataset the
[tutorial](tutorial.md) walks through: load it and every statement there runs
as written.

[`examples/shop_demo.sql`](../examples/shop_demo.sql) is self-contained:
it creates its own tables and trains three models end to end.

[`examples/optimize_demo.sql`](../examples/optimize_demo.sql) is
self-contained too: a breakdown forecast turned into a maintenance plan, with
service bays, a budget, and a plan chosen per truck.

[`examples/sample_demo.sql`](../examples/sample_demo.sql) is `SAMPLE` on four
rows: weights alone, then a group, then a point, then a trace.

[`examples/sunnyside_demo.sql`](../examples/sunnyside_demo.sql) runs
against a real point-of-sale database, with
[`sunnyside_export.sh`](../examples/sunnyside_export.sh) and
[`sunnyside_load.sql`](../examples/sunnyside_load.sql) to bring it over
from Postgres.

A daily forecast with the last 30 days held back:

```sql
TRAIN MODEL daily
  PREDICT COUNT(line_items) FOR products
  EVERY 1 DAY HORIZON 1 DAY
  SPLIT TEMPORAL VALIDATE FROM '2026-03-21' TEST FROM '2026-04-20'
  OPTIONS (epochs = 60, hidden = 48);

BACKTEST MODEL daily FROM '2026-04-20';
```

On that database: 15,010 training rows, 2,755 held out, no tables built by hand.
It needs the Postgres export above, so unlike the tutorial it is not reproducible from
this repository alone.

---
