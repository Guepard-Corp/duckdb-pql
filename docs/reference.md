# Reference

## Syntax

```
TRAIN [OR REPLACE] MODEL <name>
  PREDICT <target>
  FOR <table> [AS <alias>]
  [ WHERE <filter> ]                        -- which entities take part
  [ AT <column> | EVERY <n> <unit> ]        -- anchor: read one, or generate them
  [ HORIZON <n> <unit> ]                    -- how far ahead (on a column: when its value becomes known)
  [ USING GRAPH (<table>, ...) ]            -- restrict which tables are used
  [ EXCLUDE (<column>, ...) ]               -- columns the model must not see
  [ SPLIT TEMPORAL VALIDATE FROM <ts> TEST FROM <ts> ]
  [ OPTIONS (<key> = <value>, ...) ]

PREDICT <target> FOR <table> [AS <alias>] [ WHERE <filter> ] USING MODEL <name>

BACKTEST MODEL <name> [ FOR <table> ] [ WHERE <filter> ] [ FROM <ts> ] [ TO <ts> ]

EXPLAIN MODEL <name> [ FOR <table> ] [ WHERE <filter> ]

DROP MODEL [IF EXISTS] <name>

[EXPLAIN] OPTIMIZE <table> [AS <alias>]   -- one statement, three forms:
  [ WHERE <filter> ]                        --   neither clause: which rows to act on
  [ AT <column> | AT <timestamp> ]          --   CHOOSE: a value per row
                                            --   ASSIGN: a resource per row (at most one of the two)
  [ CHOOSE <column> IN (<value>, ...) ]
  [ ASSIGN <column> OVER <table>.<key> [ ELSE <value> ]
      [ ONLY IF <filter> ]
      [ SEQUENCE [ FROM resource.<column> ]
          [ START <expression> ] [ SETUP <expression> ] [ DURATION <expression> ]
          [ WINDOW BETWEEN <column> AND <column> ] ] ]
  MAXIMIZE | MINIMIZE <total>
  [ SUBJECT TO <total> (<= | >=) <number> [ AND ... ] ]
  [ USING MODEL <name> ]                    -- only to plan with `prediction` or CHOOSE

  <total> := SUM(<expression>) [ FILTER (WHERE <filter>) ]
           | COUNT(*)          [ FILTER (WHERE <filter>) ]
  with ASSIGN, each limit is per resource:  <total> PER <column> (<= | >=) (<number> | resource.<column>)

SAMPLE <table>                            -- one row per pair that might belong together
  MATCH <column> WITH <column>              -- the two things a row pairs
  MAXIMIZE SUM(<column>)                    -- the pair's weight
  [ TOGETHER <table> (<group>, <column>, <column>) SCORE <column> ]   -- pairs that score as a set
  [ APART <table> (<point>, <column>, <column>) SCORE <column> ]      -- pairs that must not meet
  [ OPTIONS (chains = <n>, sweeps = <n>, seed = <n>, trace = 0 | 1) ]

SELECT * FROM pql_models()               -- the models in this session
```

Every statement is also reachable as a table function, `pql_exec('<statement>')`,
which is how you join a prediction to other tables or wrap a `TRAIN` in a
`SELECT`. `pql_exec('SHOW MODELS')` is the same listing as `pql_models()`.
(`SHOW MODELS` on its own is not available: DuckDB parses `SHOW <name>` as
`DESCRIBE <name>` before an extension sees it.)

Tables are named without a schema, so a bare name has to mean one table. PQL
resolves it the way an unqualified name resolves in SQL: the session's own
schema first, then a unique match anywhere else. When the same name lives in
several schemas and none of them is the current one, it refuses rather than
picking whichever the catalog listed first.

`PREDICT` and `FOR` come first; the optional clauses may follow in any order.
`PREDICT` inherits `AT` and `HORIZON` from the model.

### Training over a name that is taken

`TRAIN MODEL churn` twice is an error the second time:

```
pql: a model named 'churn' already exists. Use TRAIN OR REPLACE MODEL to
replace it, or DROP MODEL churn first
```

Rerunning a statement and silently discarding the model that was there is not
something anyone asks for, and the failure is quiet: the name still resolves, so
nothing looks wrong. `TRAIN OR REPLACE MODEL` says you meant it. The check
happens before any work, so you are not made to wait for a model that is then
thrown away.

`pql_models()` carries a `statement` column holding the full defining statement,
including `OPTIONS` and `EXCLUDE`. Copy it to retrain, or read it to see exactly
what a model was given.

### `EXCLUDE`: columns the model must not see

`EXPLAIN` tells you what a model leans on. `EXCLUDE` is how you answer it.

```sql
TRAIN MODEL demand PREDICT COUNT(visits) FOR members AT joined HORIZON 30 DAYS
  EXCLUDE (internal_note, visits.staff_flag);
```

A bare name is a column of the entity; qualify it to reach a child table's. It
applies before anything is fitted, so an excluded column contributes no
standardisation statistics and no category counts either, and it means the same
thing whichever `arch` is asked for.

A name that matches no column is an error rather than a no-op. A misspelt
`EXCLUDE` that quietly left the column in the model would be the worst of both:
you would believe it was gone.

Reach for it when a column is a leak you cannot remove upstream, when it is free
text that is really an identifier, or when `EXPLAIN` says it is worth nothing and
you would rather not pay for the width.

### `EXPLAIN MODEL`: what it is actually using

```sql
EXPLAIN MODEL demand;
```
```
│ feature                │ slots │ importance │
│ plan (category)        │     3 │     7.7444 │
│ anchor: phase of week  │     2 │     0.0018 │
│ visits: count 30d      │     1 │     0.0000 │
```

Each feature group is shuffled across rows in turn, leaving every other feature
and the labels where they were, and `importance` is how much worse the model
then scores. A feature it does not use costs nothing to destroy. This is
measured rather than read off the weights, so it reflects what the network does
with a feature and not how large its first-layer weights happen to be.

Scored on the same fold training held out. Shuffling on rows the model was
fitted on rewards memorised noise: a column of random numbers looked as
important as a real driver until this used the test fold instead.

A one-hot block counts as one group. Splitting it would divide the column's
contribution across its slots and make every piece look unimportant.

`arch = 'sage'` models are refused: their inputs are gathered from the graph per
batch rather than laid out as a vector, so there is nothing to permute.

### `OPTIMIZE`: from a prediction to a decision

A prediction says what will happen. `OPTIMIZE` says what to do about it, given
what each action is worth and what you can afford. It is one statement with
three forms, which differ in what is decided:

| form | decides | limits | rows interact | solver |
|---|---|---|---|---|
| no `CHOOSE` or `ASSIGN` | which rows to act on | totals over the plan | only through the totals | multiple-choice knapsack |
| `CHOOSE <column> IN (...)` | one value per row, from a list | totals over the plan | only through the totals | multiple-choice knapsack |
| `ASSIGN <column> OVER <table>.<key>` | which row of another table (a resource) each row goes to, or none | per resource (`PER`), and with `SEQUENCE` the order, setups and time windows | through the resource they share | string-removal search, with a knapsack bound |

The first two are covered here. `ASSIGN` has [its own section](#optimize--assign-tasks-on-resources):
with it, a row's value depends on what else its resource does (a crew's hours
run out, a truck's next load starts where the last one ended), which a choice
per row under global totals cannot express. A statement uses `CHOOSE` or
`ASSIGN`, not both.

**Which rows to act on.** Five service bays this week, a breakdown costs 4200,
a service costs what the truck's row says:

```sql
OPTIMIZE trucks WHERE status = 'active'
  MAXIMIZE SUM(prediction * 4200 - service_cost)
  SUBJECT TO COUNT(*) <= 5
  USING MODEL breakdown;
```

The result is the rows to act on, the most valuable first, keyed and anchored
the way `PREDICT`'s rows are: the key, the anchor when the model has one,
`prediction`, and `objective`, which is that row's share of the total. Without
`SUBJECT TO`, it is every row whose share is worth having.

**A value per row.** `CHOOSE` names a column and the values it may take, and
`OPTIMIZE` picks one for every row:

```sql
OPTIMIZE customers
  CHOOSE offer IN ('none', '10%', '20%')
  MAXIMIZE SUM(prediction - CASE offer WHEN '10%' THEN 10 WHEN '20%' THEN 20 ELSE 0 END)
  SUBJECT TO SUM(CASE offer WHEN '10%' THEN 10 WHEN '20%' THEN 20 ELSE 0 END) <= 5000
  USING MODEL spend;
```

To learn what an offer does, PQL sets each row's `offer` to each value in turn
and predicts again. Inside the totals, `offer` reads the value being tried, so
costs can depend on it. The result has a row for every candidate with the value
chosen, in a column named after the lever. A numeric column works the same way:
`CHOOSE price IN (9.99, 12.99, 14.99)` with `MAXIMIZE SUM(prediction * price)`.
`WHERE` reads the lever as it stands today, so `WHERE offer = 'none'` plans for
the customers on no offer now.

**Expressions** are numbers, the entity's numeric columns, `prediction`, `+ - *
/`, and `CASE`, in both its forms. Text only appears in comparisons, inside
`CASE WHEN` or `FILTER (WHERE ...)`. The bare word `prediction` is the model's
answer; a column of that name is still reachable quoted or qualified.

A row whose total has no value is refused: a `NULL` in a column it reads, or a
division by zero. SQL's `SUM` would skip that row, which in a plan means treating
an unknown cost as free, and the plan would then fill up with exactly those rows.
Leave them out with `WHERE ... IS NOT NULL` instead. One departure from SQL: a
`CASE` with no `ELSE` and no matching `WHEN` is 0, not `NULL`. Inside a `SUM` they
mean the same thing.

**Limits** are `<=` or `>=`. An exact `=` is rarely reachable with whole
choices, so bound a total from both sides instead. `FILTER (WHERE ...)` narrows a
total to some rows: `COUNT(*) FILTER (WHERE offer != 'none') <= 300` is at most
300 offers.

**`EXPLAIN OPTIMIZE`** solves the same plan and reports its totals:

| measure | value | bound |
|---|---|---|
| `objective` | the plan's total | the best any plan meeting the limits could reach |
| `status quo` | the total with every lever as it is today (`CHOOSE` only) | |
| each limit, as written | the plan's total for it | the limit |
| `rows` | the rows the plan was chosen from | |
| `<lever> = <value>`, or `selected` | how many rows got it | |

`status quo` is what today's levers are predicted to score, for comparison;
nothing makes it meet the limits, and it often does not.

When `bound` equals `value` on the objective, the plan is proven to be the best
one. That is the case for every limit written in whole units at a size the
solver can tabulate (a count, a budget in whole currency units), for problems
small enough to enumerate, and whenever its search finishes. Otherwise the gap
between the two is how much better a plan could possibly be, which on thousands
of rows is usually a rounding error.

A plan that cannot meet its limits is an error, not an empty result. The message
says which limit no plan can meet on its own, or that the limits contradict each
other. When the solver could not prove either, it says it found no plan and
that one may still exist.

The limits are meant to be a handful: a budget, a capacity, a cap or a minimum
per segment. With a few dozen the plan is still usually proven best or close to
it. With hundreds, say a minimum for each of hundreds of small groups, the
search can stop short: the gap to the bound widens, and it can fail to find a
plan that exists.

**What `CHOOSE` refuses.** The question "what if this row's offer were X" only
has an answer when the model reads `offer` as an input, and only for values it
saw while training. So `CHOOSE` refuses:

- a column the model does not read: a key, a constant, an `EXCLUDE`d column, or
  one with nearly one value per row;
- a text value that never appeared in training, which would set no input at all;
- a text column with more values than `MAX_CATEGORIES`, which the model only
  knows by how common each value is (retrain with a higher `max_categories`);
- a number outside every value the column has in the table;
- the model's own target, its anchor, and timestamps.

**How far to trust a plan.** The model's answer to "what if" is only as good as
the history behind it. If offers went mostly to customers who were about to buy
anyway, the model learns that offers come before purchases, not that they cause
them, and the plan will hand out offers where they change nothing. History
where the lever was set at random, or by a rule that only uses columns the model
can see, is what makes the answer causal. And a plan is chosen because the model
scores it highly, so its `objective` leans optimistic: it is the model's
estimate, not a measurement. Try the plan on part of the rows before rolling it
out to all of them.

### Anchors: `AT` or `EVERY`

Use `AT <column>` when your rows already carry the moment they are about, and a
snapshot table, an events table, anything with a meaningful timestamp per row.

Use `EVERY <n> <unit>` when they do not. A `products` row is a catalog entry
with no moment in it, so PQL generates a grid across the data's span: starting
one horizon in, so the first example has history, and stopping one horizon
short, so no label is cut off by the end of the data.

### Filters

`=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`, `IN (...)`, `NOT IN (...)`,
`IS [NOT] NULL`, combined with `AND`, `OR`, `NOT` and parentheses. Numbers may
carry a sign. Quoted dates work wherever a timestamp belongs:

```sql
PREDICT COUNT(sales) FOR products WHERE as_of = '2026-04-01' USING MODEL demand;
PREDICT COUNT(txns) FOR accounts WHERE balance < -100 USING MODEL churn;
```

### Options

| option | default | range |
|---|---|---|
| `EPOCHS` | 60 | 1 to 100000 |
| `HIDDEN` | 64 | 1 to 1024 |
| `LR` | 0.01 | 1e-6 to 1 |
| `BATCH` | 64 | 1 to 65536 |
| `SEED` | 42 | any |
| `MEAN_COLS` | 3 | 0 to 64 |
| `ARCH` | `mlp` | `mlp`, `sage`, `gbt` (gradient-boosted trees) or `auto` (the network and the trees, mixed by the validation fold) |
| `LAYERS` | 1 | 1 or 2 (`sage` only) |
| `MAX_CATEGORIES` | 16 | 0 to 4096; above it a text column is frequency-encoded rather than given a slot per value |
| `L2` | 0 | 0 to 1; decoupled weight decay, on weights and not biases |
| `LOG_TARGET` | 0 | 0 or 1; fit a non-negative attribute on `log1p` and read it back with `expm1` (skewed counts and amounts) |
| `TREES` | 2000 | 1 to 100000 (`gbt`, `auto`); an upper bound, the validation fold stops it sooner |
| `LEAVES` | 31 | 2 to 1024 (`gbt`, `auto`); leaves per tree |
| `HOPS` | 1 | 1 or 2; how far from the entity the features reach, see below |
| `REFIT` | 0 | 0 or 1; after validation has chosen how long to train, fit again on the training and validation rows together. The validation metric reported is the first fit's |
| `ENSEMBLE` | 1 | 1 to 32 (`auto`); fit this many networks from different seeds and average them. The trees stay single |
| `LADDER` | 0 | 0 or 1 (`auto`, regression targets); also answer a count as a ladder of yes/no questions ("at least 1?", "at least 2?") and keep that answer when validation prefers it. Applies when the training labels take at most 16 distinct values. Several times slower to train |

With `gbt` and `auto`, `LR` defaults to 0.05 and `L2` to 1, and they mean the
trees' step size and leaf penalty.

### Choosing a learner

`mlp` is a small network on the feature vector. `gbt` grows gradient-boosted
trees on the same vector: a classifier on the logistic loss, a regression on the
absolute error (each leaf is the median of its rows, which is what MAE rewards).
Trees usually win on skewed regression targets and on wide tables of unrelated
columns; the network usually ranks better on small data. `auto` fits both and
lets the validation fold pick the mixture of their answers, from all network to
all trees in five steps, so it costs the two fits and is not worse on validation
than either alone.

### A panel: one question, asked of the same things at many dates

```sql
-- labels(customer_id, asked_at, churned): one row per customer per date
TRAIN MODEL churn PREDICT labels.churned FOR labels AT asked_at HORIZON 90 DAYS
  OPTIONS (arch = 'auto', hops = 2);
```

A row of `labels` points at a customer, so it reads that customer's history up
to `asked_at`. Three things make such a model much stronger, and all three come
from the statement above.

**`HORIZON` on a column** says how long after `AT` the value becomes known. With
it a row also reads the earlier answers: the same customer's previous labels
(the newest three, their mean, how old the newest is), and the labels of rows
that share a text value with it (other customers in the same city). Only labels
whose window had closed by the row's own date are read, so a row never sees its
own label or a later one. Without `HORIZON` nothing says when a label matures,
and none of this is built.

**`HOPS = 2`** reaches one table further in each direction. The table a row
points at lends it its columns (the customer's plan and region describe the
label row). In the history, each child row lends the columns of the *other*
table it points at: a visit points at an ad, so the visitor's history carries
the average price and the category mix of the ads they looked at. Short text
columns of those tables (32 distinct values or fewer) are read as shares: "how
many of this user's replies were 'yes'".

**Dates past the end of the data.** History is measured back from the row's
date, or from the last instant any table knows about when the date is later.
A question dated next year about a database that stops today is answered from
today's history, not from a year of silence.

### OPTIMIZE without a model

`USING MODEL` is needed only when the plan uses what a model knows: the word
`prediction`, or `CHOOSE` (which asks the model what each value would do).
Without it, OPTIMIZE is constraint programming on the table's own columns: a
value, a distance, a capacity. There is no `prediction` column in the result,
and with `ASSIGN`, a task left on `ELSE` adds nothing to the totals, as a row
not picked adds nothing without `ASSIGN`.

```
OPTIMIZE loads ASSIGN truck OVER trucks.truck ELSE 'partner'
  ONLY IF resource.trailer = trailer
  MAXIMIZE SUM(value)
  SUBJECT TO COUNT(*) PER truck <= 1;
```

### OPTIMIZE ... ASSIGN: tasks on resources

`ASSIGN` is the third form of `OPTIMIZE`: the same statement, the same
`MAXIMIZE`/`MINIMIZE`, `SUBJECT TO`, `USING MODEL` and `EXPLAIN`, with the
decision being a resource per row instead of a yes/no or a value. It places
every row of the table (a task) on a row of another table (a resource), or on
nothing, and judges the plan by the same totals. It is the
form for problems where a placement's value depends on what else the
resource does: loads on trucks, jobs on machines with changeovers, visits on
technicians' days, shifts on staff with a cap each.

```
OPTIMIZE orders WHERE week = 1 AT received_at
  ASSIGN truck OVER trucks.unit ELSE 'carrier'
    ONLY IF resource.equipment = equipment
         OR (resource.equipment = 'reefer' AND equipment = 'dry_van')
    SEQUENCE FROM resource.free_from
      START    1.17 * DISTANCE(resource.lat, resource.lon, pickup_lat, pickup_lon) / 50
      SETUP    1.17 * DISTANCE(prev.delivery_lat, prev.delivery_lon, pickup_lat, pickup_lon) / 50
      DURATION miles / 50 + 4
      WINDOW BETWEEN pickup_from AND pickup_to
  MAXIMIZE SUM(prediction - plan.setup * 50 * 1.24)
  SUBJECT TO SUM(plan.setup + plan.duration) PER truck <= resource.hours
  USING MODEL margin_bd;
```

- `ASSIGN <column> OVER <table>.<key>`: the task column that will hold the
  resource's key, and the resource table with its key column. The model must
  read that column (as with `CHOOSE`), and must have seen every key, and the
  `ELSE` value, while training: the plan asks it "what is this task worth on
  this resource?" by setting the column and predicting again.
- `ELSE <value>`: what the column reads when a task is placed on nothing. Without
  it every task must be placed.
- `ONLY IF <filter>`: which pairings are allowed. The filter may compare a task
  column with a resource column (`resource.<column>`), or either with a value.
- `SEQUENCE`: the tasks on a resource are ordered. `START` is the hours from the
  resource's own state to its first task, `SETUP` the hours between consecutive
  tasks (`prev.<column>` is the task placed before), `DURATION` the hours a task
  occupies the resource; each may name task and resource columns. `WINDOW`
  gives two task columns a task must begin between; `FROM resource.<column>` is
  when each resource becomes free. Windows and `FROM` are timestamps, or
  numbers on one clock in hours. Without `SEQUENCE` the plan is an assignment
  under per-resource limits.
- `DISTANCE(lat1, lon1, lat2, lon2)` is great-circle miles, usable in any
  expression.
- In the totals, `plan.setup`, `plan.duration` and `plan.begin` are the
  placement's values (hours; `begin` on the clock). They must enter a total
  linearly, so the solver can price a placement.
- `SUBJECT TO <total> PER <column> <= <number | resource.<column>>`: one limit
  per resource; a limit may use `plan.setup` and `plan.duration`.

The plan has one row per task, in table order, with the lever column holding
the resource key or the `ELSE` value, `prediction`, `objective`, and then
`sequence` (its position on the resource, NULL when placed on nothing),
`begin` (a timestamp when the windows are timestamps, otherwise hours),
`setup` and `duration`.

When the plan is a pure pairing (every limit is `COUNT(*) PER <lever> <=` a cap,
and the tasks are not sequenced, or each resource takes at most one task with no
`WINDOW`), what each task is worth on each resource is known up front, and PQL
solves it exactly with the Hungarian algorithm: the bound equals the objective.
Anything else (routes, sums such as hours, floors, windows) is searched.

`EXPLAIN` reports the objective and its bound, then each limit once per
resource (`<limit> for <key>`: that resource's usage against its own cap),
the number of rows, and how many tasks each resource and the `ELSE` value
received. The bound relaxes the sequencing (every task at its cheapest
possible setup) and is a true upper limit; `value = bound` means the plan is
proven best.

### `SAMPLE`: choices that depend on each other

`OPTIMIZE` scores each row by itself. Some problems are not like that: whether a
pair belongs in the answer depends on which other pairs are in it. `SAMPLE`
picks a set of pairs for those. It takes no model: you give it tables of
numbers, and it returns the pairs that go best together.

[`examples/sample_demo.sql`](../examples/sample_demo.sql) runs everything in
this section.

#### The smallest example

Four scraps of a torn note. Each row is a guess that two scraps were torn from
each other, with a weight saying how good the guess looks by itself.

```sql
CREATE TABLE pairs(scrap INT, other INT, weight DOUBLE);
INSERT INTO pairs VALUES (1, 2, 1.5), (3, 4, 1.0), (1, 3, 2.0), (2, 4, 1.0);

SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight);
```

| scrap | other | weight | objective |
|---|---|---|---|
| 1 | 3 | 2.0 | 3.0 |
| 2 | 4 | 1.0 | 3.0 |

A scrap is joined to at most one other, so the choice is between 1-3 with 2-4
(3.0 in total) and 1-2 with 3-4 (2.5). The first wins.

#### The clauses

| clause | required | what it says |
|---|---|---|
| `SAMPLE pairs` | yes | The table of candidates: one row per pair of things that might belong together. |
| `MATCH a WITH b` | yes | The two columns naming the things. A thing ends up in at most one chosen pair, on either side. |
| `MAXIMIZE SUM(weight)` | yes | The column holding each pair's weight. |
| `TOGETHER groups (g, a, b) SCORE s` | no | Sets of pairs that score together. |
| `APART points (p, a, b) SCORE s` | no | Places where two unrelated pairs must not meet. |
| `OPTIONS (...)` | no | How long to search, and whether to return a trace. |

**The candidates.** List each pair once, in either order: `(1, 3)` and `(3, 1)`
are the same pair, and giving both is an error. Things can be any type; two
values are the same thing when they print the same. A row with a NULL in either
column is skipped. Every weight has to be a finite number.

**The weight** is the evidence for one pair by itself, as a log: adding weights
multiplies plausibilities. Zero means "no opinion". A pair with a negative
weight is only chosen when a group pays for it.

**`TOGETHER`** adds evidence about sets of pairs. Each row of its table puts one
pair in one group, and all rows of a group carry the same score. When every
pair of a group is chosen, the score is added once: positive for pairs that
confirm each other, negative for pairs that cannot both hold.

```sql
CREATE TABLE confirmations(confirmation VARCHAR, scrap INT, other INT, score DOUBLE);
INSERT INTO confirmations VALUES ('lines', 1, 2, 5), ('lines', 3, 4, 5);

SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight)
  TOGETHER confirmations (confirmation, scrap, other) SCORE score;
```

| scrap | other | weight | objective |
|---|---|---|---|
| 1 | 2 | 1.5 | 7.5 |
| 3 | 4 | 1.0 | 7.5 |

The group turns the answer over: 1.5 + 1.0 + 5 beats 3.0. A group that names a
pair missing from the candidates can never be complete, and is ignored.

**`APART`** says which pairs must not be chosen together, by naming where they
meet. Each row says one pair touches one point, and all rows of a point carry
the same score, normally negative. Every two chosen pairs at the same point get
that score, unless a `TOGETHER` group contains both, which means they belong
together there.

```sql
CREATE TABLE spots(spot VARCHAR, scrap INT, other INT, score DOUBLE);
INSERT INTO spots VALUES ('middle', 1, 3, -4), ('middle', 2, 4, -4);

SAMPLE pairs MATCH scrap WITH other MAXIMIZE SUM(weight)
  APART spots (spot, scrap, other) SCORE score;
```

| scrap | other | weight | objective |
|---|---|---|---|
| 1 | 2 | 1.5 | 2.5 |
| 3 | 4 | 1.0 | 2.5 |

Choosing 1-3 with 2-4 would now total 3.0 - 4 = -1.0. You could say the same
with a `TOGETHER` group of two and a negative score for every two pairs that
clash, but that table grows with the square of the pairs at a point; `APART`
takes one row per pair. A row naming a pair missing from the candidates is
ignored.

**The objective** is what `SAMPLE` maximizes: the weights of the chosen pairs,
plus the score of every complete group, plus the score of a point for every two
unjoined pairs chosen there.

#### Options

| option | default | meaning |
|---|---|---|
| `chains` | 8 | Independent searches, each starting from nothing. The best one is returned. 1 to 1024. |
| `sweeps` | 100 | How many times each chain goes over every thing. 1 to 100000. |
| `seed` | 1 | The random stream. The same seed gives the same result. |
| `trace` | 0 | `1` returns the moves of the winning chain in place of its result. |

More chains and more sweeps make a good result more likely and take
proportionally longer. Chains run side by side, one per core; the result does
not depend on how many cores there are.

#### What comes back

One row per chosen pair:

| column | meaning |
|---|---|
| the two `MATCH` columns | the pair, as it was written in the candidates table |
| `weight` | the pair's own weight |
| `objective` | the total for the whole result, the same on every row |

Like every statement, it also runs through `pql_exec('SAMPLE ...')`, which is
how you join the chosen pairs to other tables.

With `trace = 1` the rows are instead what the winning chain did, in order:

| column | meaning |
|---|---|
| `step` | 1, 2, 3, ... in the order the moves were made |
| `sweep` | which sweep the move was part of |
| the two `MATCH` columns | the pair |
| `chosen` | true when the pair was chosen, false when it was let go |
| `objective` | the total after the draw this move belongs to |

One draw can make several moves, because choosing a pair first lets go of the
pairs its two things were in; those moves share one `objective`. Played back
from an empty set, the moves end in exactly the pairs the statement returns
without `trace`.

#### How it searches

`SAMPLE` is a Gibbs sampler with a falling temperature. It keeps one set of
chosen pairs and redraws it one thing at a time: every pair the thing could be
in, and no pair, weighed given all the other pairs as they stand. A second
move completes a whole group at once. Early sweeps are hot and try unlikely
pairs; late sweeps are cold and keep what scores best.

The result is a good set of pairs, not a proven best one. If two runs with
different seeds disagree, raise `sweeps` or `chains`.

### Result columns

| column | meaning |
|---|---|
| `test` | the honest number: scored once, on a later split |
| `pr_auc` | average precision, for classification; NULL for a forecast |
| `baseline` | the number to beat: persistence for a forecast, the positive rate for a classifier |
| `val` | best epoch by the metric; optimistic, for selection only |
| `positives` | explains a NULL metric (AUROC is undefined on one class) |
| `censored` | examples dropped because their label window ran past the data |
| `no_anchor` | examples dropped for a NULL anchor |

---

## Limitations

Honest about what is not there yet, so you can plan around it.

**Language.** Filters compare a column to a literal: no column-to-column
comparisons, arithmetic, `BETWEEN` or `LIKE`. `FOR` takes a bare table name, not
a subquery and not an explicitly schema-qualified one: a bare name resolves the
way SQL resolves it, and genuine ambiguity across schemas is refused, but there
is no syntax for saying which one you meant. Composite foreign keys are not
modelled. Text targets are refused rather than trained as multi-class.

**Attribute prediction has no leakage guarantee.** Every other numeric column on
the row is a feature, including ones that are consequences of the target.
Predicting `line_items.voided` scores a perfect 1.0 because `net_sales = 0`
exactly when voided. A near-perfect attribute score usually means a same-row
tautology; forecasting is the path with the structural guarantee.

**Execution.** `TRAIN` runs during binding on its own connection, so it does not
see uncommitted data. Work is single-threaded and outside the buffer manager, so
`memory_limit` does not apply, and each statement reloads its tables. All three
dissolve together by moving the work into a physical operator with a sink, which
is the main thing left to build. (DuckDB's own `EXPLAIN` cannot be put in front
of a PQL statement at all; its parser rejects it before the extension is
reached. `EXPLAIN MODEL` is a separate thing and is described above.)

**Models** live for the session: not persisted, not transactional.

**`OPTIMIZE`** plans with one model per statement, and its levers are columns of
the entity it plans over. It estimates a plan's value with the same model that
chose it, so there is no `BACKTEST` for a plan yet: replaying a policy against
history needs outcomes for the actions that were not taken, which takes
off-policy evaluation or an experiment. Its solver is exact for whole-number
limits it can tabulate and for small problems; otherwise it reports the bound
alongside the plan rather than claiming the plan is the best.

**`SAMPLE`** searches; it does not prove. It returns no bound, so there is no
way to tell from the result how far it is from the best one. It holds its
tables in memory, and its evidence has to be numbers already: it reads no model
and builds no features. Only pairs can be matched: a thing joins one other
thing, not a set of them.

**Reproducibility is per build.** The same statement on the same data gives the
same model every time within one binary, which is tested. It is not bit-identical
across compilers or optimisation levels: the kernels let the compiler reassociate
float addition, and `-O0` and `-O2` differ around the ninth significant digit.
Nothing is fitted to that precision, but do not diff metrics across builds and
expect zeros.

**Time zones.** `TIMESTAMP WITH TIME ZONE` reads through the session zone, so a
model trained in one session and used in another with a different zone has
shifted anchors.
