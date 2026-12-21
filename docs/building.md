# Building and testing

The extension has no dependency beyond DuckDB and the C++17 standard library:
no packages to fetch, no toolchain beyond a C++ compiler, CMake and (optionally)
Ninja.

```bash
git clone --recurse-submodules https://github.com/Guepard-Corp/duckdb-pql
cd duckdb-pql
GEN=ninja make            # build/release/duckdb has PQL linked in
make test                 # the SQL tests under test/sql
```

`--recurse-submodules` is what brings in the three repositories this one builds
on: DuckDB, its extension CI tools, and
[pql-core](https://github.com/Guepard-Corp/pql-core), the language itself. After
a plain `git clone` their folders are empty and nothing builds; fetch them with:

```bash
git submodule update --init --recursive
```

To have every `git clone` and `git pull` on your machine look after submodules
without being asked, set this once:

```bash
git config --global submodule.recurse true
```

The build also produces `build/release/extension/pql/pql.duckdb_extension`,
which any DuckDB of the same version can load:

```sql
LOAD 'build/release/extension/pql/pql.duckdb_extension';
```

The language itself lives in its own repository,
[pql-core](https://github.com/Guepard-Corp/pql-core), pinned here as the
`pql-core` submodule, and is tested without DuckDB. Each file under
[`pql-core/test/cpp`](../pql-core/test/cpp) is a standalone program against
[`pql.hpp`](../pql-core/include/pql/pql.hpp) and the headers it includes:

```bash
make test_cpp             # parse, model, categorical, links, degenerate, fuzz, optimize
make test_cpp_sanitize    # the fuzzer, the degenerate harness, links and optimize under ASan/UBSan
```

| file | what it covers |
|---|---|
| `test_parse.cpp` | grammar: every clause, every error, statements round-trip |
| `test_model.cpp` | end to end on synthetic data, including the leakage canary |
| `test_categorical.cpp` | text columns: vocabularies, unseen categories at prediction time |
| `test_links.cpp` | link tables and windows against a brute-force oracle over random schemas |
| `test_degenerate.cpp` | databases that should not exist: empty, one row, duplicate keys, NaN, infinity, cancellation |
| `test_fuzz.cpp` | mutated statements and garbage, checking that anything accepted round-trips |
| `test_optimize.cpp` | `OPTIMIZE`: grammar, expressions, the solver against brute force and exact programmes, and plans whose best answer is known |
| `test_memory.cpp` | allocation discipline (see below) |

## Working with pql-core

The language (grammar, features, learners, `OPTIMIZE`, the model format) is
developed in [pql-core](https://github.com/Guepard-Corp/pql-core). This
repository holds the DuckDB binding and points at one exact commit of the core,
the *pin*. A change to the core reaches this extension when the pin is moved
here, and not before: nothing that happens in pql-core can change a build of
this repository until it has been taken on purpose and has passed the tests
below.

**Stay in step with this repository.** After pulling, bring the core to the
commit this repository now points at:

```bash
git pull --recurse-submodules     # or plain `git pull` with submodule.recurse set
```

If a build ever says `pql-core not found`, or `git status` shows `pql-core` as
modified when you did not touch it, run `git submodule update --init pql-core`.

**Take a newer core.** From this repository:

```bash
git submodule update --remote pql-core   # fetch pql-core's main and check it out
GEN=ninja make && make test              # rebuild and run the SQL tests
make test_cpp                            # the core's own tests
git add pql-core
git commit -m "pql-core: <what the update brings>"
```

The commit records the new pin; everyone who pulls it gets that core.

**Try a core change before it is committed.** Build against a working copy of
pql-core anywhere on disk, without touching the pin:

```bash
GEN=ninja make EXT_FLAGS="-DPQL_CORE_DIR=$HOME/src/pql-core"
make test_cpp PQL_CORE_DIR=$HOME/src/pql-core
```

Fix the language in pql-core, never in the `pql-core/` folder here: that folder
is a checkout of the other repository, and a change made in it is lost the next
time the pin moves.

PQL was developed inside a fork of DuckDB, where the same headers are compiled
in-tree as part of `core_functions`. That fork, with its own tests and the
history of the language, is the `duckdb-fork` branch of this repository.

`test_memory.cpp` is not part of `make test_cpp`. It counts heap allocations
per training step and currently fails its section A: training still allocates
a handful of vectors per step. That is a performance goal, not a correctness
one, and it is tracked as work in progress.

---
