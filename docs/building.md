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

To try a change to the language before it is committed in pql-core, build
against another checkout of it:

```bash
GEN=ninja make EXT_FLAGS="-DPQL_CORE_DIR=$HOME/src/pql-core"
make test_cpp PQL_CORE_DIR=$HOME/src/pql-core
```

To take a newer pql-core, move the submodule and commit the new pin:

```bash
git submodule update --remote pql-core
git add pql-core
```

PQL was developed inside a fork of DuckDB, where the same headers are compiled
in-tree as part of `core_functions`. That fork, with its own tests and the
history of the language, is the `duckdb-fork` branch of this repository.

`test_memory.cpp` is not part of `make test_cpp`. It counts heap allocations
per training step and currently fails its section A: training still allocates
a handful of vectors per step. That is a performance goal, not a correctness
one, and it is tracked as work in progress.

---
