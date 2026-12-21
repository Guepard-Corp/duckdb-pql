# Tests

`sql/` holds [SQLLogicTests](https://duckdb.org/dev/sqllogictest/intro.html)
that exercise PQL through DuckDB: the parser extension, `pql_exec`,
`pql_models`, error paths, quoting, schema changes and keys, the learners
(`pql_learners.test`) and `SAMPLE` (`pql_sample.test`). Run them with
`make test` after `make`.

The standalone programs that test the language without DuckDB live with it,
under `pql-core/test/cpp`. From this repository, `make test_cpp` runs them, and
`make test_cpp_sanitize` runs the fuzzer and the degenerate-data harness under
sanitizers.
