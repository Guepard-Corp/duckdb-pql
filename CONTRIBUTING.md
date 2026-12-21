# Contributing to PQL

Thank you for your interest in contributing! Contributions are very welcome, and first time contributors are too. If something here is unclear, open an issue and ask.

## Contributions we accept

- Bug fixes, in the parser, the models, `OPTIMIZE` or the DuckDB integration
- New features of the language, discussed in an issue first
- Better error messages
- Tests for cases that are not covered yet
- Documentation fixes

## Standard contribution workflow

1. Open an issue describing the bug or the change, or pick an existing one.
2. Fork the duckdb-pql repository.
3. Clone your fork with its submodules: `git clone --recurse-submodules <your fork>`.
4. Create a branch named `{YOUR_USERNAME}/{SHORT_FIX}` (e.g. `jdoe/horizon-parse-error`).
5. Make your changes, with tests (see below), and commit them.
6. Push your branch to your fork.
7. Open a Pull Request against `main`. Its description starts with `Fixes #n`, where `n` is the issue, so the issue is [linked](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue) and closed on merge. Pull requests without an issue take longer to review.
8. Review and respond to feedback from the maintainers.
9. A maintainer merges the contribution.

## Building and testing

The details are in [docs/building.md](docs/building.md). In short:

```bash
GEN=ninja make release    # build/release/duckdb with PQL linked in
make test                 # the SQL tests under test/sql
make test_cpp             # the language tests under test/cpp, no DuckDB build needed
make test_cpp_sanitize    # the fuzzer and the degenerate-data harness under ASan/UBSan
```

`make test_cpp` builds in seconds, so run it often. Run `make test` before you open the PR if your change touches the DuckDB side. CI runs all of these, plus a format check with clang-format 11 (`make format-check`, or `make format` to fix).

## Tests in a pull request

- A bug fix comes with a regression test that fails without the fix and passes with it. Say in the PR how you checked that it fails without the change.
- SQL-level behaviour goes in a SQLLogicTest under `test/sql` (`pql_regress.test` collects past bugs). Behaviour of the language itself goes in the matching program under `test/cpp`.
- A new feature comes with tests for its success paths and its error paths.

## Keep pull requests small

One pull request does one thing. A bug fix does not also reformat the file around it or rename things it does not need to. If you find a second problem along the way, open a second issue. Small pull requests are reviewed and merged faster.

## Commit messages

- Subject line in the imperative mood, without a trailing period, under about 70 characters: "Reject a HORIZON of zero days", not "Fixed horizon bug".
- A body, after a blank line, when the change is not obvious: explain why the change is needed and what it does differently, not a list of the files it touches.
- Look at `git log` for examples.

## A good starting point for contributing to open source projects

- [first-contributions](https://github.com/firstcontributions/first-contributions): a hands-on tutorial that walks you through the contribution workflow on GitHub.
