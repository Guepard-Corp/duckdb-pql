PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# Configuration of extension
EXT_NAME=pql
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# Include the Makefile from extension-ci-tools
# Optional: the standalone language tests below need neither it nor the submodules.
-include extension-ci-tools/makefiles/duckdb_extension.Makefile

#### Standalone tests of the language itself (no DuckDB build needed)
# They live with the language, in the pql-core submodule. PQL_CORE_DIR points
# them at another checkout of it.
PQL_CORE_DIR ?= pql-core

test_cpp test_cpp_sanitize test_memory:
	@test -f $(PQL_CORE_DIR)/Makefile || { echo "pql-core not found at $(PQL_CORE_DIR). Run: git submodule update --init pql-core"; exit 1; }
	$(MAKE) -C $(PQL_CORE_DIR) $@

.PHONY: test_cpp test_cpp_sanitize test_memory
