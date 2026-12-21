cmake_minimum_required(VERSION 3.5)

set(TARGET_NAME pql)

set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME})

set(CMAKE_CXX_STANDARD
    "17"
    CACHE STRING "C++ standard to enforce")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The language lives in its own repository, pql-core, pinned here as a
# submodule. To build against another checkout of it (to try a change to the
# core before it is committed there), pass -DPQL_CORE_DIR=/path/to/pql-core, or
# with make: EXT_FLAGS="-DPQL_CORE_DIR=/path/to/pql-core".
set(PQL_CORE_DIR
    "${CMAKE_CURRENT_LIST_DIR}/pql-core"
    CACHE PATH "The pql-core checkout to build against")
if(NOT EXISTS "${PQL_CORE_DIR}/include/pql/pql.hpp")
  message(
    FATAL_ERROR
      "pql-core not found at ${PQL_CORE_DIR}. Run: git submodule update --init pql-core"
  )
endif()

include_directories(src/include "${PQL_CORE_DIR}/include")

# pql/pql.hpp includes the language in parts (grammar, data, features, the
# learners, training, prediction, optimisation), all header-only with no
# dependency beyond the C++17 standard library. The binding in pql_extension.cpp
# is the only file that includes it together with DuckDB.
set(EXTENSION_SOURCES src/pql_extension.cpp)

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
