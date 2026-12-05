# libcudf_streaming and cudf_streaming

libcudf_streaming is the C++ library in `cpp/libcudf_streaming/`. cudf_streaming is its Python package in `python/cudf_streaming/`. Both use rapidsmpf, which comes from the environment. Build libcudf and pylibcudf first ([libcudf.md](libcudf.md), [pylibcudf.md](pylibcudf.md)).

## Build

Devcontainer:

```bash
build-cudf_streaming-cpp             # libcudf_streaming
build-libcudf_streaming-python       # the libcudf_streaming Python wheel
build-cudf-streaming-python          # cudf_streaming
```

Local conda environment. Add `tests` to build the C++ tests:

```bash
./build.sh libcudf_streaming cudf_streaming --pydevelop
./build.sh libcudf_streaming tests
```

The C++ build directory is `cpp/libcudf_streaming/build`.

## C++ tests

Test sources are in `cpp/libcudf_streaming/tests/`. The test binaries are in `cpp/libcudf_streaming/build/latest/gtests/` (devcontainer) or `cpp/libcudf_streaming/build/gtests/` (local conda environment).

```bash
test-cudf_streaming-cpp              # devcontainer
ci/run_cudf_streaming_ctests.sh      # local conda environment
```

## Python tests

Tests are in `python/cudf_streaming/cudf_streaming/tests/`. No devcontainer test script exists for cudf_streaming. CI runs the tests under `mpirun` with 1, 2, and 5 ranks:

```bash
ci/run_cudf_streaming_pytests.sh                                # all tests, as CI runs them
pytest python/cudf_streaming/cudf_streaming/tests/test_<name>.py  # one test file, one rank
```
