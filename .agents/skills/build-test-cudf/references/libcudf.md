# libcudf

The C++ library in `cpp/`. Every other component depends on it.

## Build

Devcontainer, first build (CMake has not run yet):

```bash
build-cudf-cpp -j0
```

For an incremental build, run `ninja` in `cpp/build/latest`.

`build-cudf-cpp` and `configure-cudf-cpp` accept CMake `-D` options directly. `cpp/CMakeLists.txt` lists the options.

```bash
build-cudf-cpp -j0 -DBUILD_BENCHMARKS=ON
build-cudf-cpp -j0 -DBUILD_BENCHMARKS=ON -DBUILD_TESTS=OFF
configure-cudf-cpp -DBUILD_BENCHMARKS=ON   # configure without building
```

In a devcontainer, build the `libcudf` Python package, which wraps the C++ library, after libcudf and before pylibcudf:

```bash
build-libcudf-python
```

Local conda environment. Add `tests` and `benchmarks` to build them:

```bash
./build.sh libcudf
./build.sh libcudf tests benchmarks
./build.sh libcudf --cmake-args=\"-DCUDF_USE_PER_THREAD_DEFAULT_STREAM=ON\"
```

The build directory is `cpp/build`.

## Tests

Test sources are in `cpp/tests/`. Each suite builds to a binary named `<NAME>_TEST`.

| Environment | Test binaries |
|---|---|
| Devcontainer | `cpp/build/latest/gtests/` |
| Local conda environment | `cpp/build/gtests/` |

```bash
# Devcontainer
test-cudf-cpp -j10                 # all tests, 10 parallel jobs
test-cudf-cpp -R <NAME>_TEST       # one test suite

# Local conda environment
ctest --test-dir cpp/build --output-on-failure -R <NAME>_TEST

# Either environment: run tests that match <pattern> from one binary
<test binary directory>/<NAME>_TEST --gtest_filter="<pattern>"
```

## Benchmarks

Benchmark sources are in `cpp/benchmarks/`. The benchmarks use NVBench and build to binaries named `<NAME>_NVBENCH`, in `cpp/build/latest/benchmarks/` (devcontainer) or `cpp/build/benchmarks/` (local conda environment).

```bash
<benchmark binary> --list          # benchmarks and their axes
<benchmark binary> --help-axes
CUDA_VISIBLE_DEVICES=<index> <benchmark binary> -d 0 -b <benchmark name> -a <axis>=<value>
```

To compare a branch with `main`, use the `perf-compare-cudf` skill.
