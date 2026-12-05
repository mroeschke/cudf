# dask_cudf

The Dask integration in `python/dask_cudf/`. It is pure Python. Build cudf first ([cudf.md](cudf.md)).

## Build

```bash
build-dask-cudf-python               # devcontainer
./build.sh dask_cudf --pydevelop     # local conda environment
```

## Tests

Tests are in `python/dask_cudf/dask_cudf/tests/` and `python/dask_cudf/dask_cudf/io/tests/`.

```bash
test-dask-cudf-python                                    # devcontainer, all tests
ci/run_dask_cudf_pytests.sh                              # local conda environment, all tests
pytest python/dask_cudf/dask_cudf/tests/test_<name>.py   # one test file
```
