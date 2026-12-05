# cudf and cudf.pandas

The cudf Python package in `python/cudf/`, which includes cudf.pandas in `python/cudf/cudf/pandas/`. Build pylibcudf first ([pylibcudf.md](pylibcudf.md)).

## Build

cudf is almost all Python. In an editable install, changes to `.py` files take effect without a rebuild.

```bash
build-cudf-python                    # devcontainer
./build.sh cudf --pydevelop          # local conda environment
```

To build libcudf, pylibcudf, and cudf in one command in a local conda environment:

```bash
./build.sh libcudf pylibcudf cudf --pydevelop
```

Make sure that cudf is an editable install from this checkout: `python -c "import cudf; print(cudf.__file__)"` must print a path in the checkout.

## cudf tests

Tests are in `python/cudf/cudf/tests/` and its subdirectories.

```bash
test-cudf-python                                             # devcontainer, all tests
pytest python/cudf/cudf/tests/<subdirectory>/test_<name>.py  # one test file
```

## cudf.pandas tests

Unit tests of cudf.pandas are in `python/cudf/cudf_pandas_tests/`. Run them with the cudf.pandas pytest plugin, as `ci/cudf_pandas_scripts/run_tests.sh` does:

```bash
python -m pytest -p cudf.pandas \
    --config-file=./python/cudf/pyproject.toml \
    --ignore=./python/cudf/cudf_pandas_tests/third_party_integration_tests/ \
    ./python/cudf/cudf_pandas_tests/<test file>
```

The pandas test suite runs under cudf.pandas with `python/cudf/cudf/pandas/scripts/run-pandas-tests.sh`. The `update-pandas-testing` and `debug-cudf-pandas` skills describe how to use it.
