# cudf_polars

The Polars GPU engine in `python/cudf_polars/`. It is pure Python and depends on pylibcudf, cudf_streaming, and rapidsmpf. Build pylibcudf and cudf_streaming first ([pylibcudf.md](pylibcudf.md), [cudf_streaming.md](cudf_streaming.md)), unless the environment already has their nightly packages. An environment created from the `test_python_other` file key of `dependencies.yaml`, as CI does, has them.

## Build

```bash
build-cudf-polars-python               # devcontainer
./build.sh cudf_polars --pydevelop     # local conda environment
```

Check the installed Polars version: `python -c "import polars; print(polars.__version__)"`. It must be in the range of the `polars` requirement in `python/cudf_polars/pyproject.toml`.

## Tests

Tests are in `python/cudf_polars/tests/` and its subdirectories.

```bash
test-cudf-polars-python                                    # devcontainer, all tests
ci/run_cudf_polars_pytests.sh                              # local conda environment, all tests
pytest python/cudf_polars/tests/<subdirectory>/test_<name>.py
```

- `ci/run_cudf_polars_pytests.sh` passes its arguments to pytest, so you can add options such as `-x` or `--numprocesses=4`.
- The tests run with `filterwarnings = error` and `xfail_strict = true`.
- The streaming engine stops with `No GPUs found on current NUMA node N` when the process runs on CPUs of a different NUMA node than its GPU. Find the NUMA node of the GPU with `nvidia-smi topo -m`, then run under `numactl --cpunodebind=<node> --membind=<node>`.
