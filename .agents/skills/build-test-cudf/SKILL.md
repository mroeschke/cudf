---
name: build-test-cudf
description: Builds and tests the cuDF components libcudf, pylibcudf, cudf (including cudf.pandas), cudf_polars, dask_cudf, libcudf_streaming, and cudf_streaming in a cuDF devcontainer or a local conda environment. Use when you need to build or rebuild cuDF, run its C++ or Python tests or benchmarks, choose a GPU, or set up the development environment that another cuDF skill needs. Not for the Java bindings (use build-test-cudf-java), A/B benchmark comparisons (use perf-compare-cudf), or running a CI job in its container (use reproduce-ci).
---

# Build and test cuDF

Other cuDF skills name the components that they need and point here for the environment. Run all commands from the root of the cuDF checkout.

## 1. Detect the environment

Check these in order and use the first one that matches:

1. **Devcontainer.** `whoami` prints `coder` and `command -v build-cudf-cpp` finds the script. This covers both the `cuda*-conda` and the `cuda*-pip` devcontainers in `.devcontainer/`. Check this first, because conda devcontainers also set `CONDA_PREFIX`.
2. **Local conda environment.** `CONDA_PREFIX` is set and the environment has the cuDF build dependencies.
3. **Neither.** Ask the user for an environment. If the user asks you to create one, create a conda environment from the newest file in `conda/environments/` that matches the CUDA major version and CPU architecture of the machine, then use it as a local conda environment:

   ```bash
   conda env create -n cudf-dev -f conda/environments/all_cuda-<CUDA major><CUDA minor>_arch-<arch>.yaml
   conda activate cudf-dev
   ```

Rules for each environment:

- In a devcontainer, use only the `build-*`, `test-*`, `configure-*`, `clean-*`, and `rapids-*` scripts on `PATH`. Do not run `build.sh` or install the cuDF packages yourself. The scripts build the checkout at `~/cudf`, not another worktree.
- In a local conda environment, build with `./build.sh <targets> --pydevelop`. `build.sh` installs the C++ libraries into `$CONDA_PREFIX` and the Python packages in editable mode. Run `./build.sh -h` for all targets and options.

## 2. Build the components in dependency order

Build a component only after the components that it depends on. Read the reference file of each component that you build or test:

| Component | Depends on | Reference |
|---|---|---|
| libcudf (C++, `cpp/`) | | [references/libcudf.md](references/libcudf.md) |
| pylibcudf | libcudf | [references/pylibcudf.md](references/pylibcudf.md) |
| cudf and cudf.pandas | pylibcudf | [references/cudf.md](references/cudf.md) |
| dask_cudf | cudf | [references/dask_cudf.md](references/dask_cudf.md) |
| libcudf_streaming and cudf_streaming | libcudf, pylibcudf | [references/cudf_streaming.md](references/cudf_streaming.md) |
| cudf_polars | pylibcudf, cudf_streaming | [references/cudf_polars.md](references/cudf_polars.md) |

Python files of an editable install take effect without a rebuild. Rebuild after you change C++, CUDA, CMake, or Cython (`.pyx`, `.pxd`) files, and rebuild every component that depends on the changed one.

## 3. Choose a GPU

Before each test or benchmark run, run `nvidia-smi` and pick an idle GPU. Other people can share the machine.

- Run each process on one GPU with `CUDA_VISIBLE_DEVICES=<index>`. Put concurrent jobs on different GPUs.
- If the GPU is no longer idle when you start the next run, pick another one, wait, or ask the user.
- Never stop or disturb processes that you did not start.

## 4. GitHub CLI

Never run `gh auth login` or `gh auth token` yourself. If a `gh` command fails because authentication is missing, ask the user to run `gh auth login`. Bundled scripts, such as `reproduce-ci/scripts/run.sh`, can use `gh auth token` internally.

## 5. Fix build errors

In a devcontainer:

1. Clean and rebuild. `clean-cudf` cleans everything, and the `clean-<component>-cpp` and `clean-<component>-python` scripts clean one component.
2. If CMake reports a package or version mismatch, update the environment with `rapids-make-${PYTHON_PACKAGE_MANAGER}-env`. If the error stays, run it again with `--force`.
3. Run `clean-cudf` after you update the environment, then rebuild.

In a local conda environment:

1. Run `./build.sh clean`, then rebuild.
2. If CMake reports a package or version mismatch, update the environment from the same `conda/environments/` file (`conda env update -n <name> -f <file> --prune`), then run `./build.sh clean` and rebuild.
