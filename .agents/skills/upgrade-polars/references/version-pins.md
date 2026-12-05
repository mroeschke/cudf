# Step 2 detail: bumping the pins and building the environment

## Where the range lives

All the places that carry the range (edit the exact same string everywhere):

| File | What |
| --- | --- |
| `dependencies.yaml` | `run_cudf_polars` list: `polars>=X,<Y` |
| `dependencies.yaml` | `test_cudf_polars_compat`: the `polars_compat_version` list under `files:` and the matching `polars==X.*` entries under `dependencies:` (one block per supported minor, plus the fallback entry). CI scripts read this matrix, so they usually do not need edits |
| `python/cudf_polars/pyproject.toml` | **generated** from `dependencies.yaml` by `rapids-dependency-file-generator` (the list carries a "generated" marker); do not hand-edit, confirm it changed after the generator run |
| `conda/recipes/cudf-polars/recipe.yaml` | `polars >=X,<Y` |
| `.pre-commit-config.yaml` | mypy hook `additional_dependencies` |
| `conda/environments/all_cuda-*_arch-*.yaml` | **generated** by the same hook; run `pre-commit run --all-files rapids-dependency-file-generator` rather than hand-editing |
| `python/cudf_polars/cudf_polars/utils/versions.py` | `POLARS_LOWER_BOUND` only if the minimum moves |

## Which range to choose

Default for a new minor: **raise the upper bound only** (`>=2.0,<2.1` becomes `>=2.0,<2.2`) and append the new
minor to the `test_cudf_polars_compat` matrix (`["2.0", "2.1"]`, plus a `polars==2.1.*` block next to the existing one).
Do not drop the previous minor in the same PR. Policy for the lower bound: support roughly the last 5 or 6 minor
versions, but cloud defaults (Colab, AzureML, Kaggle) can justify a lower minimum. Confirm the intended range with the
user before editing, and ask before raising the minimum. When the upgrade adds support for a new **major** Polars version (for
example 2.0), the lower bound moves too: raise it to the first minor of that major, update `POLARS_LOWER_BOUND`, and remove the
guards, code and tests that only supported the older major.

## Regenerate the generated files

Regenerate the generated files (the conda environment files and the `pyproject.toml` dependency list) with the env's own `pre-commit` (it is usually not on `PATH`):
`export PATH=<env>/bin:$PATH; pre-commit run --all-files rapids-dependency-file-generator`. The first run "fails" because it
modified files; that is expected. Run it again to confirm it is clean. It needs network access to initialise the hooks.
When the minimum moves, delete every guard for versions below it (and the code, tests, `request`
fixtures and xfail conditions that only existed for them).

Do **not** reintroduce `POLARS_VERSION_LT_*` flags speculatively. Add one to `versions.py` only
when the code must behave differently on two supported versions, and delete it when the lower
bound passes it. Parenthesize conditional expressions (`x == (A if cond else B)`); an unparenthesized
one was a real bug in an earlier upgrade.

## Remove run-list entries for dropped versions

PR CI selects upstream tests from `ci/cudf_polars/gpu_test_run_list.json`, which has one entry per supported Polars version
(`<version>|spmd|default`). Regenerating the list keeps entries for old versions, so when the lower bound moves, remove the entries
below it in the same PR. After the `pyproject.toml` regeneration above, run from the repo root:

```bash
python .agents/skills/update-cudf-polars-polars-tests-selection/scripts/prune-run-list.py
```

The script reads the minimum supported version from the `polars` requirement in
`python/cudf_polars/pyproject.toml`, prints each entry it removes, and rewrites
the list in place. Check that `git diff ci/cudf_polars/gpu_test_run_list.json`
only removes entries for versions below the new minimum.

The newest supported version also needs an entry, or PR CI fails before running any tests. Generate it with the
`update-cudf-polars-polars-tests-selection` skill once the upstream suite passes (Step 5).

## Build the environment the way CI does

Do this right after the pin and the generator run, so the environment matches what CI will use.

In a cuDF devcontainer, the scripts build the checkout at `~/cudf`, so do not create a second environment:

1. Edit the polars pin in `dependencies.yaml` and run `rapids-dependency-file-generator`, as in steps 1 and 2 below.
2. Run `rapids-make-${PYTHON_PACKAGE_MANAGER}-env` to update the environment from `dependencies.yaml`.
3. If the new polars release is not on conda-forge yet, `pip install polars==X.Y.Z` and run `pip check`.
4. Run `build-cudf-polars-python`, and confirm `python -c "import polars, cudf_polars; print(polars.__version__)"`.

In a local conda environment:

1. Edit the polars pin in `dependencies.yaml` (the `run_cudf_polars` list and the `test_cudf_polars_compat` matrix, see the table).
2. Run `rapids-dependency-file-generator` (the pre-commit hook above) so the generated files pick up the change.
3. Create an environment from `dependencies.yaml` or from a generated file. CI builds it with
   `rapids-dependency-file-generator --output conda --file-key <key> --matrix "cuda=<ver>;arch=<arch>;py=<ver>;dependencies=<latest|oldest>"`
   followed by `mamba env create -f` (`ci/test_python_common.sh`); the cudf-polars job uses the keys `test_python_other`,
   `test_cudf_polars_compat`, and `test_cudf_polars_quent` (`ci/test_python_cudf_polars.sh`, which also reads the polars version from the matrix). For a local
   environment, `conda env create -n <name> -f conda/environments/all_cuda-<ver>_arch-<arch>.yaml` is the same set of packages.
   If the new polars release is not on conda-forge yet, `pip install polars==X.Y.Z` into the environment and run `pip check`.
4. Build cudf-polars into it as the `build-test-cudf` skill says (`references/cudf_polars.md`). Nightly packages of libcudf, pylibcudf,
   and cudf_streaming are enough unless you are changing C++ or Cython. Confirm `python -c "import polars, cudf_polars; print(polars.__version__)"`.

To reproduce a failing CI job in its own container instead, use the `reproduce-ci` skill.
