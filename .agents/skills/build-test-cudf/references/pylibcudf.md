# pylibcudf

The Cython bindings to libcudf in `python/pylibcudf/`. Build libcudf first ([libcudf.md](libcudf.md)).

## Build

Rebuild after you change a `.pyx` or `.pxd` file, or after you rebuild libcudf.

```bash
build-pylibcudf-python               # devcontainer
./build.sh pylibcudf --pydevelop     # local conda environment
```

## Tests

Tests are in `python/pylibcudf/tests/` and its subdirectories.

```bash
pytest python/pylibcudf/tests/<subdirectory>/test_<name>.py
pytest python/pylibcudf/tests
```
