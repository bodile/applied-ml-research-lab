# Contributing

1. Install Python 3.12 and uv 0.9.26, then run `uv sync --locked --no-editable`.
2. Run `make check` and `make demo`. Reinstall the project with `uv sync --locked --no-editable --reinstall-package applied-ml-research-lab` after source edits.
3. For protocol changes, describe the new estimand or control and freeze the update before evaluating study seeds. Record new settings and rerun whichever results the change affects.
4. Keep new fixtures original and synthetic. Submit generated run details through reviewed evidence in `docs/`. Raw runs, environments, credentials and local caches belong outside Git.

The root licence is proposed for owner approval before any public release.
