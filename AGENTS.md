# Working on VdKI

## Scope

- Update your base, check Git status and work on a feature branch. Preserve unrelated edits.
- Keep one goal per pull request. Describe the affected areas and how to verify the result.
- Use uv for dependencies. Commit changes to pyproject.toml and uv.lock together.
- Write identifiers, comments and docstrings in English. Type all functions.
- Aim for about 300 lines per file. Split by responsibility and group related options in typed configs.
- Keep the checks enabled. Handle untyped library values at the boundary without explicit Any.

## Architecture

- data_generation owns simulation, photo generation and SAM quality checks.
- dataset owns storage, metadata, pose labels and robot splits. Access storage through vdki.dataset.
- learning consumes the dataset. Keep it independent of data_generation in both directions.
- Keep each command in its own module under the owning package's `cli/` directory.
  Register its `main` in `[project.scripts]` and keep reusable logic outside `cli/`.
- Keep experiments in notebooks. Record seeds, configuration, coordinate systems and units.
- Use all robots in a viewport run to assign splits before filtering photos. Never split by image.
- Discuss changes to data formats, class IDs or split semantics with the team first.
- Keep local paths, credentials, data, model weights and run logs out of Git.

## Before handoff

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src scripts
uv run lint-imports
```

Review the diff. For pipeline changes report a small example with its config and seed,
or state what remains unverified. Use pull requests with green checks and a second reviewer.
Do not push directly to main or add AI co-authors.
