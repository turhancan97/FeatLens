# Contributing

**Contributions are welcome — this is an open-source project and we're happy to accept and
support them.** Whether it's a new model adapter, a visualization method, a bug fix, documentation,
or just a question, please jump in. This page mirrors the repository's
[`CONTRIBUTING.md`](https://github.com/turhancan97/FeatLens/blob/main/CONTRIBUTING.md).

## Ways to contribute

- 🐛 **Found a bug or have an idea?** [Open an issue](https://github.com/turhancan97/FeatLens/issues).
  Bug reports, feature requests, and questions are all welcome.
- 🔧 **Want to send a change?** [Fork the repo](https://github.com/turhancan97/FeatLens/fork),
  create a branch, and [open a pull request](https://github.com/turhancan97/FeatLens/pulls).
  Small, focused PRs are easiest to review.
- 💬 **Not sure where to start?** Open an issue describing what you'd like to do and we'll help you
  scope it. Good first contributions include a new entry in the
  [model registry](models.md), a new [visualization method](methods.md), or docs improvements.

For questions and who maintains the project, see [Support & governance](support.md). Everyone
taking part is expected to follow the
[Code of Conduct](https://github.com/turhancan97/FeatLens/blob/main/CODE_OF_CONDUCT.md).

## Development setup

```bash
git clone https://github.com/turhancan97/FeatLens.git
cd FeatLens
pip install -e ".[all]"        # editable install with every backend extra
pip install pytest
pip install -r docs/requirements.txt  # pinned docs dependencies (no package install needed)
```

`docs/requirements.txt` is the single source for the documentation build dependencies (exact pins,
including `pymdown-extensions`). CI installs the same file, so local and CI builds match without
reinstalling `featlens` or PyTorch. Do not install `mkdocs-material` / `mkdocstrings` separately;
bump the pins in `docs/requirements.txt` instead and re-run `mkdocs build --strict`.

## Before you push

- Lint and format with [ruff](https://docs.astral.sh/ruff/): `ruff check --fix . && ruff format .`,
  or `pip install pre-commit && pre-commit install` to run it on every commit. CI checks both.
- Run the test suite: `pytest -q`.
- For documentation changes, install the pinned docs dependencies once with
  `pip install -r docs/requirements.txt`, then build the site strictly: `mkdocs build --strict`.
- New behavior should come with a test; a new model should be verified to **load and forward**
  to a valid `[B, L, D, h, w]` stack (see `tests/test_smoke.py` and `tests/test_demo.py`).
- Keep changes focused and match the surrounding style.

## Releasing (maintainers)

Cutting a release means bumping the version in **four** places, then pushing a `vX.Y.Z` tag (which
triggers `publish.yml` → PyPI):

1. `pyproject.toml` — `version`
2. `featlens/__init__.py` — `__version__`
3. `CITATION.cff` — `version` **and** `date-released` (keeps the "Cite this repository" metadata
   matching the release)
4. `CHANGELOG.md` — promote `[Unreleased]` to a new dated section and update the compare links

Pushing a new GitHub Release also lets Zenodo mint a per-version DOI.

## License

By contributing you agree that your contributions are licensed under the project's
[MIT License](https://github.com/turhancan97/FeatLens/blob/main/LICENSE).
