# Contributing to FeatLens

**Contributions are welcome — this is an open-source project and we're happy to accept and support
them.** Whether it's a new model adapter, a visualization method, a bug fix, documentation, or just
a question, please jump in. Thank you for helping make FeatLens better! 🎉

## Ways to contribute

- 🐛 **Found a bug or have an idea?** [Open an issue](https://github.com/turhancan97/FeatLens/issues).
  Bug reports, feature requests, and questions are all welcome — include the model spec, a minimal
  snippet, and the full traceback where relevant.
- 🔧 **Want to send a change?** [Fork the repo](https://github.com/turhancan97/FeatLens/fork),
  create a branch, and [open a pull request](https://github.com/turhancan97/FeatLens/pulls).
  Small, focused PRs are easiest to review.
- 💬 **Not sure where to start?** Open an issue describing what you'd like to do and we'll help you
  scope it. Good first contributions include a new entry in the model registry
  (`featlens/registry.py`), a new visualization method (`featlens/methods.py`), or docs improvements.

For questions and support, see [SUPPORT.md](SUPPORT.md). For who maintains the project and how
decisions are made, see [GOVERNANCE.md](GOVERNANCE.md).

Everyone taking part in FeatLens is expected to follow our
[Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

```bash
git clone https://github.com/turhancan97/FeatLens.git
cd FeatLens
pip install -e ".[all]"        # editable install with every backend extra
pip install pytest
pip install -r docs/requirements.txt  # pinned docs dependencies (no package install needed)
```

`docs/requirements.txt` is the single source for the documentation build dependencies (exact pins,
including `pymdown-extensions`). CI installs the same file (`.github/workflows/docs.yml`), so local
and CI builds match without reinstalling `featlens` or PyTorch. Do not install `mkdocs-material` /
`mkdocstrings` separately; bump the pins in `docs/requirements.txt` instead and re-run
`mkdocs build --strict`.

Install PyTorch for your platform first (https://pytorch.org).

## Making a change

1. Create a branch off `main`: `git checkout -b my-change`.
2. Make your change, keeping it focused and matching the surrounding style.
3. Add or update tests for new behavior.
4. Run the checks below.
5. Commit, push your branch, and open a pull request describing the change and why.

## Before you push

- **Style:** the code is linted and formatted with [ruff](https://docs.astral.sh/ruff/) (configured in
  `pyproject.toml`, checked in CI). Run `ruff check --fix . && ruff format .`, or install the hook
  once with `pip install pre-commit && pre-commit install` so it runs on every commit.
- **Tests:** `pytest -q` (the suite uses small models with `pretrained=False`, so it runs on CPU
  without network).
- **Docs:** for documentation changes, install the pinned docs dependencies once with
  `pip install -r docs/requirements.txt`, then build the site strictly: `mkdocs build --strict`.
- **New behavior** should come with a test.
- **A new model** should be verified to **load and forward** to a valid `[B, L, D, h, w]` stack —
  see `tests/test_smoke.py`, and `test_depth_for_every_registry_model` in `tests/test_demo.py`,
  which already iterates the registry.

## Reporting a bug

Please include:

- the FeatLens version (`python -c "import featlens; print(featlens.__version__)"`),
- the model spec and the call you made,
- a minimal reproducible snippet, and
- the full traceback.

## Releasing (maintainers)

Cutting a release means bumping the version in **four** places, then pushing a `vX.Y.Z` tag (which
triggers `.github/workflows/publish.yml` → PyPI):

1. `pyproject.toml` — `version`
2. `featlens/__init__.py` — `__version__`
3. `CITATION.cff` — `version` **and** `date-released` (keeps the "Cite this repository" metadata
   matching the release)
4. `CHANGELOG.md` — promote `[Unreleased]` to a new dated section and update the compare links

Then `git tag vX.Y.Z && git push origin vX.Y.Z`. Pushing a new GitHub Release also lets Zenodo mint
a per-version DOI.

## License

By contributing you agree that your contributions are licensed under the project's
[MIT License](LICENSE).
