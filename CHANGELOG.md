# Changelog

All notable changes to **FeatLens** are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `dtype=` (`"float32"` default, `"bfloat16"`, `"float16"`) on `FeatureExtractor`, `FeatureGrid`,
  `grid` / `visualize` / `compare` / `batch`, `video`, `correspond` and `attention`, and `--dtype`
  on the CLI: the forward pass runs under `torch.autocast`, and features come back as float32. On
  an RTX 4090 at 1022 px, DINOv2 ViT-L/14 runs about 4× faster with near-identical maps (mean
  per-patch cosine ≥ 0.9995 to float32). The feature cache keys on the precision
  ([#45](https://github.com/turhancan97/FeatLens/issues/45)).
- A PEP 561 `py.typed` marker, included in the wheel and sdist, so type checkers use FeatLens'
  type hints ([#65](https://github.com/turhancan97/FeatLens/pull/65), thanks
  [@4104182](https://github.com/4104182); closes
  [#60](https://github.com/turhancan97/FeatLens/issues/60)).

### Fixed
- PCA feature-map colors are reproducible across caller RNG seeds, including shared bases and
  foreground refits. The fit uses a private random projection and a fixed sign convention,
  without advancing the caller's RNG. Colors may change once when upgrading from 0.5.x
  ([#66](https://github.com/turhancan97/FeatLens/pull/66), thanks
  [@bhumika-231206](https://github.com/bhumika-231206); closes
  [#58](https://github.com/turhancan97/FeatLens/issues/58)).

## [0.5.0] - 2026-12-18

### Added
- A test that the version agrees across `pyproject.toml`, `featlens.__version__` and
  `CITATION.cff`, and that `CHANGELOG.md` has a section for it
  ([#52](https://github.com/turhancan97/FeatLens/pull/52), thanks
  [@flaviomartil](https://github.com/flaviomartil); closes
  [#47](https://github.com/turhancan97/FeatLens/issues/47)).
- `basis="shared_per_layer"` for `grid` / `compare` / `FeatureGrid` (and `--basis` on the CLI): one
  PCA basis per layer, shared by all models, so colors are comparable across models that share a
  feature space, such as a fine-tuned model and its pretrained base. Models must have the same
  feature dimension; a clear error says so otherwise. Documented with a before/after fine-tuning
  example ([#26](https://github.com/turhancan97/FeatLens/issues/26)).
- Offline CPU tests for the Hugging Face, torch.hub and external-repository adapters
  (`tests/test_adapters.py`); CI now installs the `hf` extra so they run on every job
  ([#39](https://github.com/turhancan97/FeatLens/pull/39), thanks
  [@cloudgpuapp](https://github.com/cloudgpuapp); closes
  [#21](https://github.com/turhancan97/FeatLens/issues/21)).

### Changed
- The documentation build installs pinned versions from `docs/requirements.txt` (without
  FeatLens or PyTorch), so upstream releases can't break `mkdocs build --strict` unannounced
  ([#53](https://github.com/turhancan97/FeatLens/pull/53), thanks
  [@flaviomartil](https://github.com/flaviomartil); closes
  [#50](https://github.com/turhancan97/FeatLens/issues/50)).
- Every `zip()` call now states its length expectation (`strict=True`, or `strict=False` with a
  reason) and ruff's `B905` check is enabled
  ([#54](https://github.com/turhancan97/FeatLens/pull/54), thanks
  [@andrewcb22](https://github.com/andrewcb22); closes
  [#51](https://github.com/turhancan97/FeatLens/issues/51)).
- The codebase is linted and formatted with [ruff](https://docs.astral.sh/ruff/) (configured in
  `pyproject.toml`), checked by a new **Lint** CI workflow and an optional pre-commit hook. The
  one-off formatting commit is listed in `.git-blame-ignore-revs`
  ([#40](https://github.com/turhancan97/FeatLens/pull/40); closes
  [#22](https://github.com/turhancan97/FeatLens/issues/22)).

### Fixed
- Grid row labels: labels passed as `(label, spec)` are shown exactly as typed (no more `VGGT L/14`
  → `14`), and models whose short names collide, such as two checkpoints of one timm model, are
  labeled with their full spec so they can be told apart
  ([#43](https://github.com/turhancan97/FeatLens/pull/43), thanks
  [@luxiaoyu070](https://github.com/luxiaoyu070); closes
  [#42](https://github.com/turhancan97/FeatLens/issues/42)).

## [0.4.0] - 2026-11-27

### Added
- **All 13 backbones of the [SpaRRTa](https://github.com/gmum/SpaRRTa) benchmark** can now be loaded
  ([#23](https://github.com/turhancan97/FeatLens/issues/23)):
  - registry entries `dinov2_reg_vits14`, `dinov2_reg_vitb14`, `dinov2_reg_vitl14` (DINOv2 with
    registers) and `clip_base_laion` (CLIP ViT-B/16, LAION-2B); kept out of the live demo;
  - loaders in `examples/backbones/` for VGGT, SPA, CroCo, CroCo v2 and MaskFeat, built on the
    existing adapters, so FeatLens gains no new dependencies (SPA and MaskFeat load into a timm
    ViT-B/16 with a strict key check; MaskFeat needs no OpenMMLab install);
  - `examples/sparrta_gallery.py`: the 13 backbones on SpaRRTa's Bridge and City scenes, with the two
    scenes in `examples/images/`;
  - a "Backbones from the SpaRRTa benchmark" section in the model-sources docs.
- An input/output example in the `visualize` docstring, shown in the API reference
  ([#33](https://github.com/turhancan97/FeatLens/pull/33), thanks
  [@Kreyanxh](https://github.com/Kreyanxh); part of
  [#29](https://github.com/turhancan97/FeatLens/issues/29)).
- `.github/CODEOWNERS`, so every pull request requests a review from the maintainer.

### Changed
- **Python 3.10 or newer is now required** (`requires-python = ">=3.10"`, previously `>=3.8`).
  Python 3.8 and 3.9 are end-of-life, recent PyTorch releases need 3.10+, and the old claim was
  never tested. CI now runs the test suite on Python 3.10–3.14 on Linux and on Python 3.12 on
  macOS and Windows ([#36](https://github.com/turhancan97/FeatLens/pull/36); closes
  [#20](https://github.com/turhancan97/FeatLens/issues/20)).
- Packaging uses an SPDX license expression (`license = "MIT"`, `license-files`) and requires
  `setuptools>=77`, removing the license deprecation warnings from the build
  ([#31](https://github.com/turhancan97/FeatLens/pull/31), thanks
  [@bitzin-dev](https://github.com/bitzin-dev); closes
  [#19](https://github.com/turhancan97/FeatLens/issues/19)).
- The six-backbone comparison in the README and docs now describes DINO accurately: only DINOv3
  carves the scene into smooth regions, while DINO keeps some coherent regions with more
  fine-grained variation ([#35](https://github.com/turhancan97/FeatLens/pull/35), thanks
  [@kalidatuna](https://github.com/kalidatuna); closes
  [#18](https://github.com/turhancan97/FeatLens/issues/18)).

## [0.3.3] - 2026-11-26

### Added
- `CITATION.cff` (enables GitHub's "Cite this repository" button) and a Citation section with
  BibTeX in the README and docs, with the Zenodo DOI `10.5281/zenodo.21082488` and a DOI badge.
- A 3-minute narrated **video explainer** (Manim + Kokoro-82M, subtitled), embedded on the docs
  home page and linked from the README. Its source and render pipeline live in `video/`.
- `SUPPORT.md` (where to get help, what to expect, how to report security issues) and
  `GOVERNANCE.md` (maintainers, decision-making, releases, becoming a maintainer), plus a
  *Support & governance* docs page.
- Issue forms (bug report, model/source support, feature request, question) and a
  Contributor Covenant 2.1 `CODE_OF_CONDUCT.md`.
- A GitHub social-preview image (`assets/social_preview.png`) and the script that generates it.

### Changed
- The README and docs now describe MAE's last layer in the six-backbone comparison accurately:
  broad vertical color bands that follow horizontal position, not "low-frequency" scene content.
- The author's surname is spelled "Kargin" consistently in the package metadata, `LICENSE`,
  `CITATION.cff` and the docs.
- The `featlens` module docstring describes the current feature set (video, attention, saliency,
  batch montage).
- The demo requires `featlens>=0.3.2`, since it offers the `saliency` method.

### Fixed
- The changelog cited the version DOI instead of the Zenodo concept DOI.
- The contributing guide pointed to the wrong file for `test_depth_for_every_registry_model`
  (it lives in `tests/test_demo.py`).

## [0.3.2] - 2026-06-30

### Added
- `examples/vjepa_video.py` now also writes `vjepa_video_compare.gif` — the input clip side by side
  with its V-JEPA feature map — added to the README and docs gallery.
- `examples/quickstart.py` likewise writes `video_filmstrip_compare.gif` — the DINOv2 `video(...)`
  clip beside its per-frame feature map — added to the README and docs gallery.
- **Contributing** section in the README, a new `docs/contributing.md` page (wired into the nav),
  and a root `CONTRIBUTING.md` contributor guide — inviting issues and pull requests.

### Changed
- Gallery `compare` and ResNet-50 figures are laid out horizontally (a 1×3 model row and a 2×3
  source/feature grid) so they read at full width instead of as tall portrait strips.

### Fixed
- The `featlens[all]` extra now includes the `video` dependencies (`imageio`, `imageio-ffmpeg`), so
  `pip install "featlens[all]"` can read video files for `featlens.video`. Documented the `[video]`
  extra in the installation table.

## [0.3.1] - 2026-06-30

### Added
- **V-JEPA video example** — `examples/vjepa_video.py` runs the temporal V-JEPA 2.1 path end-to-end
  on a real bundled clip (`examples/videos/cockatoo.mp4`), producing the new `vjepa_video.png`
  filmstrip / GIF in the README gallery.

### Changed
- `featlens.video(..., method="pca")` now fits **one PCA basis shared across all frames** by default
  (`share_pca=True`) so colors stay consistent over time and motion is readable; pass
  `share_pca=False` for the previous independent per-frame basis.

## [0.3.0] - 2026-06-29

### Added
- **Multi-frame video** — new top-level `featlens.video(model, src, ...)` and `--mode video`: render
  per-frame feature maps over a clip as a **filmstrip** (frames × layers) plus an animated **GIF**.
  `src` is a video file (needs the new `featlens[video]` extra) or a directory / glob / list of
  frames. Temporal models (V-JEPA) feed the clip once and split the spatiotemporal tokens into
  per-time-step grids (`tokens_to_spatiotemporal`); any 2D model runs per-frame.
- **Attention-rollout** — new `featlens.attention(model, image, ...)` and `--mode attention`:
  Abnar–Zuidema rollout of a timm ViT's self-attention into a `[0, 1]` "where is [CLS] looking"
  heatmap (with overlay). Bounded to timm ViT-family models.
- **More models** in the registry: `eva02_small/base/large_patch14`, `samvit_base`,
  `beit_base_patch16`.
- **Batch montage** — `batch(..., montage="sheet.png")` tiles the per-image outputs into one contact
  sheet. **Raw feature export** — `return_data=True, include_features=True` adds the raw
  `[R, B, L, D, h, w]` feature stack to the result dict.

## [0.2.6] - 2026-06-29

### Added
- **`saliency` method** — a per-patch L2-norm "where the model fires" heatmap (normalized to
  [0, 1]), available everywhere `method=` is (`--method saliency` on the CLI, and in the demo). Gets
  a [0, 1] colorbar like the other scalar views.
- **`return_data=True`** on `visualize` / `compare` / `grid` / `correspond` — returns a dict with the
  rendered RGB `tiles` **and the underlying scalar field** (`scalars`: cosine similarity / saliency
  magnitudes; `None` for pca / kmeans / foreground), plus labels and the `path` / `fig`. Use FeatLens
  output in a notebook or pipeline without re-reading PNGs. Existing calls are unchanged.
- **Correspondence: multi-seed + mutual-NN.** `correspond(seed=...)` now accepts a **list** of seeds
  (each gets its own color); `mutual=True` (CLI `--mutual`) keeps only **cycle-consistent** matches —
  a match in B whose own nearest neighbour back in A is the seed — filtering out spurious matches.

## [0.2.5] - 2026-06-29

### Added
- **Batch / directory mode** — new top-level `featlens.batch(models, images, out_dir, ...)` and a
  `--out-dir` CLI flag: render **one figure per image** over a directory, glob, or list. The grid is
  built once (weights load a single time, reused across images), and the opt-in feature cache still
  applies. Works for `grid` / `visualize` / `compare` modes.
- **Readable scales** for the methods whose colors carry meaning: `cosine` heatmaps now get a shared
  **[-1, 1] colorbar** (also in `correspond()`'s similarity panel), and `kmeans` gets a
  **cluster-color legend**. PCA keeps no colorbar (its RGB axes are arbitrary).
- README/docs gallery: a **backbone comparison** panel — six ViT-B/16 models (DINO, DINOv3, MAE,
  SigLIP, supervised, Perception Encoder) rendered on the same image (`market.jpg`) at 1024px,
  last-layer PCA maps on a 64×64 grid, so the differences are purely the training objective.
  Reproducible via `examples/quickstart.py`.

## [0.2.4] - 2026-06-29

### Changed
- Refreshed the README/docs showcase: the per-image hero rows are now rendered with a *patch-8*
  backbone (`vit_small_patch8_224.dino`) at 768 px — a fine 96×96 feature grid that resolves thin
  structures (whiskers, feather barbs, individual fruit). New high-res CC-licensed example images
  (peacock, cat, market) with attribution in `examples/images/CREDITS.md`.
- The `correspond()` showcase now matches two *related* images — a real cat's eye to a watercolor
  cat (photo→illustration) — instead of the unrelated cat/coffee pair.

## [0.2.3] - 2026-06-29

### Changed
- `correspond()` is now a **three-panel** view: source (seed), the **original** target image
  with the matches circled and arrows landing on them, and a separate cosine-similarity heatmap
  with the same matches circled. Each match has its own color, shared between the target and
  heatmap panels so they line up at a glance.

## [0.2.2] - 2026-06-29

### Added
- `correspond()` now draws **arrows from the seed to each top-k match** across the two panels
  (the best match is drawn boldest). Toggle with `arrows=False`.

### Changed
- Demo: the seed is now set by **clicking the image** (both tabs) instead of typing x/y
  numbers; the Correspondence tab re-runs the match automatically on click.

## [0.2.1] - 2026-06-28

### Added
- Feature cache is now bounded (default **2 GiB**, LRU eviction); override with
  `$FEATLENS_CACHE_MAX_BYTES` (`0` = unlimited).
- Demo smoke test (`tests/test_demo.py`) so CI catches a broken `demo/app.py`.

### Changed
- Demo: serialize requests with a queue; show only the controls each method uses (k for
  k-means, seed for cosine); render once per image click; dog/cat correspondence example pairs.

## [0.2.0] - 2026-06-26

Beyond PCA, now interactive — four new ways to look at the same `[B, L, D, h, w]` feature
stack, an opt-in feature cache, and a hosted demo.

### Added
- **Visualization methods** (`method=` on `grid` / `visualize` / `compare`, `--method` on the
  CLI): `cosine` (cosine similarity to a seed patch), `kmeans` (self-contained k-means
  segmentation, no sklearn/scipy), and `foreground` (fg/bg mask from the first robust-PCA
  component). `pca` remains the default and is byte-identical to v0.1.
- **Cross-image correspondence** — new top-level `featlens.correspond(...)` (and
  `--mode correspond` / `--image-b`): seed a patch in image A and find the top-`k` matching
  patches in image B, rendered side by side.
- **Feature caching** — opt-in `cache=True` (`--cache`) caches extracted features on disk,
  keyed on image *content* + model + size + layers. Cache dir is `$FEATLENS_CACHE_DIR` else
  `~/.cache/featlens`.
- **Interactive demo** in [`demo/`](demo/) — a Gradio app (click-to-seed in cosine mode, a
  correspondence tab) deployed as a [🤗 HuggingFace Space](https://huggingface.co/spaces/turhancan97/FeatLens-demo).
- New CLI flags: `--method`, `--seed X Y`, `--k`, `--colormap`, `--cache`.
- Docs: a [Visualization methods](https://turhancan97.github.io/FeatLens/methods/) page; a
  `demo` extra (`pip install "featlens[demo]"`).

### Changed
- Non-PCA methods colorize on the native patch grid then interpolate to RGB (cheaper and
  crisper than clustering full-resolution pixels). The PCA path is unchanged.

## [0.1.0] - 2026-06-26

### Added
- Initial release: model-agnostic dense feature-map visualization as a **model × layer** grid,
  colored by robust **PCA → RGB**.
- `FeatureExtractor.forward() → [B, L, D, h, w]` — the single contract the visualization layer
  consumes — over an adapter layer spanning timm, HuggingFace `transformers`, `torch.hub`,
  external repos, and custom `nn.Module`s.
- Public API (`grid` / `visualize` / `compare`), a `featlens` CLI, a friendly model registry,
  and MkDocs documentation.

[Unreleased]: https://github.com/turhancan97/FeatLens/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/turhancan97/FeatLens/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/turhancan97/FeatLens/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/turhancan97/FeatLens/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/turhancan97/FeatLens/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/turhancan97/FeatLens/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/turhancan97/FeatLens/compare/v0.2.6...v0.3.0
[0.2.6]: https://github.com/turhancan97/FeatLens/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/turhancan97/FeatLens/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/turhancan97/FeatLens/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/turhancan97/FeatLens/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/turhancan97/FeatLens/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/turhancan97/FeatLens/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/turhancan97/FeatLens/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/turhancan97/FeatLens/releases/tag/v0.1.0
