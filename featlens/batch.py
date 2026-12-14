"""Batch / directory mode — render one figure per image to an output directory.

The single-image path already does all the work; batch is "build the grid **once** (so model
weights load once) and render each image to its own file." Point it at a directory, a glob, or a
list of paths. The opt-in feature cache (``cache=True``) still applies, so re-runs are fast.
"""

from __future__ import annotations

import glob as _glob
from collections.abc import Sequence
from pathlib import Path

from .grid import FeatureGrid

PathLike = str | Path

# Image extensions we expand a directory / glob to (case-insensitive).
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
_GLOB_CHARS = ("*", "?", "[")


def _expand_images(images: PathLike | Sequence[PathLike]) -> list[Path]:
    """Resolve a directory / glob / file / list into a flat list of image paths.

    - a **directory** -> its image files, sorted by name;
    - a **glob** string (contains ``*``/``?``/``[``) -> matching paths, sorted;
    - a **file** -> itself;
    - a **list/tuple** -> each entry expanded and concatenated (so a list of dirs works).
    """
    if isinstance(images, (list, tuple)):
        out: list[Path] = []
        for item in images:
            out.extend(_expand_images(item))
        return out

    s = str(images)
    if any(ch in s for ch in _GLOB_CHARS):
        return [Path(p) for p in sorted(_glob.glob(s)) if Path(p).is_file()]

    p = Path(images)
    if p.is_dir():
        return sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() in IMAGE_EXTS)
    return [p]


def batch(
    models,
    images: PathLike | Sequence[PathLike],
    out_dir: PathLike,
    *,
    mode: str = "grid",
    layers: Sequence[int] | None = None,
    layer: int = -1,
    out_suffix: str = "",
    overlay: bool = False,
    overlay_alpha: float = 0.45,
    figscale: float = 2.6,
    montage: PathLike | None = None,
    **kwargs,
) -> list[str]:
    """Render one figure per image into ``out_dir`` and return the written paths.

    ``models``/``images`` mirror :func:`featlens.grid`; ``images`` may be a directory, a glob, a
    single file, or a list of any of those. ``mode`` is ``"grid"`` (models × ``layers``),
    ``"visualize"`` (one model across ``layers``, shared basis), or ``"compare"`` (models at a
    single ``layer``). Other keywords (``method``, ``seed``, ``k``, ``colormap``, ``cache``,
    ``img_size``, ``device``, …) are forwarded to :class:`featlens.FeatureGrid`.

    The grid is built once, so model weights load a single time and are reused across every image.
    """
    if mode not in ("grid", "visualize", "compare"):
        raise ValueError(
            "batch mode must be 'grid', 'visualize', or 'compare' "
            "(correspond needs two images and isn't a per-image-folder op)."
        )

    paths = _expand_images(images)
    if not paths:
        raise FileNotFoundError(f"No images found for {images!r}.")

    if mode == "compare":
        grid_layers = [layer]
    elif mode == "visualize":
        grid_layers = list(layers) if layers is not None else None
        kwargs.setdefault("basis", "shared_per_model")
    else:  # grid
        grid_layers = list(layers) if layers is not None else None

    model_specs = models if isinstance(models, (list, tuple)) else [models]
    grid = FeatureGrid(model_specs, layers=grid_layers, **kwargs)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    seen: set = set()
    n = len(paths)
    for i, img in enumerate(paths, start=1):
        stem = img.stem + out_suffix
        name = stem
        j = 1
        while name in seen:  # disambiguate stem collisions across source dirs
            name = f"{stem}_{j}"
            j += 1
        seen.add(name)
        out_path = out_root / f"{name}.png"
        grid.render(
            [img],
            out_path=out_path,
            overlay=overlay,
            overlay_alpha=overlay_alpha,
            figscale=figscale,
        )
        written.append(str(out_path))
        print(f"[{i}/{n}] wrote {out_path}")

    if montage:
        _make_montage(written, [p.stem for p in paths], montage)
        print(f"wrote montage {montage}")

    return written


def _make_montage(image_paths: Sequence[str], titles: Sequence[str], out: PathLike) -> str:
    """Tile the rendered per-image PNGs into one contact sheet (≈square grid), titled by stem."""
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n = len(image_paths)
    ncols = max(1, math.ceil(math.sqrt(n)))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    # The grid can have more cells than images (they stay blank), so the lengths differ on purpose.
    for ax, path, title in zip(axes.ravel(), image_paths, titles, strict=False):
        ax.imshow(Image.open(path))
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out)
