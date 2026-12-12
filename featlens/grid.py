"""FeatureGrid: render a model × layer matrix of PCA feature-map tiles.

Rows are models, columns are layers. "One model, scrub layers" is a single row;
"many models, fixed layer" is a single column. The PCA **basis policy** sets which tiles share
one color basis, i.e. where colors are comparable:

- ``per_tile`` (default): every tile gets its own basis;
- ``shared_per_model``: one basis per row, so colors are comparable when scrubbing a model's layers;
- ``shared_per_layer``: one basis per column, shared by all models, so colors are comparable across
  models at the same layer. All models must have the same feature dimension.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from . import methods
from .cache import FeatureCache, make_key
from .extractor import FeatureExtractor
from .pca import fit_pca_stats, get_pca_map

ModelSpec = str | FeatureExtractor | tuple[str, str]


def _maybe_stack(grid):
    """Stack a nested ``[R][C]`` list of arrays into one ``np.ndarray`` if shapes are uniform.

    Tiles differ in shape only when batching several images of different sizes into one figure; in
    that (rare) case we keep the nested list so nothing is silently misaligned.
    """
    shapes = {a.shape for row in grid for a in row}
    if len(shapes) == 1:
        return np.array([[a for a in row] for row in grid])
    return grid


BASES = ("per_tile", "shared_per_model", "shared_per_layer")


class FeatureGrid:
    def __init__(
        self,
        models: Sequence[ModelSpec],
        layers: Sequence[int] | None = None,
        img_size: int = 224,
        pretrained: bool = True,
        device: str | None = None,
        basis: str = "per_tile",
        outlier_threshold: float = 2.0,
        remove_first_component: bool = False,
        interpolation_size: int = 224,
        resize_mode: str = "squash",
        method: str = "pca",
        seed: Sequence[float] | None = None,
        k: int = 6,
        colormap: str = "turbo",
        cache: bool = False,
        cache_dir: str | None = None,
    ):
        if basis not in BASES:
            raise ValueError(f"basis must be one of {BASES} (got {basis!r}).")
        if method not in methods.METHODS:
            raise ValueError(f"method must be one of {methods.METHODS}.")
        self.layers = list(layers) if layers is not None else [-1]
        self.img_size = img_size
        self.pretrained = pretrained
        self.resize_mode = resize_mode
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.basis = basis
        self.outlier_threshold = outlier_threshold
        self.remove_first_component = remove_first_component
        self.interp = interpolation_size
        self.method = method
        self.seed = tuple(seed) if seed is not None else (0.5, 0.5)
        self.k = k
        self.colormap = colormap
        self._cache = FeatureCache(cache_dir) if cache else None
        self.n_extractions = 0  # model forward passes actually run (for cache tests)
        entries = []
        for model in models:
            name, ex = self._make_entry(model)
            label = name if isinstance(model, tuple) else self._short_label(name)
            entries.append((label, name, ex))

        # Fall back to the original spec when shortening hides a distinguishing tag or path.
        counts = Counter(label for label, _, _ in entries)
        self._models = [(name if counts[label] > 1 else label, ex) for label, name, ex in entries]

    def _make_entry(self, m: ModelSpec) -> tuple[str, FeatureExtractor]:
        if isinstance(m, FeatureExtractor):
            return m.name, m
        if isinstance(m, tuple):
            label, spec = m
            ex = FeatureExtractor(
                spec,
                layers=self.layers,
                img_size=self.img_size,
                pretrained=self.pretrained,
                resize_mode=self.resize_mode,
            )
            return label, ex
        # Use the original (usually short) spec as the row label, not the resolved timm id.
        ex = FeatureExtractor(
            m,
            layers=self.layers,
            img_size=self.img_size,
            pretrained=self.pretrained,
            resize_mode=self.resize_mode,
        )
        return m, ex

    @staticmethod
    def _short_label(name: str, maxlen: int = 22) -> str:
        name = str(name)
        if ":" in name:  # drop a backend prefix like "hf:"
            name = name.split(":", 1)[1]
        if "/" in name:  # keep the last path segment (HF ids, paths)
            name = name.split("/")[-1]
        name = name.split(".")[0]  # drop a timm pretrain tag (".dino", ".openai", ...)
        if len(name) > maxlen:
            name = name[: maxlen - 1] + "…"
        return name

    # ---- core ------------------------------------------------------------
    def _extract(self, ex: FeatureExtractor, pils) -> torch.Tensor:
        tensor = torch.stack([ex.transform(p) for p in pils], dim=0).to(self.device)
        out = ex(tensor)  # [B, L, D, h, w]
        return out.float().cpu()

    def _features_for_model(self, ex: FeatureExtractor, pils, img_bytes=None) -> torch.Tensor:
        ex.model.to(self.device)
        if self._cache is None or img_bytes is None:
            self.n_extractions += len(pils)
            return self._extract(ex, pils)

        # Cached path: resolve per image, batch only the misses through one forward.
        results: list[torch.Tensor | None] = [None] * len(pils)
        keys = [
            make_key(b, ex.name, self.img_size, self.resize_mode, ex.layers, self.pretrained)
            for b in img_bytes
        ]
        misses = []
        for i, key in enumerate(keys):
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                misses.append(i)
        if misses:
            self.n_extractions += len(misses)
            out = self._extract(ex, [pils[i] for i in misses])  # [M, L, D, h, w]
            for j, i in enumerate(misses):
                results[i] = out[j]
                self._cache.put(keys[i], out[j])
        return torch.stack(results, dim=0)  # [B, L, D, h, w]

    def _shared_per_layer_stats(self, all_feats, n_cols):
        """One robust PCA basis per layer column, fitted on every model's patches at that layer."""
        dims = {
            label: int(f.shape[2]) for (label, _), f in zip(self._models, all_feats, strict=True)
        }
        if len(set(dims.values())) > 1:
            raise ValueError(
                "basis='shared_per_layer' needs models with the same feature dimension, since a "
                f"shared basis lives in one feature space; got {dims}. Use 'per_tile' instead."
            )
        stats = []
        for c in range(n_cols):
            patches = torch.cat([rearrange(f[:, c], "n d h w -> (n h w) d") for f in all_feats])
            stats.append(
                fit_pca_stats(patches, self.outlier_threshold, self.remove_first_component)
            )
        return stats

    def _layer_map(self, feats: torch.Tensor, li: int) -> torch.Tensor:
        """feats: [B, L, D, h, w] -> tall feature map [(B h'), w', D] after interpolation."""
        fmap = feats[:, li]  # [B, D, h, w]
        if self.interp:
            fmap = F.interpolate(
                fmap, size=(self.interp, self.interp), mode="bilinear", align_corners=False
            )
        return rearrange(fmap, "n d h w -> (n h) w d")

    def _method_tile(self, feats: torch.Tensor, li: int) -> np.ndarray:
        """Colorize layer ``li`` per image on the native patch grid, then interpolate the RGB.

        Used for the non-PCA methods (cosine / k-means / foreground): clustering and similarity
        are computed per patch, so we color the small ``[h, w, D]`` grid and upscale the result.
        """
        fmap = feats[:, li]  # [B, D, h, w]
        rgbs = []
        for b in range(fmap.shape[0]):
            single = rearrange(fmap[b], "d h w -> h w d")  # [h, w, D] native grid
            rgb = methods.colorize(
                single,
                self.method,
                seed=self.seed,
                k=self.k,
                colormap=self.colormap,
                outlier_threshold=self.outlier_threshold,
            )
            rgbs.append(self._interp_rgb(rgb))
        return np.concatenate(rgbs, axis=0)  # vertical stack, matching the PCA layout

    def _method_scalar(self, feats: torch.Tensor, li: int):
        """The native-grid scalar field for layer ``li`` (cosine sim / saliency), B-stacked.

        Returns ``None`` for methods without a single scalar field (pca / kmeans / foreground).
        """
        fmap = feats[:, li]  # [B, D, h, w]
        scals = []
        for b in range(fmap.shape[0]):
            single = rearrange(fmap[b], "d h w -> h w d")
            s = methods.method_scalar(single, self.method, seed=self.seed)
            if s is None:
                return None
            scals.append(s)
        return np.concatenate(scals, axis=0)  # [(B h), w]

    def _interp_rgb(self, rgb: np.ndarray) -> np.ndarray:
        if not self.interp:
            return rgb
        # Nearest keeps cluster/mask boundaries crisp; cosine heatmaps read better smoothed.
        nearest = self.method in ("kmeans", "foreground")
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float()
        if nearest:
            t = F.interpolate(t, size=(self.interp, self.interp), mode="nearest")
        else:
            t = F.interpolate(
                t, size=(self.interp, self.interp), mode="bilinear", align_corners=False
            )
        return t[0].permute(1, 2, 0).numpy()

    @staticmethod
    def _read_bytes(p) -> bytes:
        try:
            return Path(p).read_bytes()
        except (TypeError, OSError):
            return str(p).encode()  # not a real path -> degrade to a stable string key

    def render(
        self,
        images: str | Path | Sequence[str | Path],
        out_path: str | Path | None = None,
        overlay: bool = False,
        overlay_alpha: float = 0.45,
        figscale: float = 2.6,
        return_data: bool = False,
        include_features: bool = False,
    ):
        from PIL import Image

        if isinstance(images, (str, Path)):
            images = [images]
        pils = [Image.open(p).convert("RGB") for p in images]
        img_bytes = [self._read_bytes(p) for p in images] if self._cache is not None else None

        n_rows = len(self._models)
        n_cols = len(self.layers)
        tiles: list[list[np.ndarray]] = [[None] * n_cols for _ in range(n_rows)]
        scalars: list[list[np.ndarray | None]] = [[None] * n_cols for _ in range(n_rows)]
        feature_stacks: list[np.ndarray] = []

        all_feats = [self._features_for_model(ex, pils, img_bytes) for _, ex in self._models]
        column_stats = None
        if self.method == "pca" and self.basis == "shared_per_layer":
            column_stats = self._shared_per_layer_stats(all_feats, n_cols)

        for r, (_label, ex) in enumerate(self._models):
            feats = all_feats[r]  # [B, L, D, h, w]
            if include_features:
                feature_stacks.append(feats.cpu().numpy())
            shared = None
            if self.method == "pca" and self.basis == "shared_per_model":
                allfeat = rearrange(feats, "n l d h w -> (n l h w) d")
                shared = fit_pca_stats(allfeat, self.outlier_threshold, self.remove_first_component)
            src = self._overlay_source(ex, pils) if overlay else None
            for c in range(n_cols):
                if self.method == "pca":
                    fmap = self._layer_map(feats, c)  # [(B h'), w', D]
                    rgb = get_pca_map(
                        fmap,
                        pca_stats=column_stats[c] if column_stats is not None else shared,
                        outlier_threshold=self.outlier_threshold,
                        remove_first_component=self.remove_first_component,
                    )
                else:
                    rgb = self._method_tile(feats, c)  # native colorize + interpolate, B-stacked
                if overlay and src is not None:
                    rgb = (1 - overlay_alpha) * src + overlay_alpha * rgb
                tiles[r][c] = np.clip(rgb, 0, 1)
                if return_data:
                    scalars[r][c] = self._method_scalar(feats, c)

        row_labels = [lbl for lbl, _ in self._models]
        col_labels = [str(layer) for layer in self.layers]
        composed = self._compose(tiles, row_labels, col_labels, out_path, figscale)
        if not return_data:
            return composed
        result = {
            "tiles": _maybe_stack(tiles),
            "scalars": None if scalars[0][0] is None else _maybe_stack(scalars),
            "row_labels": row_labels,
            "col_labels": col_labels,
            "path": composed if out_path else None,
            "fig": None if out_path else composed,
        }
        if include_features:
            # One [B, L, D, h, w] array per model; stack to [R, ...] when models share a shape.
            uniform = len({f.shape for f in feature_stacks}) == 1
            result["features"] = np.stack(feature_stacks) if uniform else feature_stacks
        return result

    def _overlay_source(self, ex: FeatureExtractor, pils) -> np.ndarray:
        """Vertically-stacked denormalized source images at the tile resolution."""
        size = self.interp or self.img_size
        imgs = []
        for p in pils:
            t = ex.transform(p)
            img = ex.denormalize(t)  # [H, W, 3] in [0,1]
            img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            img = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
            imgs.append(img[0].permute(1, 2, 0).numpy())
        return np.concatenate(imgs, axis=0)

    def _compose(self, tiles, row_labels, col_labels, out_path, figscale):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_rows, n_cols = len(tiles), len(tiles[0])
        tile_h = tiles[0][0].shape[0] / tiles[0][0].shape[1]
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(figscale * n_cols, figscale * tile_h * n_rows),
            squeeze=False,
        )
        for r in range(n_rows):
            for c in range(n_cols):
                ax = axes[r][c]
                ax.imshow(tiles[r][c])
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"layer {col_labels[c]}", fontsize=11)
                if c == 0:
                    ax.set_ylabel(row_labels[r], fontsize=11)
        fig.tight_layout()
        # A readable scale for the methods whose colors carry meaning.
        if self.method == "cosine":
            methods.cosine_colorbar(fig, axes.ravel().tolist(), self.colormap)
        elif self.method == "saliency":
            methods.saliency_colorbar(fig, axes.ravel().tolist(), self.colormap)
        elif self.method == "kmeans":
            methods.kmeans_legend(fig, self.k)
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            return str(out_path)
        return fig
