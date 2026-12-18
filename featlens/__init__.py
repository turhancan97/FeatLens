"""FeatLens — model-agnostic feature-map visualization.

Load any vision model (timm / HuggingFace / torch.hub / external repo / your own) and render
PCA-to-RGB feature maps from any layer, as a model × layer grid.

Quick start::

    import featlens as ll
    ll.grid(["dino_vitb16", "clip_large_openai"], "img.jpg", layers=[2, 5, 8, 11], out="grid.png")
    ll.visualize("dinov2_vitb14", "img.jpg", layers=[2, 5, 8, 11], out="row.png")   # scrub layers
    ll.compare(["dino_vitb16", "mae_vitb16"], "img.jpg", layer=-1, out="cmp.png")  # compare models

Beyond PCA, features can be colored with ``method="cosine"|"kmeans"|"foreground"|"saliency"``.
Also available: :func:`correspond` (cross-image patch matching), :func:`batch` (render a whole
directory, with an optional contact-sheet montage), :func:`video` (per-frame filmstrip + GIF;
temporal models such as V-JEPA process the clip in one pass), :func:`attention` (attention rollout
for timm ViTs), and an opt-in on-disk feature cache (``cache=True``).
"""

from .attention import attention
from .batch import batch
from .correspond import correspond
from .extractor import FeatureExtractor
from .grid import FeatureGrid
from .video import video

__version__ = "0.5.0"
__all__ = [
    "FeatureExtractor",
    "FeatureGrid",
    "grid",
    "visualize",
    "compare",
    "correspond",
    "batch",
    "video",
    "attention",
]


_RENDER_KEYS = ("overlay", "overlay_alpha", "figscale", "return_data", "include_features")


def _split_kwargs(kwargs):
    render_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in _RENDER_KEYS}
    return kwargs, render_kw


def grid(models, images, layers=None, out=None, **kwargs):
    """Render a full model × layer grid (per-tile PCA basis by default)."""
    ctor_kw, render_kw = _split_kwargs(kwargs)
    return FeatureGrid(models, layers=layers, **ctor_kw).render(images, out_path=out, **render_kw)


def visualize(model, images, layers=None, out=None, **kwargs):
    """Render one model's feature maps across layers with a shared PCA basis.

    Examples:
        >>> import featlens as fl
        >>> data = fl.visualize(
        ...     "dinov2_vitb14",
        ...     "examples/images/cat.jpg",
        ...     layers=[2, 5],
        ...     return_data=True,
        ... )
        >>> data["tiles"].shape
        (1, 2, 224, 224, 3)

    For one image and two layers, ``tiles`` is a NumPy array shaped
    ``(1, 2, 224, 224, 3)`` (model, layer, height, width, RGB), with
    values in ``[0, 1]``.
    """
    kwargs.setdefault("basis", "shared_per_model")
    ctor_kw, render_kw = _split_kwargs(kwargs)
    return FeatureGrid([model], layers=layers, **ctor_kw).render(images, out_path=out, **render_kw)


def compare(models, images, layer: int = -1, out=None, **kwargs):
    """Many models at a single layer (per-tile PCA basis).

    Pass ``basis="shared_per_layer"`` to fit one PCA basis on all models' patches, so the same
    color means the same feature direction in every tile. Use it for models that share a feature
    space, such as a fine-tuned model next to its pretrained base, or checkpoints of one training
    run. Independently trained models have unrelated feature dimensions, so a shared basis says
    little about them.
    """
    ctor_kw, render_kw = _split_kwargs(kwargs)
    return FeatureGrid(models, layers=[layer], **ctor_kw).render(images, out_path=out, **render_kw)
