"""Offline CPU tests for adapters that normally load external models."""

import importlib
import sys

import pytest
import torch
import torch.nn as nn

from featlens import FeatureExtractor
from featlens.adapters import external_adapter, hf_adapter, torchhub_adapter


class _Add(nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.amount = amount

    def forward(self, tokens):
        return tokens + self.amount


class _TinyEncoder(nn.Module):
    """Four patch tokens plus a prefix, with distinguishable layer outputs."""

    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Add(1), _Add(2)])

    def forward(self, images):
        tokens = images.new_zeros((images.shape[0], 5, self.embed_dim))
        tokens[:, 0] = 100
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


def _check_hook_layers(loaded):
    extractor = FeatureExtractor(loaded, layers=[-1, 0], img_size=16)
    maps = extractor(torch.zeros(2, 3, 16, 16))

    assert maps.shape == (2, 2, 8, 2, 2)
    torch.testing.assert_close(maps[:, 0], torch.full_like(maps[:, 0], 3))
    torch.testing.assert_close(maps[:, 1], torch.ones_like(maps[:, 1]))


def test_hf_adapter_reads_local_vit_hidden_states(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.ViTConfig(
        image_size=16,
        patch_size=8,
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=16,
    )
    transformers.ViTModel(config).save_pretrained(tmp_path)
    transformers.ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(tmp_path)
    loaded = hf_adapter.load(str(tmp_path), img_size=16)
    extractor = FeatureExtractor(loaded, layers=[-1, 0], img_size=16)
    images = torch.randn(2, 3, 16, 16)

    maps = extractor(images)
    with torch.no_grad():
        states = loaded.model(images, output_hidden_states=True).hidden_states

    assert maps.shape == (2, 2, 8, 2, 2)
    for output, state in zip(maps.unbind(1), (states[2], states[1]), strict=True):
        expected = state[:, 1:].transpose(1, 2).reshape_as(output)
        torch.testing.assert_close(output, expected)


def test_torchhub_adapter_loads_encoder_and_hooks_requested_blocks(monkeypatch):
    def load_architecture(repo, entrypoint, **kwargs):
        assert repo == "facebookresearch/vjepa2:fixture"
        assert entrypoint == "vjepa2_vit_large"
        assert kwargs["pretrained"] is False
        assert kwargs["patch_size"] == 8
        return _TinyEncoder(), nn.Identity()

    def unexpected_download(*args, **kwargs):
        pytest.fail("untrained torch.hub model attempted to download weights")

    monkeypatch.setattr(torch.hub, "load", load_architecture)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", unexpected_download)
    loaded = torchhub_adapter.load(
        "vjepa2_vitl16",
        img_size=16,
        pretrained=False,
        hub_ref="fixture",
        patch_size=8,
    )

    _check_hook_layers(loaded)


def test_external_adapter_imports_local_builder_and_hooks_requested_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    module_name = "featlens_test_external_fixture"
    (tmp_path / f"{module_name}.py").write_text(
        "def build(encoder):\n    return encoder()\n",
        encoding="utf-8",
    )

    def builder():
        module = importlib.import_module(module_name)
        return module.build(_TinyEncoder)

    try:
        loaded = external_adapter.load(str(tmp_path), builder, patch_size=8, hook_target="blocks")
        _check_hook_layers(loaded)
    finally:
        sys.modules.pop(module_name, None)
