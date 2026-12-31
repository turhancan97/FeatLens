"""Regression tests for deterministic PCA feature-map colors."""

import numpy as np
import pytest
import torch

from featlens.pca import fit_pca_stats, get_pca_map, get_robust_pca


@pytest.mark.parametrize("shape", [(80, 12), (48, 80)])
@pytest.mark.parametrize("remove_first_component", [False, True])
def test_pca_independent_of_global_rng(shape, remove_first_component):
    # Give the features a stable leading direction without relying on the global RNG.
    generator = torch.Generator().manual_seed(123)
    features = torch.randn(*shape, generator=generator)
    features[:, 0] = torch.linspace(-8, 8, shape[0])
    fmap = features.reshape(4, -1, shape[1])

    expected = None
    for seed in (0, 17, 99):
        torch.manual_seed(seed)
        state = torch.random.get_rng_state()
        stats = get_robust_pca(features, remove_first_component=remove_first_component)
        fitted = fit_pca_stats(fmap, remove_first_component=remove_first_component)
        rgb = get_pca_map(fmap, remove_first_component=remove_first_component)

        # Fitting PCA must not advance the caller's RNG stream.
        assert torch.equal(torch.random.get_rng_state(), state)
        for observed, reference in zip(fitted, stats, strict=True):
            torch.testing.assert_close(observed, reference)
        basis = stats[0]
        largest = basis.abs().argmax(dim=0)
        assert torch.all(basis[largest, torch.arange(3)] >= 0)
        torch.testing.assert_close(basis.T @ basis, torch.eye(3), atol=1e-5, rtol=1e-5)
        if expected is None:
            expected = rgb
        else:
            np.testing.assert_array_equal(rgb, expected)


@pytest.mark.parametrize("shape", [(100, 12), (12, 100)])
def test_pca_recovers_leading_subspace(shape):
    # Distinct leading singular values: compare the projector, not arbitrary SVD signs.
    generator = torch.Generator().manual_seed(321)
    dtype = torch.float64
    left = torch.randn(shape[0], 5, generator=generator, dtype=dtype)
    left -= left.mean(dim=0)
    left = torch.linalg.qr(left).Q
    right = torch.linalg.qr(torch.randn(shape[1], 5, generator=generator, dtype=dtype)).Q
    features = (left * torch.tensor([10.0, 7.0, 4.0, 0.5, 0.1])) @ right.T
    features += torch.arange(shape[1], dtype=dtype)  # PCA must center columns.

    basis, _, _ = get_robust_pca(features)
    expected = right[:, :3]
    assert basis.dtype == dtype
    torch.testing.assert_close(basis @ basis.T, expected @ expected.T, atol=1e-8, rtol=1e-8)
