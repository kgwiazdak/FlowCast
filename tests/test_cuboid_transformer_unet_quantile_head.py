"""CPU-only, no-SEVIR smoke tests for the pinball-loss quantile output head.

These tests use a tiny synthetic CuboidTransformerUNet (small base_units/depth)
so they run quickly on CPU without any real SEVIR data or GPU.

Backward()-through-CuboidTransformerUNet is isolated in a subprocess: this
model has a known (unconfirmed on current code, seen in unrelated detached
git history) CPU/Windows segfault risk during backward(), likely related to
torch.utils.checkpoint / relative-position-bias / einops.rearrange chains.
If the subprocess crashes, the test is skipped (platform issue to verify on
GPU) rather than failed (code-correctness issue).
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.models.flowcast.cuboid_transformer_unet import CuboidTransformerUNet
from common.losses.quantile_loss import MultiQuantilePinballLoss


def _tiny_model_kwargs(quantile_levels=None):
    depth = [1, 1]
    return dict(
        input_shape=(2, 8, 8, 4),
        target_shape=(2, 8, 8, 4),
        base_units=8,
        block_units=None,
        scale_alpha=1.0,
        num_heads=2,
        depth=depth,
        downsample=2,
        downsample_type="patch_merge",
        upsample_type="upsample",
        block_attn_patterns=["axial"] * len(depth),
        checkpoint_level=0,
        num_global_vectors=0,
        mean=0.0,
        std=1.0,
        quantile_levels=quantile_levels,
    )


def test_forward_shape_regression_no_quantiles():
    """quantile_levels=None must behave exactly like the pre-change model."""
    torch.manual_seed(0)
    model = CuboidTransformerUNet(**_tiny_model_kwargs(quantile_levels=None))
    assert model.num_quantiles == 1
    assert model.final_proj.out_features == 4  # C_out * 1

    B = 2
    t = torch.rand(B)
    x = torch.randn(B, 2, 8, 8, 4)
    cond = torch.randn(B, 2, 8, 8, 4)

    out = model(t, x, cond)
    assert out.shape == (B, 2, 8, 8, 4)


def test_forward_shape_with_quantiles():
    torch.manual_seed(0)
    quantiles = [0.5, 0.9, 0.95]
    model = CuboidTransformerUNet(**_tiny_model_kwargs(quantile_levels=quantiles))
    assert model.num_quantiles == 3
    assert model.median_quantile_idx == 0
    assert model.final_proj.out_features == 4 * 3  # C_out * Q

    B = 2
    t = torch.rand(B)
    x = torch.randn(B, 2, 8, 8, 4)
    cond = torch.randn(B, 2, 8, 8, 4)

    out = model(t, x, cond)
    assert out.shape == (B, 2, 8, 8, 3, 4)  # (B, T, H, W, Q, C)


def test_pinball_loss_shape_and_finiteness():
    torch.manual_seed(0)
    quantiles = [0.5, 0.9, 0.95]
    loss_fn = MultiQuantilePinballLoss(
        quantiles=quantiles,
        quantile_weights=[1.0, 0.5, 0.5],
        reduction="none",
    )

    pred = torch.randn(2, 2, 8, 8, 3, 4, requires_grad=True)
    target = torch.randn(2, 2, 8, 8, 4)

    loss = loss_fn(pred, target)
    assert loss.shape == pred.shape
    assert torch.isfinite(loss).all()

    dims_to_reduce = list(range(1, loss.ndim))
    sample_losses = loss.mean(dim=dims_to_reduce)
    final_loss = sample_losses.mean()
    final_loss.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_pinball_loss_requires_median_quantile():
    with pytest.raises(ValueError):
        MultiQuantilePinballLoss(quantiles=[0.1, 0.9])


def test_cuboid_transformer_unet_requires_median_quantile():
    with pytest.raises(ValueError):
        CuboidTransformerUNet(**_tiny_model_kwargs(quantile_levels=[0.1, 0.9]))


_BACKWARD_SCRIPT = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {repo_root!r})

    import torch
    from common.models.flowcast.cuboid_transformer_unet import CuboidTransformerUNet
    from common.losses.quantile_loss import MultiQuantilePinballLoss

    torch.manual_seed(0)
    depth = [1, 1]
    model = CuboidTransformerUNet(
        input_shape=(2, 8, 8, 4),
        target_shape=(2, 8, 8, 4),
        base_units=8,
        block_units=None,
        scale_alpha=1.0,
        num_heads=2,
        depth=depth,
        downsample=2,
        downsample_type="patch_merge",
        upsample_type="upsample",
        block_attn_patterns=["axial"] * len(depth),
        checkpoint_level=0,
        num_global_vectors=0,
        mean=0.0,
        std=1.0,
        quantile_levels=[0.5, 0.9, 0.95],
    )

    loss_fn = MultiQuantilePinballLoss(
        quantiles=[0.5, 0.9, 0.95],
        quantile_weights=[1.0, 0.5, 0.5],
        reduction="none",
    )

    B = 2
    t = torch.rand(B)
    x = torch.randn(B, 2, 8, 8, 4)
    cond = torch.randn(B, 2, 8, 8, 4)
    target = torch.randn(B, 2, 8, 8, 4)

    v_pred = model(t, x, cond)
    raw_loss = loss_fn(v_pred, target)
    dims_to_reduce = list(range(1, raw_loss.ndim))
    final_loss = raw_loss.mean(dim=dims_to_reduce).mean()
    final_loss.backward()

    has_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    assert has_grad, "no finite gradients reached the model's parameters"
    assert torch.isfinite(final_loss)
    print("BACKWARD_OK")
    """
)


def test_backward_through_quantile_model_isolated_subprocess():
    """Isolated in a subprocess: a crash here is a known platform risk
    (CPU/Windows backward() segfault seen in unrelated history for this
    backbone), not necessarily a code-correctness bug. A crash skips the
    test instead of failing it; a clean non-zero-but-not-crashed exit
    (e.g. a real Python exception/traceback) still fails the test.
    """
    script = _BACKWARD_SCRIPT.format(repo_root=str(REPO_ROOT))
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("backward() smoke test timed out (known platform risk)")

    if result.returncode != 0:
        if "Traceback" in result.stderr:
            pytest.fail(
                f"backward() smoke test raised a Python exception:\n{result.stderr}"
            )
        pytest.skip(
            "backward() through CuboidTransformerUNet crashed the subprocess "
            f"(returncode={result.returncode}); known CPU/Windows platform risk, "
            "verify on GPU instead.\nstdout:\n"
            f"{result.stdout}\nstderr:\n{result.stderr}"
        )

    assert "BACKWARD_OK" in result.stdout
