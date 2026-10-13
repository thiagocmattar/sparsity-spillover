"""Exact post-gate h/z L1N with combined-gradient AdamW and atomic FP16 overflow."""

from __future__ import annotations

import hashlib
from typing import Any, Iterable

from sparsity_research.optimization import prepare_adamw_gradients
from sparsity_research.pressure import (
    PressureConfig,
    accumulate_grads,
    activation_l1,
    gradient_interaction,
)

from frozen import load_run004_module


_BASE = load_run004_module("_run073_frozen_run004_optimizer_boundary", "optimizer_boundary.py")

DynamicLossScaler = _BASE.DynamicLossScaler
build_recipe_adamw = _BASE.build_recipe_adamw
recipe_learning_rate = _BASE.recipe_learning_rate
recipe_attention_context = _BASE.recipe_attention_context


def run_recipe_boundary(
    *,
    model: Any,
    optimizer: Any,
    batches: Iterable[Any],
    pressure: PressureConfig,
    capture: Any | None,
    loss_scaler: DynamicLossScaler,
    gradient_clip_norm: float,
    torch: Any,
    device: Any,
) -> dict[str, Any]:
    """Differentiate the mean over declared post-gate tensors in every layer."""

    microbatches = tuple(batches)
    if not microbatches:
        raise ValueError("At least one microbatch is required.")
    if not pressure.enabled:
        if pressure.method != 'none' or pressure.sites or pressure.weight != 0 or capture is not None:
            raise ValueError('P0 requires no pressure sites, weight or capture')
        result = _BASE.run_recipe_boundary(
            model=model, optimizer=optimizer, batches=microbatches,
            pressure=pressure, capture=None, loss_scaler=loss_scaler,
            gradient_clip_norm=gradient_clip_norm, torch=torch, device=device,
        )
        result.update(pressure_capture_names=[], pressure_capture_tensor_count=0,
            pressure_capture_names_sha256=_capture_names_sha256(()),
            pressure_weight=0.0, pressure_loss=None, weighted_pressure_loss=None,
            augmented_loss=result['task_loss'], ol1_correction_applied=False,
            gradient_conflict=None, pressure_gradient_norm=None,
            task_pressure_gradient_dot=None, task_pressure_gradient_cosine=None,
            gradient_clipping_site='task_gradients_before_adamw',
            pressure_gradient_clipping=None, fp16_overflow_policy='skip_entire_boundary',
            task_gradient_norm=result['adamw_gradient_norm_post_clip'])
        return result
    if pressure.method != 'l1_naive' or pressure.orthogonal or pressure.step_budget is not None:
        raise ValueError("Run 073 requires regular L1 with no OL1 trust budget.")
    if tuple(pressure.sites) not in (("h",), ("h", "z")):
        raise ValueError("Run 073 L1N must use the declared Ph or P2 site set.")
    if capture is None:
        raise ValueError("L1N requires exact-site activation capture.")

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    task_grads: list[Any | None] = []
    pressure_grads: list[Any | None] = []
    task_total = pressure_total = 0.0
    count = len(microbatches)
    scale = float(loss_scaler.scale)
    expected_names = _expected_pressure_capture_names(model, pressure.sites)

    for batch in microbatches:
        capture.clear()
        with recipe_attention_context(torch, device), _BASE._autocast(torch, device):
            output = model(input_ids=batch, labels=batch)
            task_loss = output.loss
            captured_names = tuple(sorted(str(name) for name in capture.activations))
            if captured_names != expected_names:
                missing = sorted(set(expected_names) - set(captured_names))
                extra = sorted(set(captured_names) - set(expected_names))
                raise RuntimeError(
                    "Run 073 pressure capture mismatch: "
                    f"missing={missing}, extra={extra}"
                )
            pressure_loss = activation_l1(capture.activations)
        _BASE._finite_loss(task_loss, "task loss", torch)
        _BASE._finite_loss(pressure_loss, "pressure loss", torch)
        task_total += float(task_loss.detach().float().cpu())
        pressure_total += float(pressure_loss.detach().float().cpu())
        task_grads = accumulate_grads(
            task_grads,
            torch.autograd.grad(
                task_loss * (scale / count),
                parameters,
                retain_graph=True,
                allow_unused=True,
            ),
        )
        pressure_grads = accumulate_grads(
            pressure_grads,
            torch.autograd.grad(
                pressure_loss * (scale / count),
                parameters,
                allow_unused=True,
            ),
        )

    task_grads = _BASE._unscale(task_grads, scale)
    pressure_grads = _BASE._unscale(pressure_grads, scale)
    _BASE._assign_combined(parameters, task_grads, pressure_grads, pressure.weight, torch=torch)
    finite = _BASE._all_finite(parameters, task_grads, pressure_grads, torch=torch)
    scaler_metrics = loss_scaler.update(finite=finite)
    pressure_mean = pressure_total / count
    result: dict[str, Any] = {
        "task_loss": task_total / count,
        "pressure_loss": pressure_mean,
        "pressure_weight": pressure.weight,
        "weighted_pressure_loss": pressure.weight * pressure_mean,
        "augmented_loss": task_total / count + pressure.weight * pressure_mean,
        "optimizer_step_skipped": not finite,
        "gradient_overflow": not finite,
        "fp16_overflow_policy": "skip_entire_boundary",
        "pressure_capture_tensor_count": len(expected_names),
        "pressure_capture_names": list(expected_names),
        "gradient_clipping_site": "combined_task_plus_weighted_pressure_before_adamw",
        "pressure_gradient_clipping": None,
        "pressure_capture_names_sha256": _capture_names_sha256(expected_names),
        "ol1_correction_applied": False,
        **scaler_metrics,
    }
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        result.update(
            adamw_gradient_norm_pre_clip=None,
            adamw_gradient_norm_post_clip=None,
            adamw_gradient_clip_norm=float(gradient_clip_norm),
            adamw_gradient_clipping_enabled=True,
            adamw_gradient_was_clipped=None,
            task_gradient_norm=None,
            pressure_gradient_norm=None,
            pressure_to_task_gradient_norm_ratio=None,
            task_pressure_gradient_dot=None,
            task_pressure_gradient_cosine=None,
            gradient_conflict=None,
            ol1_correction_applied=False,
        )
        return result

    # Component geometry is measured before the joint gradient is clipped.
    result.update(gradient_interaction(task_grads, pressure_grads, eps=pressure.eps))
    clip = prepare_adamw_gradients(
        parameters,
        gradient_clip_norm=float(gradient_clip_norm),
        torch=torch,
    )
    result.update(clip)
    optimizer.step()
    return result


def _expected_pressure_capture_names(model: Any, sites: tuple[str, ...]) -> tuple[str, ...]:
    layers = getattr(getattr(model, "gpt_neox", None), "layers", None)
    if layers is not None:
        layer_count = len(layers)
    else:
        layer_count = int(getattr(getattr(model, "config", None), "num_hidden_layers", 0))
    if layer_count <= 0:
        raise ValueError("Could not determine the model layer count for pressure capture.")
    return tuple(
        sorted(
            f"{site}.layer_{layer}"
            for site in sites
            for layer in range(layer_count)
        )
    )


def _capture_names_sha256(names: tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
