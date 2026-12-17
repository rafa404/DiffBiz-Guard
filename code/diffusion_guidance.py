"""Frozen-backbone inference-time numerical guidance.

The gradient modifies only the current numerical reverse trajectory. Generator
parameters remain frozen, and the categorical posterior is detached from the
guidance path and otherwise unchanged.
"""

from __future__ import annotations

import math
from typing import Any, Callable


def _torch():
    import torch

    return torch


def differentiable_inverse_quantile(z: Any, quantiles: Any, references: Any) -> Any:
    """Invert train-fitted quantiles with piecewise-linear PyTorch interpolation."""

    torch = _torch()
    probability = (0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))).clamp(0.0, 1.0)
    outputs = []
    references = references.to(device=z.device, dtype=z.dtype)
    quantiles = quantiles.to(device=z.device, dtype=z.dtype)
    for column in range(z.shape[1]):
        p = probability[:, column].contiguous()
        upper = torch.searchsorted(references, p, right=False).clamp(1, len(references) - 1)
        lower = upper - 1
        r0, r1 = references[lower], references[upper]
        q0, q1 = quantiles[lower, column], quantiles[upper, column]
        weight = (p - r0) / (r1 - r0).clamp_min(1e-7)
        outputs.append(q0 + weight * (q1 - q0))
    return torch.stack(outputs, dim=1)


def estimate_clean_state(predict_x0: Callable[[Any, Any, Any], Any], state: Any, time: Any, epsilon: Any) -> Any:
    return predict_x0(state, time, epsilon).clamp(-8.0, 8.0)


def normalize_guidance_gradient(gradient: Any, rms_floor: float = 1e-7, clip: float | None = 10.0) -> Any:
    rms = gradient.square().mean(dim=1, keepdim=True).sqrt().clamp_min(float(rms_floor))
    normalized = gradient / rms
    return normalized if clip is None else normalized.clamp(-float(clip), float(clip))


def guidance_shift(
    gradient: Any,
    variance: Any,
    guidance_strength: float = 0.10,
    rms_normalize: bool = True,
    rms_floor: float = 1e-7,
    gradient_clip: float | None = 10.0,
    variance_exponent: float = 0.5,
) -> Any:
    """Return the numerical mean shift used by the guided reverse step.

    The defaults are the locked public method settings.  Exposing the pieces
    separately makes one-factor ablations and conditional-KL diagnostics use
    exactly the same update as the sampler.
    """

    update = gradient
    if rms_normalize:
        update = normalize_guidance_gradient(update, rms_floor=rms_floor, clip=gradient_clip)
    elif gradient_clip is not None:
        update = update.clamp(-float(gradient_clip), float(gradient_clip))
    scale = variance.clamp_min(1e-12).pow(float(variance_exponent))
    return -float(guidance_strength) * scale * update


def conditional_gaussian_kl(mean_shift: Any, variance: Any, reduction: str = "mean") -> Any:
    """Compute KL between equal-covariance Gaussian steps.

    For a mean shift ``delta`` and diagonal variance ``v``, this is
    ``0.5 * sum(delta**2 / v)`` per row.  The function reports the conditional
    diagnostic used by the sampler; it is not a privacy or utility metric.
    """

    values = 0.5 * (mean_shift.square() / variance.clamp_min(1e-12)).sum(dim=1)
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def harpoon_guided_reverse_state(
    posterior_mean: Any,
    posterior_variance: Any,
    gradient: Any,
    noise: Any,
    clean_state: Any,
    guidance_strength: float,
    final_step: bool = False,
) -> Any:
    """Apply the independently tuned direct-gradient comparator update.

    The comparator intentionally does not RMS-normalize, clip, or multiply the
    gradient by reverse variance.  At the final step its stochastic proposal is
    replaced by the clean estimate before the same direct shift is applied.
    """

    next_state = clean_state if final_step else posterior_mean + posterior_variance.clamp_min(1e-12).sqrt() * noise
    return next_state - float(guidance_strength) * gradient


def guided_numerical_reverse_mean(
    current_numerical_state: Any,
    categorical_log_state: Any,
    time: Any,
    labels: Any,
    denoiser: Callable[[Any, Any, Any], Any],
    predict_x0: Callable[[Any, Any, Any], Any],
    posterior_mean: Callable[[Any, Any, Any], Any],
    posterior_variance: Any,
    rule_loss: Callable[[Any], Any],
    numerical_width: int,
    guidance_strength: float = 0.10,
    rms_floor: float = 1e-7,
    gradient_clip: float | None = 10.0,
    rms_normalize: bool = True,
    variance_exponent: float = 0.5,
) -> tuple[Any, Any, Any]:
    """Return the guided numerical mean, clipped clean estimate, and categorical logits."""

    torch = _torch()
    state = current_numerical_state.detach().requires_grad_(True)
    model_input = torch.cat([state, categorical_log_state.detach()], dim=1).float()
    model_output = denoiser(model_input, time, labels).float()
    numerical_output = model_output[:, :numerical_width]
    categorical_output = model_output[:, numerical_width:].detach()
    clean = estimate_clean_state(predict_x0, state, time, numerical_output)
    loss = rule_loss(clean)
    gradient = torch.autograd.grad(loss, state, retain_graph=False, create_graph=False)[0].detach()
    clean = clean.detach()
    variance = posterior_variance.clamp_min(1e-12)
    mean = posterior_mean(clean, state.detach(), time)
    shift = guidance_shift(
        gradient,
        variance,
        guidance_strength=guidance_strength,
        rms_normalize=rms_normalize,
        rms_floor=rms_floor,
        gradient_clip=gradient_clip,
        variance_exponent=variance_exponent,
    )
    mean = mean + shift
    return mean.detach(), clean, categorical_output
