"""Study-matched constraint comparators.

These functions are not a full HARPOON reproduction and are not a full
reproduction of a published projected-diffusion system.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Sequence


def _rule_value(rule: Any, *names: str, default: Any = None) -> Any:
    if isinstance(rule, Mapping):
        for name in names:
            if name in rule:
                return rule[name]
        return default
    for name in names:
        if hasattr(rule, name):
            return getattr(rule, name)
    return default


def direct_x0_loss_adjustment(mean: Any, variance: Any, gradient: Any, eta: float, rms_normalize: bool = True, gradient_clip: float | None = 10.0, variance_scale: bool = True) -> Any:
    import torch

    update = gradient
    if rms_normalize:
        update = update / update.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-7)
    if gradient_clip is not None:
        update = update.clamp(-float(gradient_clip), float(gradient_clip))
    scale = torch.sqrt(variance.clamp_min(1e-12)) if variance_scale else 1.0
    return mean - float(eta) * scale * update


def hard_rule_rejection_sampling(proposal_batches: Iterable[Any], hard_valid_mask: Callable[[Any], Any], release_size: int = 12_000) -> tuple[Any, int]:
    import pandas as pd

    accepted, proposals = [], 0
    for batch in proposal_batches:
        proposals += len(batch)
        accepted.append(batch.loc[hard_valid_mask(batch)])
        pool = pd.concat(accepted, ignore_index=True)
        if len(pool) >= release_size:
            return pool.iloc[:release_size].reset_index(drop=True), proposals
    raise RuntimeError("Proposal stream ended before the requested hard-valid release was filled")


def matched_linear_rule_projection(frame: Any, rules: Sequence[Mapping[str, Any]]) -> Any:
    """Project hard numerical bounds and pairwise linear orders once."""

    import numpy as np
    import pandas as pd

    projected = frame.copy()
    for rule in rules:
        if not bool(rule.get("hard", True)):
            continue
        kind, columns, params = rule["kind"], rule["columns"], rule.get("params", {})
        if kind == "lower":
            projected[columns[0]] = pd.to_numeric(projected[columns[0]], errors="coerce").clip(lower=float(params["bound"]))
        elif kind == "range":
            projected[columns[0]] = pd.to_numeric(projected[columns[0]], errors="coerce").clip(float(params["lower"]), float(params["upper"]))
        elif kind == "less_equal":
            left, right = columns
            projected[left] = np.minimum(pd.to_numeric(projected[left], errors="coerce"), pd.to_numeric(projected[right], errors="coerce"))
    return projected


def _linear_halfspaces(rules: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> list[tuple[str, list[int], list[float], float]]:
    """Convert supported hard rules to ``a @ x >= b`` half-spaces."""

    index = {column: position for position, column in enumerate(columns)}
    constraints: list[tuple[str, list[int], list[float], float]] = []
    for raw in rules:
        if not bool(_rule_value(raw, "hard", default=True)):
            continue
        kind = str(_rule_value(raw, "kind", "rule_type", default=""))
        names = _rule_value(raw, "columns", "affected_columns", default=())
        names = (names.split("|") if isinstance(names, str) else list(names))
        if not names or not all(name in index for name in names):
            continue
        params = _rule_value(raw, "params", "parameters", default={}) or {}
        positions = [index[name] for name in names]
        if kind == "lower":
            constraints.append((str(_rule_value(raw, "rule_id", "name", default=kind)), positions, [1.0], float(params["bound"])))
        elif kind == "range":
            identifier = str(_rule_value(raw, "rule_id", "name", default=kind))
            constraints.extend([
                (identifier, positions, [1.0], float(params["lower"])),
                (identifier, positions, [-1.0], -float(params["upper"])),
            ])
        elif kind == "less_equal":
            tolerance = float(params.get("tolerance", 0.0))
            constraints.append((str(_rule_value(raw, "rule_id", "name", default=kind)), positions, [-1.0, 1.0], -tolerance))
        elif kind == "sum_lower":
            constraints.append((str(_rule_value(raw, "rule_id", "name", default=kind)), positions, [1.0] * len(positions), float(params["bound"])))
        elif kind == "approx_equal":
            tolerance = float(params.get("tolerance", 0.0))
            identifier = str(_rule_value(raw, "rule_id", "name", default=kind))
            constraints.extend([
                (identifier, positions, [1.0, -1.0], -tolerance),
                (identifier, positions, [-1.0, 1.0], -tolerance),
            ])
    return constraints


def joint_linear_rule_projection(
    frame: Any,
    rules: Sequence[Mapping[str, Any]],
    numerical_columns: Sequence[str] | None = None,
    max_passes: int = 100,
    tolerance: float = 1e-7,
) -> tuple[Any, dict[str, Any]]:
    """Project supported linear rules jointly with Dykstra corrections.

    This is the matched joint-projection comparator used for computational and
    repair comparisons.  It is deliberately separate from the one-pass repair
    operator and from any external Constraint Layer implementation.
    """

    import numpy as np

    columns = list(numerical_columns or [column for column in frame.columns if getattr(frame[column], "dtype", None).kind in "fiu"])
    constraints = _linear_halfspaces(rules, columns)
    values = frame[columns].to_numpy(dtype=float, copy=True)
    finite = np.isfinite(values)
    projected = np.where(finite, values, 0.0)
    corrections = [np.zeros((len(projected), len(indices))) for _, indices, _, _ in constraints]
    active = [finite[:, indices].all(axis=1) for _, indices, _, _ in constraints]
    max_change = float("inf")
    passes = 0
    for passes in range(1, int(max_passes) + 1):
        before = projected.copy()
        for position, (_, indices, coefficients, bound) in enumerate(constraints):
            vector = np.asarray(coefficients, dtype=float)
            corrected = projected[:, indices] + corrections[position]
            deficit = np.maximum(float(bound) - corrected @ vector, 0.0) / max(float(vector @ vector), 1e-12)
            deficit[~active[position]] = 0.0
            updated = corrected + deficit[:, None] * vector
            corrections[position] = corrected - updated
            projected[:, indices] = updated
        max_change = float(np.max(np.abs(projected - before))) if projected.size else 0.0
        if max_change < float(tolerance):
            break
    projected[~finite] = values[~finite]
    result = frame.copy()
    result[columns] = projected
    return result, {
        "linear_rules": len({identifier for identifier, *_ in constraints}),
        "halfspaces": len(constraints),
        "passes": passes,
        "converged_step_tolerance": max_change < float(tolerance),
        "max_step_change": max_change,
    }


def apply_constraint_layer(frame: Any, operator: Callable[[Any], Any], numerical_columns: Sequence[str]) -> tuple[Any, dict[str, Any]]:
    """Apply an externally supplied Constraint Layer to decoded numerical rows.

    The external operator is intentionally injected by the caller so the public
    release does not vendor a third-party implementation or claim to reproduce
    its training procedure.  It receives a NumPy array and may return either an
    array or ``(array, metadata)``.
    """

    import numpy as np

    columns = list(numerical_columns)
    original = frame[columns].to_numpy(dtype=float, copy=True)
    response = operator(original.copy())
    if isinstance(response, tuple):
        corrected, metadata = response
    else:
        corrected, metadata = response, {}
    corrected = np.asarray(corrected, dtype=float)
    if corrected.shape != original.shape:
        raise ValueError(f"Constraint Layer returned {corrected.shape}; expected {original.shape}")
    if not np.isfinite(corrected).all():
        raise ValueError("Constraint Layer returned non-finite values")
    result = frame.copy()
    result[columns] = corrected
    return result, {"changed_rows": int(np.any(original != corrected, axis=1).sum()), **dict(metadata)}
