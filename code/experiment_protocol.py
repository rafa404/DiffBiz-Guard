"""Reusable experiment settings and diagnostics for the public evaluation.

The helpers in this module describe the fixed comparison protocol without
depending on private checkpoints, datasets, cloud orchestration, or notebooks.
They are suitable for rebuilding a local experiment driver around a caller's
frozen model and prepared tables.
"""

from __future__ import annotations

import copy
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence


GUIDANCE_DEFAULTS: dict[str, Any] = {
    "mode": "guided",
    "lam": 0.10,
    "exp": 0.5,
    "rms": True,
    "clip": 10.0,
    "clean": 8.0,
    "tol": 0.001,
    "q": 0.001,
    "soft": 0.20,
    "domain": 1.0,
}

HARPOON_STRENGTHS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.40)

RULE_SENSITIVITY: dict[str, dict[str, Any]] = {
    "no_rms": {"rms": False},
    "no_grad_clip": {"clip": None},
    "no_variance_scaling": {"exp": 0.0},
    "variance_scaling": {"exp": 1.0},
    "no_clean_clip": {"clean": None},
    "domain_tol_0005": {"tol": 0.0005},
    "domain_tol_005": {"tol": 0.005},
    "quantile_0005": {"q": 0.0005},
    "quantile_005": {"q": 0.005},
    "soft_weight_01": {"soft": 0.1},
    "soft_weight_05": {"soft": 0.5},
    "domain_weight_05": {"domain": 0.5},
    "domain_weight_2": {"domain": 2.0},
    "gradient_clip_5": {"clip": 5.0},
    "clean_clip_6": {"clean": 6.0},
}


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


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return value is True or str(value).strip().lower() in {"true", "hard", "yes", "1"}


def guidance_ablation_settings() -> dict[str, dict[str, Any]]:
    """Return the complete validation grid with independent copies."""

    variants: dict[str, dict[str, Any]] = {
        "unguided": {**GUIDANCE_DEFAULTS, "lam": 0.0},
        "guided": copy.deepcopy(GUIDANCE_DEFAULTS),
    }
    variants.update({
        f"harpoon_eta_{strength:.2f}": {**GUIDANCE_DEFAULTS, "mode": "harpoon", "lam": strength}
        for strength in HARPOON_STRENGTHS
    })
    variants.update({name: {**GUIDANCE_DEFAULTS, **changes} for name, changes in RULE_SENSITIVITY.items()})
    return variants


def rule_family(rule: Any, categorical_columns: Sequence[str] = ()) -> str:
    """Classify a registry rule for family-level validity diagnostics."""

    kind = str(_rule_value(rule, "rule_type", "kind", default=""))
    raw_columns = _rule_value(rule, "columns", "affected_columns", default=())
    columns = tuple(raw_columns.split("|") if isinstance(raw_columns, str) else raw_columns)
    categorical = set(categorical_columns)
    if kind == "integer":
        return "integer"
    if kind in {"category_numeric_map", "missing_flag", "target_order"} or (set(columns) & categorical and set(columns) - categorical):
        return "cross_type"
    if columns and set(columns) <= categorical:
        return "categorical"
    return "numerical"


def registry_diagnostics(
    rules: Iterable[Any],
    categorical_columns: Sequence[str] = (),
    train_violation_rates: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Create public rule-registry rows with family and guidance eligibility."""

    rates = train_violation_rates or {}
    rows = []
    for position, rule in enumerate(rules):
        identifier = str(_rule_value(rule, "rule_id", "name", default="unnamed"))
        kind = str(_rule_value(rule, "rule_type", "kind", default=""))
        raw_columns = _rule_value(rule, "columns", "affected_columns", default=())
        columns = tuple(raw_columns.split("|") if isinstance(raw_columns, str) else raw_columns)
        hard = _as_bool(_rule_value(rule, "hard", "hard_or_soft", default=True), default=True)
        differentiable = _as_bool(_rule_value(rule, "differentiable", default=False))
        category = str(_rule_value(rule, "provenance_category", "category", default="domain"))
        rows.append({
            "rule_id": identifier,
            "rule_type": kind,
            "columns": "|".join(columns),
            "hard": hard,
            "differentiable": differentiable,
            "provenance": category,
            "rule_family": rule_family(rule, categorical_columns),
            "execution_order": position,
            "measured_train_violation_rate": float(rates.get(identifier, float("nan"))),
            "guidance_eligible": bool(differentiable and kind in {"lower", "range", "less_equal", "sum_lower", "approx_equal"}),
            "repair_only": bool(not differentiable or kind in {"integer", "missing_flag", "category_numeric_map", "calendar_day", "target_order"}),
        })
    return rows


def select_harpoon_strength(records: Iterable[Mapping[str, Any]], contexts: Sequence[str] | None = None) -> tuple[Any, dict[str, Any]]:
    """Select the lowest validation score among complete contexts.

    The score is the locked descriptive trade-off: ``0.4 * raw_any + 0.3 *
    raw_hard + 0.3 * (1 - calibrated AUPRC)``.  Missing, failed, or incomplete
    rows stay in the denominator and cannot be selected.
    """

    import pandas as pd

    rows = []
    for raw in records:
        row = dict(raw)
        row.setdefault("status", "success")
        strength = row.get("strength", row.get("eta"))
        if strength is None:
            raise ValueError("each comparator record needs strength or eta")
        row["strength"] = float(strength)
        eligible = row["status"] == "success" and bool(row.get("hard_valid_release", False)) and all(key in row and row[key] is not None for key in ("raw_any", "raw_hard", "evaluation_auprc"))
        row["eligible"] = bool(eligible)
        if eligible:
            row["score"] = 0.4 * float(row["raw_any"]) + 0.3 * float(row["raw_hard"]) + 0.3 * (1.0 - float(row["evaluation_auprc"]))
        else:
            row["score"] = float("nan")
        rows.append(row)
    grid = pd.DataFrame(rows)
    if grid.empty:
        raise ValueError("no comparator records supplied")
    expected = len(contexts) if contexts is not None else int(grid.get("context", pd.Series(dtype=object)).nunique())
    if expected == 0:
        expected = int(grid["eligible"].groupby(grid["strength"]).sum().max()) if len(grid) else 0
    ranking = grid.groupby("strength", as_index=False).agg(
        score=("score", "mean"),
        seconds=("total_pipeline_seconds", "mean") if "total_pipeline_seconds" in grid else ("score", "size"),
        complete_contexts=("eligible", "sum"),
    )
    ranking["complete"] = ranking["complete_contexts"] == expected
    ranking = ranking.sort_values(["complete", "score", "seconds", "strength"], ascending=[False, True, True, True]).reset_index(drop=True)
    eligible = ranking[ranking["complete"]]
    if eligible.empty:
        raise RuntimeError("no guidance strength completed all requested validation contexts")
    selected = {"strength": float(eligible.iloc[0]["strength"]), "expected_contexts": expected, "selection": "complete-context mean score with runtime tie break"}
    return ranking, selected


def partition_overlap(
    membership: Any,
    split_column: str = "split",
    partition_column: str = "partition",
    key_column: str = "SK_ID_CURR",
) -> Any:
    """Compute pairwise key overlap across split partitions."""

    import pandas as pd

    required = {split_column, partition_column, key_column}
    missing = required - set(membership.columns)
    if missing:
        raise KeyError(f"membership is missing columns: {sorted(missing)}")
    groups: dict[tuple[Any, Any], set[Any]] = {}
    for key, group in membership.groupby([split_column, partition_column], dropna=False):
        if group[key_column].duplicated().any():
            raise ValueError(f"duplicate membership keys within {key}")
        groups[key] = set(group[key_column].tolist())
    rows = []
    for left, right in combinations(sorted(groups), 2):
        intersection = len(groups[left] & groups[right])
        if left[0] == right[0] and intersection:
            raise ValueError(f"partition leakage within split {left[0]}")
        union = len(groups[left] | groups[right])
        rows.append({
            "split_a": left[0],
            "partition_a": left[1],
            "split_b": right[0],
            "partition_b": right[1],
            "key": key_column,
            "unique_a": len(groups[left]),
            "unique_b": len(groups[right]),
            "intersection": intersection,
            "jaccard": intersection / max(union, 1),
        })
    return pd.DataFrame(rows)
