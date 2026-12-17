"""Compact validity, repair, fidelity, utility, and calibration metrics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def rule_violation_rates(rule_masks: Mapping[str, Any], hard_rules: Sequence[str]) -> dict[str, float]:
    import numpy as np

    if not rule_masks:
        return {"any_rule_violation_rate": 0.0, "hard_rule_violation_rate": 0.0, "soft_rule_violation_rate": 0.0}
    names = list(rule_masks)
    matrix = np.column_stack([np.asarray(rule_masks[name], dtype=bool) for name in names])
    hard_index = [index for index, name in enumerate(names) if name in set(hard_rules)]
    soft_index = [index for index, name in enumerate(names) if name not in set(hard_rules)]
    return {
        "any_rule_violation_rate": float(matrix.any(axis=1).mean()),
        "hard_rule_violation_rate": float(matrix[:, hard_index].any(axis=1).mean()) if hard_index else 0.0,
        "soft_rule_violation_rate": float(matrix[:, soft_index].any(axis=1).mean()) if soft_index else 0.0,
    }


def repair_burden(before: Any, after: Any) -> dict[str, float]:
    changed = before.astype("string").fillna("__MISSING__") != after.astype("string").fillna("__MISSING__")
    return {"modified_rows": int(changed.any(axis=1).sum()), "modified_cells": int(changed.to_numpy().sum()), "modified_row_rate": float(changed.any(axis=1).mean())}


def normalized_correction_magnitude(before: Any, after: Any, train_scale: Mapping[str, float]) -> dict[str, float]:
    import numpy as np
    import pandas as pd

    values = []
    for column in before.columns.intersection(after.columns):
        left = pd.to_numeric(before[column], errors="coerce")
        right = pd.to_numeric(after[column], errors="coerce")
        delta = (right - left).abs() / max(float(train_scale.get(column, 1.0)), 1e-12)
        values.extend(delta[np.isfinite(delta)].tolist())
    return {"mean": float(np.mean(values)) if values else 0.0, "p95": float(np.quantile(values, 0.95)) if values else 0.0, "max": float(np.max(values)) if values else 0.0}


def numerical_ks(real: Any, synthetic: Any, numerical_columns: Sequence[str]) -> float:
    import numpy as np
    import pandas as pd
    from scipy.stats import ks_2samp

    values = []
    for column in numerical_columns:
        left = pd.to_numeric(real[column], errors="coerce").dropna()
        right = pd.to_numeric(synthetic[column], errors="coerce").dropna()
        if len(left) and len(right):
            values.append(float(ks_2samp(left, right).statistic))
    return float(np.mean(values)) if values else float("nan")


def categorical_tvd(real: Any, synthetic: Any, categorical_columns: Sequence[str]) -> float:
    import numpy as np

    values = []
    for column in categorical_columns:
        p = real[column].astype("string").fillna("__MISSING__").value_counts(normalize=True)
        q = synthetic[column].astype("string").fillna("__MISSING__").value_counts(normalize=True)
        support = p.index.union(q.index)
        values.append(0.5 * float(np.abs(p.reindex(support, fill_value=0) - q.reindex(support, fill_value=0)).sum()))
    return float(np.mean(values)) if values else float("nan")


def numerical_correlation_error(real: Any, synthetic: Any, numerical_columns: Sequence[str]) -> float:
    import numpy as np

    if len(numerical_columns) < 2:
        return float("nan")
    left = real[list(numerical_columns)].corr().fillna(0).to_numpy()
    right = synthetic[list(numerical_columns)].corr().fillna(0).to_numpy()
    return float(np.abs(left - right).mean())


def target_prior_error(real_target: Any, synthetic_target: Any) -> float:
    return abs(float(real_target.mean()) - float(synthetic_target.mean()))


def brier_score(y_true: Any, probability: Any) -> float:
    import numpy as np

    return float(np.mean((np.asarray(probability) - np.asarray(y_true)) ** 2))


def expected_calibration_error(y_true: Any, probability: Any, bins: int = 10) -> float:
    import numpy as np

    y, p = np.asarray(y_true), np.asarray(probability)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        mask = (p >= edges[index]) & ((p <= edges[index + 1]) if index == bins - 1 else (p < edges[index + 1]))
        if mask.any():
            total += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return total


def c2st_auc(real_features: Any, synthetic_features: Any, seed: int = 2026) -> float:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    x = np.concatenate([real_features, synthetic_features], axis=0)
    y = np.concatenate([np.zeros(len(real_features)), np.ones(len(synthetic_features))])
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, stratify=y, random_state=seed)
    model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1).fit(x_train, y_train)
    return float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))


def release_yield(released_rows: int, proposal_rows: int) -> float:
    return float(released_rows) / max(int(proposal_rows), 1)


def classifier_utility(
    synthetic: Any,
    calibration: Any,
    evaluation: Any,
    target: str,
    feature_columns: Sequence[str],
    categorical_columns: Sequence[str] = (),
    seed: int = 2026,
    models: Sequence[str] = ("logistic", "random_forest"),
) -> list[dict[str, Any]]:
    """Evaluate classifier-based utility with train-only calibration.

    A classifier is fitted on the synthetic release, calibrated on a separate
    real calibration split, and evaluated on a held-out real table.  The model
    settings match the locked analysis: balanced logistic regression and a
    120-tree balanced-subspace random forest.
    """

    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    features = list(feature_columns)
    categories = set(categorical_columns)
    numerical = [column for column in features if column not in categories]
    categorical = [column for column in features if column in categories]
    transformers = []
    if numerical:
        transformers.append(("numerical", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numerical))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=5, max_categories=64)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore")
        transformers.append(("categorical", encoder, categorical))
    if not transformers:
        raise ValueError("feature_columns must contain at least one numerical or categorical feature")

    def labels(frame: Any) -> Any:
        values = frame[target]
        unique = sorted(values.dropna().unique().tolist())
        if len(unique) != 2:
            raise ValueError("classifier utility requires a binary target")
        return values.map({unique[0]: 0, unique[1]: 1}).to_numpy(dtype=int)

    def features_for(frame: Any) -> Any:
        output = frame[features].copy()
        for column in numerical:
            output[column] = pd.to_numeric(output[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for column in categorical:
            output[column] = output[column].astype("string").fillna("__MISSING__").astype(str)
        return output

    x_train, y_train = features_for(synthetic), labels(synthetic)
    x_cal, y_cal = features_for(calibration), labels(calibration)
    x_eval, y_eval = features_for(evaluation), labels(evaluation)
    if any(len(np.unique(values)) < 2 for values in (y_train, y_cal, y_eval)):
        raise ValueError("classifier utility requires two classes in synthetic, calibration, and evaluation tables")
    rows: list[dict[str, Any]] = []
    for name in models:
        if name == "logistic":
            classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=int(seed))
        elif name == "random_forest":
            classifier = RandomForestClassifier(
                n_estimators=120,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=2,
                random_state=int(seed),
            )
        else:
            raise ValueError(f"unsupported utility classifier: {name}")
        pipeline = make_pipeline(ColumnTransformer(transformers), classifier).fit(x_train, y_train)
        calibration_probability = np.clip(pipeline.predict_proba(x_cal)[:, 1], 1e-6, 1 - 1e-6)
        evaluation_probability = np.clip(pipeline.predict_proba(x_eval)[:, 1], 1e-6, 1 - 1e-6)
        logits = np.log(calibration_probability / (1.0 - calibration_probability)).reshape(-1, 1)
        platt = LogisticRegression(max_iter=1000).fit(logits, y_cal)
        calibrated = platt.predict_proba(np.log(evaluation_probability / (1.0 - evaluation_probability)).reshape(-1, 1))[:, 1]
        for calibration_name, probability in (("raw", evaluation_probability), ("calibrated", calibrated)):
            rows.append({
                "classifier": name,
                "calibration": calibration_name,
                "auprc": float(average_precision_score(y_eval, probability)),
                "auroc": float(roc_auc_score(y_eval, probability)),
                "f1": float(f1_score(y_eval, probability >= 0.5, zero_division=0)),
                "positive_recall": float(recall_score(y_eval, probability >= 0.5, zero_division=0)),
                "synthetic_rows": int(len(synthetic)),
                "evaluation_rows": int(len(evaluation)),
            })
    return rows


def class_conditional_fidelity(
    real: Any,
    synthetic: Any,
    target: str,
    numerical_columns: Sequence[str],
    categorical_columns: Sequence[str] = (),
    seed: int = 2026,
    cap: int = 800,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure class-matched C2ST and conditional feature/dependence fidelity.

    Each class is sampled equally from real and synthetic tables (at most 800
    rows per class by default).  The target is used only for matching and
    stratification, not as a discriminator feature.
    """

    import itertools
    import numpy as np
    import pandas as pd
    from scipy.stats import ks_2samp
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    classes = sorted(real[target].dropna().unique().tolist())
    if len(classes) != 2:
        raise ValueError("class-conditional fidelity currently requires a binary target")
    mapping = {classes[0]: 0, classes[1]: 1}
    real_labels = real[target].map(mapping).to_numpy(dtype=int)
    synthetic_labels = synthetic[target].map(mapping).to_numpy(dtype=int)
    per_class = min(int(cap), int((real_labels == 0).sum()), int((real_labels == 1).sum()))
    if per_class < 30 or min(int((synthetic_labels == c).sum()) for c in (0, 1)) < per_class:
        raise ValueError(f"class-matched fidelity requires {per_class} records per class in both tables")
    rng = np.random.default_rng(int(seed))
    real_indices = {c: rng.choice(np.flatnonzero(real_labels == c), per_class, replace=False) for c in (0, 1)}
    synthetic_indices = {c: rng.choice(np.flatnonzero(synthetic_labels == c), per_class, replace=False) for c in (0, 1)}
    numeric = list(numerical_columns)
    categorical = list(categorical_columns)
    groups = (("class_matched", (0, 1)), ("negative", (0,)), ("positive", (1,)))
    summary: list[dict[str, Any]] = []
    features: list[dict[str, Any]] = []

    def matrix(left: Any, right: Any) -> Any:
        combined = pd.concat([left[numeric + categorical], right[numeric + categorical]], ignore_index=True).copy()
        for column in numeric:
            combined[column] = pd.to_numeric(combined[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for column in categorical:
            combined[column] = combined[column].astype("string").fillna("__MISSING__")
        transforms = []
        if numeric:
            transforms.append(("numerical", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric))
        if categorical:
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=5, max_categories=64)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore")
            transforms.append(("categorical", encoder, categorical))
        encoded = ColumnTransformer(transforms).fit_transform(combined)
        return encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded, dtype=float)

    for group, selected_classes in groups:
        left = real.iloc[np.concatenate([real_indices[c] for c in selected_classes])].reset_index(drop=True)
        right = synthetic.iloc[np.concatenate([synthetic_indices[c] for c in selected_classes])].reset_index(drop=True)
        x = matrix(left, right)
        domain = np.concatenate([np.zeros(len(left), dtype=int), np.ones(len(right), dtype=int)])
        target_strata = np.concatenate([left[target].map(mapping).to_numpy(dtype=int), right[target].map(mapping).to_numpy(dtype=int)])
        strata = 2 * domain + target_strata
        try:
            train_index, test_index = train_test_split(np.arange(len(x)), test_size=0.3, stratify=strata, random_state=int(seed))
        except ValueError:
            train_index, test_index = train_test_split(np.arange(len(x)), test_size=0.3, stratify=domain, random_state=int(seed))
        discriminator = RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=int(seed),
        ).fit(x[train_index], domain[train_index])
        auc = float(roc_auc_score(domain[test_index], discriminator.predict_proba(x[test_index])[:, 1]))
        ks_values = []
        tvd_values = []
        for column in numeric:
            left_values = pd.to_numeric(left[column], errors="coerce").dropna()
            right_values = pd.to_numeric(right[column], errors="coerce").dropna()
            ks = float(ks_2samp(left_values, right_values).statistic) if len(left_values) and len(right_values) else float("nan")
            ks_values.append(ks)
            features.extend([
                {"group": group, "feature": column, "metric": "KS", "value": ks},
                {"group": group, "feature": column, "metric": "missing_rate_gap", "value": abs(float(left[column].isna().mean()) - float(right[column].isna().mean()))},
            ])
        for column in categorical:
            left_values = left[column].astype("string").fillna("__MISSING__").value_counts(normalize=True)
            right_values = right[column].astype("string").fillna("__MISSING__").value_counts(normalize=True)
            support = left_values.index.union(right_values.index)
            tvd = 0.5 * float(abs(left_values.reindex(support, fill_value=0) - right_values.reindex(support, fill_value=0)).sum())
            tvd_values.append(tvd)
            features.append({"group": group, "feature": column, "metric": "TVD", "value": tvd})
        if len(numeric) >= 2:
            left_corr = left[numeric].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
            right_corr = right[numeric].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
            difference = (left_corr - right_corr).abs().to_numpy()
            upper = difference[np.triu_indices(len(numeric), 1)]
            for i, j in zip(*np.triu_indices(len(numeric), 1)):
                features.append({"group": group, "feature": f"{numeric[i]}|{numeric[j]}", "metric": "spearman_gap", "value": float(difference[i, j])})
        else:
            upper = np.asarray([], dtype=float)
        selected_numeric = numeric[:10]
        third = []
        if len(selected_numeric) >= 3:
            left_rank = left[selected_numeric].apply(pd.to_numeric, errors="coerce").rank(pct=True).fillna(0.5) - 0.5
            right_rank = right[selected_numeric].apply(pd.to_numeric, errors="coerce").rank(pct=True).fillna(0.5) - 0.5
            for a, b, c in itertools.combinations(selected_numeric, 3):
                third.append(abs(float((left_rank[a] * left_rank[b] * left_rank[c]).mean() - (right_rank[a] * right_rank[b] * right_rank[c]).mean())))
        summary.append({
            "group": group,
            "c2st_auc": auc,
            "real_rows": int(len(left)),
            "synthetic_rows": int(len(right)),
            "mean_ks": float(np.nanmean(ks_values)) if ks_values else float("nan"),
            "mean_tvd": float(np.mean(tvd_values)) if tvd_values else float("nan"),
            "spearman_mae": float(np.nanmean(upper)) if len(upper) else float("nan"),
            "third_moment_mae": float(np.nanmean(third)) if third else float("nan"),
        })
    return summary, features


def computational_comparison(records: Sequence[Mapping[str, Any]]) -> Any:
    """Normalize measured method timings and release efficiency."""

    import pandas as pd

    result = pd.DataFrame(records).copy()
    if result.empty:
        return result
    for column in ("sampling_seconds", "projection_seconds", "repair_seconds", "filter_seconds"):
        if column not in result:
            result[column] = 0.0
    result["total_seconds"] = result[["sampling_seconds", "projection_seconds", "repair_seconds", "filter_seconds"]].fillna(0.0).sum(axis=1)
    if "released_rows" in result and "proposal_rows" in result:
        result["rows_per_second"] = result["released_rows"] / result["total_seconds"].clip(lower=1e-12)
        result["proposal_yield"] = result["released_rows"] / result["proposal_rows"].clip(lower=1)
    return result
