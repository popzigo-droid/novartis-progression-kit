"""Clinical oncology feature engineering and fit-inside-fold preprocessing.

Designed for Day-99 landmark survival prediction with zero target or post-landmark leakage.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DAY_LANDMARK_CAP = 99


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    m = len(xs)
    if m < 2:
        return 0.0
    mx = sum(xs) / float(m)
    my = sum(ys) / float(m)
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den > 1e-12 else 0.0


def aggregate_longitudinal_records(
    records: Sequence[Mapping[str, Any]],
    *,
    id_col: str = "USUBJID",
    day_col: str = "DAY",
    value_cols: Sequence[str] = (),
    landmark_day: int = DAY_LANDMARK_CAP,
    prefix: str = "",
) -> Tuple[Dict[Any, Dict[str, float]], Dict[str, int]]:
    """Aggregate longitudinal patient measurements strictly capped at <= landmark_day.

    Computes ``last``, ``first``, ``mean``, ``min``, ``max``, ``std``, ``count``,
    ``delta`` (last - first), ``velocity`` (delta / max(day_span, 1)), and OLS ``slope``.

    Returns ``(per_patient_features, audit_stats)`` where ``audit_stats`` records how
    many post-landmark rows were dropped by the anti-leakage guard.
    """
    grouped: Dict[Any, Dict[str, List[Tuple[float, float]]]] = {}
    dropped_post_landmark = 0
    dropped_missing_day = 0
    kept_rows = 0

    for row in records:
        pid = row.get(id_col)
        if pid is None:
            continue
        day = _to_float(row.get(day_col))
        if day is None:
            dropped_missing_day += 1
            continue
        if day > float(landmark_day):
            dropped_post_landmark += 1
            continue
        kept_rows += 1
        bucket = grouped.setdefault(pid, {col: [] for col in value_cols})
        for col in value_cols:
            v = _to_float(row.get(col))
            if v is not None:
                bucket[col].append((day, v))

    out: Dict[Any, Dict[str, float]] = {}
    p = f"{prefix}_" if prefix else ""
    for pid, col_map in grouped.items():
        feats: Dict[str, float] = {}
        for col in value_cols:
            pairs = sorted(col_map[col], key=lambda item: item[0])
            if not pairs:
                continue
            days = [d for d, _ in pairs]
            vals = [v for _, v in pairs]
            m = len(vals)
            mean_v = sum(vals) / float(m)
            var_v = (
                sum((v - mean_v) ** 2 for v in vals) / float(m - 1) if m > 1 else 0.0
            )
            first_v, last_v = vals[0], vals[-1]
            span = max(days[-1] - days[0], 1.0)
            delta_v = last_v - first_v
            feats[f"{p}{col}_count"] = float(m)
            feats[f"{p}{col}_first"] = first_v
            feats[f"{p}{col}_last"] = last_v
            feats[f"{p}{col}_mean"] = mean_v
            feats[f"{p}{col}_min"] = min(vals)
            feats[f"{p}{col}_max"] = max(vals)
            feats[f"{p}{col}_std"] = math.sqrt(max(0.0, var_v))
            feats[f"{p}{col}_delta"] = delta_v
            feats[f"{p}{col}_velocity"] = delta_v / span
            feats[f"{p}{col}_slope"] = _ols_slope(days, vals)
        out[pid] = feats

    stats = {
        "kept_rows": kept_rows,
        "dropped_post_landmark": dropped_post_landmark,
        "dropped_missing_day": dropped_missing_day,
    }
    return out, stats


def age_spline_basis(
    age: Optional[float],
    *,
    knots: Sequence[float] = (45.0, 55.0, 65.0, 75.0),
) -> Dict[str, Optional[float]]:
    """Nonlinear age transforms and truncated hinge splines (clinically interpretable)."""
    if age is None:
        out: Dict[str, Optional[float]] = {
            "age_centered": None,
            "age_sq": None,
            "age_log": None,
        }
        for k in knots:
            out[f"age_hinge_{int(k)}"] = None
        return out

    centered = (age - 60.0) / 10.0
    out = {
        "age_centered": centered,
        "age_sq": centered * centered,
        "age_log": math.log1p(max(0.0, age)),
    }
    for k in knots:
        out[f"age_hinge_{int(k)}"] = max(0.0, (age - k) / 10.0)
    return out


def add_clinical_domain_features(
    row: Mapping[str, Any],
    *,
    keep_raw: bool = True,
    exclude_shifted_from_sums: Tuple[str, ...] = ("THERAPY5",),
) -> Dict[str, Any]:
    """Derive clinical oncology features for a single patient row (zero target leakage).

    Creates:
      - Missingness flags for key biomarkers, tumor staging, performance, QoL, and vitals
      - ER/PR/HER2 receptor interactions (hormone positivity, discordance, HER2 x grade)
      - Tumor stage/grade ratios and products
      - Nonlinear age splines
      - Lab delta/velocity, vitals pulse pressure, BMI/weight velocity, QoL balance
      - Safe ``therapy_count`` excluding known domain-shifted columns (e.g., THERAPY5)
    """
    out: Dict[str, Any] = dict(row) if keep_raw else {}

    # Track explicit clinical missingness indicators.
    monitored_missing = (
        "ER_STATUS",
        "PR_STATUS",
        "HER2_STATUS",
        "TUMOR_STAGE",
        "TUMOR_GRADE",
        "ECOG_LAST",
        "BMI",
        "LAB_MARK_BASE",
        "LAB_MARK_LAST",
        "QOL_GLOBAL_LAST",
    )
    total_missing = 0
    for col in monitored_missing:
        val = _to_float(row.get(col))
        is_miss = 1.0 if val is None else 0.0
        out[f"{col.lower()}_missing"] = is_miss
        total_missing += int(is_miss)
    out["clinical_missing_count"] = float(total_missing)

    # Receptor / biomarker interactions.
    er = _to_float(row.get("ER_STATUS"))
    pr = _to_float(row.get("PR_STATUS"))
    her2 = _to_float(row.get("HER2_STATUS"))
    stage = _to_float(row.get("TUMOR_STAGE"))
    grade = _to_float(row.get("TUMOR_GRADE"))

    if er is not None and pr is not None:
        out["er_pr_sum"] = er + pr
        out["hr_positive"] = 1.0 if (er >= 0.5 or pr >= 0.5) else 0.0
        out["er_pr_discordance"] = abs(er - pr)
        out["er_x_pr"] = er * pr
    else:
        out["er_pr_sum"] = None
        out["hr_positive"] = None
        out["er_pr_discordance"] = None
        out["er_x_pr"] = None

    if er is not None and pr is not None and her2 is not None:
        out["receptor_burden"] = er + pr + her2
        out["triple_negative_proxy"] = 1.0 if (er < 0.5 and pr < 0.5 and her2 < 0.5) else 0.0
    else:
        out["receptor_burden"] = None
        out["triple_negative_proxy"] = None

    out["her2_x_grade"] = (her2 * grade) if (her2 is not None and grade is not None) else None
    out["hormone_x_stage"] = (
        out["hr_positive"] * stage
        if (out["hr_positive"] is not None and stage is not None)
        else None
    )

    # Stage & grade ratios/products.
    if stage is not None and grade is not None:
        out["stage_x_grade"] = stage * grade
        out["stage_to_grade_ratio"] = stage / max(grade, 0.5)
        out["advanced_high_grade_flag"] = 1.0 if (stage >= 3.0 and grade >= 3.0) else 0.0
    else:
        out["stage_x_grade"] = None
        out["stage_to_grade_ratio"] = None
        out["advanced_high_grade_flag"] = None

    # Safe therapy count excluding domain-shifted trial-only indicator(s) such as THERAPY5.
    therapy_sum = 0.0
    therapy_seen = 0
    for k in range(1, 6):
        t_col = f"THERAPY{k}"
        if t_col in exclude_shifted_from_sums:
            continue
        tv = _to_float(row.get(t_col))
        if tv is not None:
            therapy_sum += tv
            therapy_seen += 1
    out["therapy_core_count"] = therapy_sum if therapy_seen > 0 else None

    # Age nonlinear basis.
    age = _to_float(row.get("AGE"))
    out.update(age_spline_basis(age))

    # Lab delta / velocity and ratio features.
    lab_base = _to_float(row.get("LAB_MARK_BASE"))
    lab_last = _to_float(row.get("LAB_MARK_LAST"))
    lab_days = _to_float(row.get("LAB_DAYS_SPAN"))
    if lab_base is not None and lab_last is not None:
        lab_delta = lab_last - lab_base
        denom_days = max(lab_days, 1.0) if lab_days is not None else 90.0
        out["lab_mark_delta"] = lab_delta
        out["lab_mark_velocity"] = lab_delta / denom_days
        out["lab_mark_log_ratio"] = math.log((max(lab_last, 0.0) + 1.0) / (max(lab_base, 0.0) + 1.0))
    else:
        out["lab_mark_delta"] = None
        out["lab_mark_velocity"] = None
        out["lab_mark_log_ratio"] = None

    # Vital signs, ECOG, ECG, QoL longitudinal summaries if present.
    sysbp = _to_float(row.get("VS_SYSBP_LAST"))
    diabp = _to_float(row.get("VS_DIABP_LAST"))
    out["vs_pulse_pressure"] = (sysbp - diabp) if (sysbp is not None and diabp is not None) else None

    wt_base = _to_float(row.get("VS_WEIGHT_BASE"))
    wt_last = _to_float(row.get("VS_WEIGHT_LAST"))
    out["vs_weight_pct_change"] = (
        (wt_last - wt_base) / max(wt_base, 1.0)
        if (wt_base is not None and wt_last is not None)
        else None
    )

    ecog_base = _to_float(row.get("ECOG_BASE"))
    ecog_last = _to_float(row.get("ECOG_LAST"))
    out["ecog_delta"] = (
        ecog_last - ecog_base if (ecog_base is not None and ecog_last is not None) else None
    )

    qtc_base = _to_float(row.get("ECG_QTC_BASE"))
    qtc_last = _to_float(row.get("ECG_QTC_LAST"))
    out["ecg_qtc_delta"] = (
        qtc_last - qtc_base if (qtc_base is not None and qtc_last is not None) else None
    )

    qol_func = _to_float(row.get("QOL_FUNC_LAST"))
    qol_symp = _to_float(row.get("QOL_SYMP_LAST"))
    out["qol_net_score"] = (
        qol_func - qol_symp if (qol_func is not None and qol_symp is not None) else None
    )

    qol_g_base = _to_float(row.get("QOL_GLOBAL_BASE"))
    qol_g_last = _to_float(row.get("QOL_GLOBAL_LAST"))
    out["qol_global_delta"] = (
        qol_g_last - qol_g_base if (qol_g_base is not None and qol_g_last is not None) else None
    )

    # Composite clinical burden index (unsupervised heuristic ratio, no target used).
    if stage is not None and ecog_last is not None and out["lab_mark_velocity"] is not None:
        out["burden_x_ecog"] = stage * (1.0 + max(0.0, ecog_last))
    else:
        out["burden_x_ecog"] = None

    return out


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    m = len(sorted_vals)
    if m == 0:
        return 0.0
    if m == 1:
        return sorted_vals[0]
    pos = q * (m - 1)
    lo = int(math.floor(pos))
    hi = min(m - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class ClinicalPreprocessor:
    """Strictly fit-inside-fold imputer, winsorizer, variance filter, and z-scaler."""

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        winsor_low: float = 0.01,
        winsor_high: float = 0.99,
        max_abs_z: float = 5.0,
        drop_constant: bool = True,
        min_std: float = 1e-8,
        add_missing_indicators: bool = False,
    ) -> None:
        self.input_features = list(feature_names)
        self.winsor_low = winsor_low
        self.winsor_high = winsor_high
        self.max_abs_z = max_abs_z
        self.drop_constant = drop_constant
        self.min_std = min_std
        self.add_missing_indicators = add_missing_indicators

        self.medians_: Dict[str, float] = {}
        self.low_caps_: Dict[str, float] = {}
        self.high_caps_: Dict[str, float] = {}
        self.means_: Dict[str, float] = {}
        self.stds_: Dict[str, float] = {}
        self.active_features_: List[str] = []
        self.dropped_constant_: List[str] = []
        self.missing_ind_features_: List[str] = []
        self.output_features_: List[str] = []
        self.n_fit_rows_: int = 0
        self._fitted: bool = False

    def fit(self, train_rows: Sequence[Mapping[str, Any]]) -> "ClinicalPreprocessor":
        if not train_rows:
            raise ValueError("ClinicalPreprocessor.fit requires non-empty train_rows")

        self.medians_.clear()
        self.low_caps_.clear()
        self.high_caps_.clear()
        self.means_.clear()
        self.stds_.clear()
        self.active_features_.clear()
        self.dropped_constant_.clear()
        self.missing_ind_features_.clear()

        for col in self.input_features:
            raw_vals: List[float] = []
            has_missing = False
            for row in train_rows:
                v = _to_float(row.get(col))
                if v is None:
                    has_missing = True
                else:
                    raw_vals.append(v)

            if not raw_vals:
                if self.drop_constant:
                    self.dropped_constant_.append(col)
                    continue
                med = 0.0
                lo_cap = 0.0
                hi_cap = 0.0
            else:
                sorted_vals = sorted(raw_vals)
                med = _quantile(sorted_vals, 0.5)
                lo_cap = _quantile(sorted_vals, self.winsor_low)
                hi_cap = _quantile(sorted_vals, self.winsor_high)

            filled_clipped: List[float] = []
            for row in train_rows:
                v = _to_float(row.get(col))
                if v is None:
                    v = med
                v = max(lo_cap, min(hi_cap, v))
                filled_clipped.append(v)

            mu = sum(filled_clipped) / float(len(filled_clipped))
            var = (
                sum((x - mu) ** 2 for x in filled_clipped) / float(len(filled_clipped))
            )
            sd = math.sqrt(max(0.0, var))

            if self.drop_constant and sd <= self.min_std:
                self.dropped_constant_.append(col)
                continue

            self.medians_[col] = med
            self.low_caps_[col] = lo_cap
            self.high_caps_[col] = hi_cap
            self.means_[col] = mu
            self.stds_[col] = sd if sd > self.min_std else 1.0
            self.active_features_.append(col)
            if self.add_missing_indicators and has_missing:
                self.missing_ind_features_.append(col)

        self.output_features_ = list(self.active_features_) + [
            f"{c}__isna" for c in self.missing_ind_features_
        ]
        self.n_fit_rows_ = len(train_rows)
        self._fitted = True
        return self

    def transform(self, rows: Sequence[Mapping[str, Any]]) -> List[List[float]]:
        if not self._fitted:
            raise RuntimeError("ClinicalPreprocessor must be fit before calling transform")
        out: List[List[float]] = []
        max_z = self.max_abs_z
        for row in rows:
            vec: List[float] = []
            miss_flags: Dict[str, float] = {}
            for col in self.active_features_:
                raw = _to_float(row.get(col))
                if raw is None:
                    miss_flags[col] = 1.0
                    v = self.medians_[col]
                else:
                    miss_flags[col] = 0.0
                    v = raw
                v = max(self.low_caps_[col], min(self.high_caps_[col], v))
                z = (v - self.means_[col]) / self.stds_[col]
                if max_z > 0:
                    z = max(-max_z, min(max_z, z))
                vec.append(z)
            for col in self.missing_ind_features_:
                vec.append(miss_flags[col])
            out.append(vec)
        return out

    def fit_transform(self, train_rows: Sequence[Mapping[str, Any]]) -> List[List[float]]:
        return self.fit(train_rows).transform(train_rows)
