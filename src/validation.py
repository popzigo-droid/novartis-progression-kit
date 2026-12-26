"""Leakage-free patient-grouped cross-validation and domain-shift diagnostics."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def check_patient_disjoint(
    train_patients: Sequence[Any],
    val_patients: Sequence[Any],
    *,
    context: str = "fold",
) -> None:
    """Assert zero patient overlap between train and validation partitions."""
    train_set = set(train_patients)
    val_set = set(val_patients)
    if not train_set.isdisjoint(val_set):
        overlap = sorted(str(x) for x in train_set.intersection(val_set))
        sample = overlap[:5]
        raise ValueError(
            f"Patient leakage detected in {context}: {len(overlap)} overlapping IDs (sample={sample})"
        )


def _assign_quantile_bins(values: Sequence[float], n_bins: int) -> List[int]:
    if not values:
        return []
    if n_bins <= 1 or len(set(values)) <= 1:
        return [0] * len(values)
    sorted_vals = sorted(values)
    m = len(sorted_vals)
    cuts: List[float] = []
    for k in range(1, n_bins):
        pos = int(round((k * m) / float(n_bins)))
        pos = max(0, min(m - 1, pos))
        cuts.append(sorted_vals[pos])
    out: List[int] = []
    for v in values:
        b = 0
        for c in cuts:
            if v > c:
                b += 1
        out.append(b)
    return out


def landmark_survival_strata(
    events: Sequence[int],
    times: Sequence[float],
    study_types: Optional[Sequence[Any]] = None,
    *,
    n_time_bins: int = 4,
) -> List[Tuple[Any, int, int]]:
    """Build right-censoring aware strata keys: (study_type, event, time_bin)."""
    n = len(events)
    if len(times) != n:
        raise ValueError("events and times must have equal length")
    if study_types is not None and len(study_types) != n:
        raise ValueError("study_types must match events length")

    # Separate time quantile bins for events vs censored keeps censoring horizons balanced.
    ev_idxs = [i for i, e in enumerate(events) if int(e) == 1]
    cen_idxs = [i for i, e in enumerate(events) if int(e) == 0]
    time_bins = [0] * n
    for group_idxs in (ev_idxs, cen_idxs):
        if group_idxs:
            bins = _assign_quantile_bins([float(times[i]) for i in group_idxs], n_time_bins)
            for idx, b in zip(group_idxs, bins):
                time_bins[idx] = b

    strata: List[Tuple[Any, int, int]] = []
    for i in range(n):
        st = study_types[i] if study_types is not None else "ALL"
        strata.append((st, int(events[i]), time_bins[i]))
    return strata


def stratified_group_kfold(
    patient_ids: Sequence[Any],
    events: Sequence[int],
    times: Sequence[float],
    *,
    study_types: Optional[Sequence[Any]] = None,
    n_splits: int = 5,
    seed: int = 42,
    n_time_bins: int = 4,
) -> List[Tuple[List[int], List[int]]]:
    """Deterministic StratifiedGroupKFold guaranteeing 0 patient overlap across folds.

    Every row belonging to the same ``patient_id`` is assigned to the exact same fold.
    Each patient's stratification label uses their primary (earliest-event / max-event)
    record so duplicate longitudinal rows cannot split across folds.
    """
    n = len(patient_ids)
    if not (len(events) == n and len(times) == n):
        raise ValueError("patient_ids, events, and times must have equal length")
    if study_types is not None and len(study_types) != n:
        raise ValueError("study_types must match patient_ids length")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    # Collapse rows by unique patient_id.
    patient_rows: Dict[Any, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        patient_rows.setdefault(pid, []).append(idx)

    unique_pids = sorted(patient_rows.keys(), key=lambda x: str(x))
    if len(unique_pids) < n_splits:
        raise ValueError(
            f"Number of unique patients ({len(unique_pids)}) must be >= n_splits ({n_splits})"
        )

    p_events: List[int] = []
    p_times: List[float] = []
    p_studies: Optional[List[Any]] = [] if study_types is not None else None
    for pid in unique_pids:
        idxs = patient_rows[pid]
        ev = max(int(events[i]) for i in idxs)
        tm = min(float(times[i]) for i in idxs)
        p_events.append(ev)
        p_times.append(tm)
        if p_studies is not None and study_types is not None:
            p_studies.append(study_types[idxs[0]])

    p_strata = landmark_survival_strata(
        p_events, p_times, p_studies, n_time_bins=n_time_bins
    )

    rng = random.Random(seed)
    by_stratum: Dict[Tuple[Any, int, int], List[Any]] = {}
    for pid, st in zip(unique_pids, p_strata):
        by_stratum.setdefault(st, []).append(pid)

    # Sort strata largest-first for tight balance; shuffle deterministically inside each stratum.
    stratum_order = sorted(by_stratum.keys(), key=lambda k: (-len(by_stratum[k]), str(k)))
    fold_patient_counts = [0] * n_splits
    fold_stratum_counts: List[Dict[Tuple[Any, int, int], int]] = [{} for _ in range(n_splits)]
    patient_to_fold: Dict[Any, int] = {}

    for st in stratum_order:
        pids = list(by_stratum[st])
        rng.shuffle(pids)
        for pid in pids:
            # Choose fold with fewest patients in this stratum, breaking ties by total size then jitter.
            best_fold = min(
                range(n_splits),
                key=lambda f: (
                    fold_stratum_counts[f].get(st, 0),
                    fold_patient_counts[f],
                    rng.random(),
                ),
            )
            patient_to_fold[pid] = best_fold
            fold_patient_counts[best_fold] += 1
            fold_stratum_counts[best_fold][st] = fold_stratum_counts[best_fold].get(st, 0) + 1

    folds: List[Tuple[List[int], List[int]]] = []
    for f in range(n_splits):
        train_idx: List[int] = []
        val_idx: List[int] = []
        for idx, pid in enumerate(patient_ids):
            if patient_to_fold[pid] == f:
                val_idx.append(idx)
            else:
                train_idx.append(idx)
        check_patient_disjoint(
            [patient_ids[i] for i in train_idx],
            [patient_ids[i] for i in val_idx],
            context=f"fold_{f}",
        )
        folds.append((train_idx, val_idx))

    validate_folds(folds, patient_ids)
    return folds


def validate_folds(
    folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    patient_ids: Sequence[Any],
) -> None:
    """Verify full coverage, uniqueness of val assignment, and zero patient leakage."""
    n = len(patient_ids)
    seen_val_counts = [0] * n
    for f_idx, (train_idx, val_idx) in enumerate(folds):
        check_patient_disjoint(
            [patient_ids[i] for i in train_idx],
            [patient_ids[i] for i in val_idx],
            context=f"fold_{f_idx}",
        )
        if set(train_idx).intersection(set(val_idx)):
            raise ValueError(f"Row index overlap in fold_{f_idx}")
        if len(train_idx) + len(val_idx) != n:
            raise ValueError(f"Incomplete partition in fold_{f_idx}")
        for idx in val_idx:
            seen_val_counts[idx] += 1
    if any(c != 1 for c in seen_val_counts):
        raise ValueError("Every row must appear in validation exactly once across folds")


def _numeric_values(rows: Sequence[Mapping[str, Any]], col: str) -> Tuple[List[float], float]:
    vals: List[float] = []
    missing = 0
    for row in rows:
        raw = row.get(col)
        if raw is None or raw == "":
            missing += 1
            continue
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            missing += 1
            continue
        if math.isfinite(fv):
            vals.append(fv)
        else:
            missing += 1
    miss_rate = missing / float(len(rows)) if rows else 0.0
    return vals, miss_rate


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    mu = sum(vals) / float(len(vals))
    if len(vals) < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / float(len(vals) - 1)
    return mu, math.sqrt(max(0.0, var))


def detect_domain_shift_features(
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    *,
    smd_threshold: float = 0.25,
    missing_gap_threshold: float = 0.15,
) -> Dict[str, Dict[str, Any]]:
    """Diagnose covariate drift between observational train and mixed/interventional test.

    Flags:
      - ``zero_in_train_active_in_test``: e.g., trial-only therapy indicators (all 0 in train, >0 in test)
      - ``missingness_shift``: absolute missing-rate gap >= missing_gap_threshold
      - ``mean_shift``: |SMD| >= smd_threshold
    """
    report: Dict[str, Dict[str, Any]] = {}
    for col in feature_names:
        tr_vals, tr_miss = _numeric_values(train_rows, col)
        te_vals, te_miss = _numeric_values(test_rows, col)
        tr_mean, tr_std = _mean_std(tr_vals)
        te_mean, te_std = _mean_std(te_vals)

        tr_const_zero = bool(tr_vals) and all(v == 0.0 for v in tr_vals)
        te_has_nonzero = any(v != 0.0 for v in te_vals)
        zero_active_shift = tr_const_zero and te_has_nonzero

        pooled = math.sqrt(0.5 * (tr_std ** 2 + te_std ** 2))
        if pooled > 1e-12:
            smd = (te_mean - tr_mean) / pooled
        else:
            smd = 0.0 if abs(te_mean - tr_mean) <= 1e-12 else math.copysign(math.inf, te_mean - tr_mean)

        miss_gap = te_miss - tr_miss
        flags: List[str] = []
        if zero_active_shift:
            flags.append("zero_in_train_active_in_test")
        if abs(miss_gap) >= missing_gap_threshold:
            flags.append("missingness_shift")
        if math.isinf(smd) or abs(smd) >= smd_threshold:
            flags.append("mean_shift")

        report[col] = {
            "train_mean": tr_mean,
            "train_std": tr_std,
            "test_mean": te_mean,
            "test_std": te_std,
            "smd": smd,
            "train_missing_rate": tr_miss,
            "test_missing_rate": te_miss,
            "missing_gap": miss_gap,
            "zero_in_train_active_in_test": zero_active_shift,
            "flags": flags,
        }
    return report
