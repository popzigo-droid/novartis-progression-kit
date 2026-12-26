"""Offline right-censored clinical oncology benchmark (zero external dependencies).

Demonstrates strict Day-99 landmark anti-leakage filtering, patient-disjoint 5-fold
StratifiedGroupKFold CV, study-type domain shift safeguards (THERAPY5), and
Before (raw baseline) vs After (engineered + calibrated ensemble) metric gains.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    DAY_LANDMARK_CAP,
    ClinicalPreprocessor,
    add_clinical_domain_features,
    aggregate_longitudinal_records,
)
from src.metrics import (  # noqa: E402
    brier_score_ipcw,
    domain_stratified_c_index,
    evaluate_landmark_risk,
    expected_calibration_error,
    harrell_c_index,
    integrated_brier_score,
    pr_auc_score,
    roc_auc_score,
)
from src.models import (  # noqa: E402
    CoxPHRidgeModel,
    IsotonicCalibrator,
    LogisticHorizonRiskModel,
    PlattCalibrator,
    RankSafeDomainShiftAdapter,
    RidgeTimeProxyModel,
    WeightedBlendEnsemble,
    validate_and_write_submission,
)
from src.validation import (  # noqa: E402
    detect_domain_shift_features,
    stratified_group_kfold,
    validate_folds,
)

HORIZON_DAY = 365.0
IBS_HORIZONS = (180.0, 270.0, 365.0, 540.0, 730.0)
RAW_FEATURES = [
    "AGE",
    "BMI",
    "ER_STATUS",
    "PR_STATUS",
    "HER2_STATUS",
    "TUMOR_STAGE",
    "TUMOR_GRADE",
    "THERAPY1",
    "THERAPY2",
    "THERAPY3",
    "THERAPY4",
    "THERAPY5",
    "LAB_MARK_BASE",
    "ECOG_BASE",
    "QOL_GLOBAL_BASE",
]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def generate_synthetic_cohort(
    n_patients: int = 1200,
    *,
    seed: int = 2027,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate realistic synthetic Day-99 landmark breast cancer progression data.

    Returns ``(baseline_rows, longitudinal_records, shifted_test_rows)``:
      - ``baseline_rows``: observational registry (STUDYTYPE=2), THERAPY5 strictly 0.
      - ``longitudinal_records``: lab/ECOG/QoL/vital visits up to Day 99 PLUS
        deliberate post-landmark (>99 day) records to verify anti-leakage capping.
      - ``shifted_test_rows``: held-out mixed cohort with STUDYTYPE=1 (interventional,
        THERAPY5 active!) and STUDYTYPE=2 (observational).
    """
    rng = random.Random(seed)
    baseline_rows: List[Dict[str, Any]] = []
    longitudinal_records: List[Dict[str, Any]] = []
    shifted_test_rows: List[Dict[str, Any]] = []

    def make_patient(idx: int, study_type: int, is_test: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        pid = f"{idx:016x}" if not is_test else f"t{idx:015x}"
        age = _clamp(rng.gauss(59.0 + (2.0 if study_type == 1 else 0.0), 11.0), 28.0, 88.0)
        bmi = _clamp(rng.gauss(26.5, 4.8), 16.5, 45.0)
        er = 1.0 if rng.random() < (0.86 if study_type == 1 else 0.80) else 0.0
        pr = 1.0 if rng.random() < (0.72 if er > 0.5 else 0.25) else 0.0
        her2 = 1.0 if rng.random() < 0.14 else 0.0
        stage = float(rng.choices([1, 2, 3, 4], weights=[0.12, 0.28, 0.36, 0.24])[0])
        grade = float(rng.choices([1, 2, 3], weights=[0.20, 0.48, 0.32])[0])

        t1 = 1.0 if rng.random() < 0.55 else 0.0
        t2 = 1.0 if rng.random() < 0.35 else 0.0
        t3 = 1.0 if rng.random() < 0.25 else 0.0
        t4 = 1.0 if rng.random() < 0.15 else 0.0
        # Crucial domain shift mirroring real trial vs registry differences.
        t5 = (1.0 if rng.random() < 0.38 else 0.0) if study_type == 1 else 0.0

        lab_base = math.exp(rng.gauss(3.1 + 0.18 * (stage - 2.5), 0.45))
        ecog_base = float(rng.choices([0, 1, 2], weights=[0.52, 0.38, 0.10])[0])
        qol_g_base = _clamp(rng.gauss(66.0 - 5.0 * ecog_base, 14.0), 10.0, 100.0)
        qol_func_last = _clamp(rng.gauss(70.0 - 6.0 * ecog_base, 14.0), 5.0, 100.0)
        qol_symp_base = _clamp(rng.gauss(28.0 + 7.0 * ecog_base, 12.0), 0.0, 95.0)
        wt_base = _clamp(bmi * 2.7 + rng.gauss(0.0, 5.0), 42.0, 130.0)
        sysbp = _clamp(rng.gauss(126.0, 14.0), 90.0, 175.0)
        diabp = _clamp(sysbp - rng.gauss(48.0, 9.0), 55.0, 105.0)
        qtc_base = _clamp(rng.gauss(418.0, 18.0), 360.0, 480.0)

        # Latent true progression risk driven by clinical nonlinearities & dynamics.
        age_risk = 0.03 * max(0.0, age - 65.0) + 0.002 * ((age - 55.0) ** 2) / 10.0
        latent_prog = rng.gauss(0.0, 0.75)
        true_lab_slope = 0.006 * stage + 0.015 * latent_prog + rng.gauss(0.0, 0.008)
        true_ecog_delta = 1.0 if (latent_prog > 0.7 and rng.random() < 0.65) else (-1.0 if (latent_prog < -0.9 and ecog_base > 0) else 0.0)
        true_qol_delta = -10.0 * latent_prog - 3.5 * true_ecog_delta + rng.gauss(0.0, 6.0)
        true_wt_delta = -2.2 * latent_prog + rng.gauss(0.0, 1.5)
        true_qtc_delta = 8.0 * max(0.0, latent_prog) + rng.gauss(0.0, 5.0)

        hr_pos = 1.0 if (er >= 0.5 or pr >= 0.5) else 0.0
        missing_informative = rng.random() < 0.14
        eta_true = (
            0.55 * (stage - 2.5)
            + 0.35 * (grade - 2.0)
            + 0.45 * (stage >= 3.0 and grade >= 3.0)
            - 0.60 * hr_pos
            + 0.42 * her2 * (grade - 1.5)
            + 0.32 * abs(er - pr)
            + 0.28 * ecog_base
            + 0.35 * true_ecog_delta
            + 0.85 * math.tanh(true_lab_slope * 40.0)
            + 0.28 * age_risk
            - 0.020 * true_qol_delta
            + (0.28 if missing_informative else 0.0)
            + (0.12 if study_type == 1 else 0.0)
            + 0.35 * latent_prog
        )

        # Weibull-like event time strictly > Day 99 landmark.
        u = max(1e-6, min(1.0 - 1e-6, rng.random()))
        base_scale = 520.0
        event_duration = base_scale * ((-math.log(u)) / math.exp(eta_true)) ** 0.72
        event_day = DAY_LANDMARK_CAP + max(1.0, event_duration)

        # Independent right censoring.
        censor_day = DAY_LANDMARK_CAP + rng.expovariate(1.0 / 680.0)
        observed_day = min(event_day, censor_day)
        observed_event = 1 if event_day <= censor_day else 0

        # Longitudinal visits inside landmark [0..99] plus intentional leaky visits (>99).
        visit_days = [0.0, 30.0, 62.0, 94.0]
        recs: List[Dict[str, Any]] = []
        for vd in visit_days:
            lab_val = max(0.5, lab_base * math.exp(true_lab_slope * vd + rng.gauss(0.0, 0.08)))
            qol_val = _clamp(qol_g_base + (true_qol_delta * (vd / 94.0)) + rng.gauss(0.0, 4.0), 5.0, 100.0)
            wt_val = _clamp(wt_base + (true_wt_delta * (vd / 94.0)) + rng.gauss(0.0, 0.8), 40.0, 135.0)
            ecog_val = ecog_base if vd < 50.0 else _clamp(ecog_base + true_ecog_delta, 0.0, 3.0)
            recs.append(
                {
                    "USUBJID": pid,
                    "DAY": vd,
                    "LAB_MARK": lab_val,
                    "QOL_GLOBAL": qol_val,
                    "VS_WEIGHT": wt_val,
                    "ECOG": ecog_val,
                }
            )
        # Deliberate post-landmark noise rows (>99) to test strict anti-leakage filter.
        if rng.random() < 0.25:
            recs.append(
                {
                    "USUBJID": pid,
                    "DAY": 128.0,
                    "LAB_MARK": lab_base * (4.0 if observed_event == 1 else 0.3),
                    "QOL_GLOBAL": 15.0 if observed_event == 1 else 90.0,
                    "VS_WEIGHT": wt_base - (10.0 if observed_event == 1 else 0.0),
                    "ECOG": 3.0 if observed_event == 1 else 0.0,
                }
            )

        lab_last_94 = max(0.5, lab_base * math.exp(true_lab_slope * 94.0 + rng.gauss(0.0, 0.06)))
        row: Dict[str, Any] = {
            "USUBJID": pid,
            "STUDYTYPE": study_type,
            "PROGRESS": observed_event,
            "PROGRESSDAY": observed_day,
            "AGE": age,
            "BMI": None if (rng.random() < 0.08) else bmi,
            "ER_STATUS": None if missing_informative and rng.random() < 0.5 else er,
            "PR_STATUS": None if missing_informative and rng.random() < 0.5 else pr,
            "HER2_STATUS": None if rng.random() < 0.06 else her2,
            "TUMOR_STAGE": stage,
            "TUMOR_GRADE": None if rng.random() < 0.07 else grade,
            "THERAPY1": t1,
            "THERAPY2": t2,
            "THERAPY3": t3,
            "THERAPY4": t4,
            "THERAPY5": t5,
            "LAB_MARK_BASE": lab_base,
            "LAB_MARK_LAST": lab_last_94,
            "LAB_DAYS_SPAN": 94.0,
            "ECOG_BASE": ecog_base,
            "ECOG_LAST": _clamp(ecog_base + true_ecog_delta, 0.0, 3.0),
            "QOL_GLOBAL_BASE": qol_g_base,
            "QOL_GLOBAL_LAST": _clamp(qol_g_base + true_qol_delta, 5.0, 100.0),
            "QOL_FUNC_LAST": qol_func_last,
            "QOL_SYMP_LAST": _clamp(qol_symp_base - 0.5 * true_qol_delta, 0.0, 95.0),
            "VS_SYSBP_LAST": sysbp,
            "VS_DIABP_LAST": diabp,
            "VS_WEIGHT_BASE": wt_base,
            "VS_WEIGHT_LAST": _clamp(wt_base + true_wt_delta, 40.0, 135.0),
            "ECG_QTC_BASE": qtc_base,
            "ECG_QTC_LAST": _clamp(qtc_base + true_qtc_delta, 360.0, 510.0),
        }
        return row, recs

    # Train/CV cohort mimics observational registry (STUDYTYPE=2) + small study1 control slice.
    for i in range(n_patients):
        st = 2 if i < int(n_patients * 0.72) else 1
        row, recs = make_patient(i, st, is_test=False)
        # Keep THERAPY5 strictly zero in train to replicate the real covariate shift.
        row["THERAPY5"] = 0.0
        baseline_rows.append(row)
        longitudinal_records.extend(recs)

    # Shifted test cohort mixes STUDYTYPE=2 and active-THERAPY5 STUDYTYPE=1.
    for j in range(420):
        st = 1 if j < 180 else 2
        row, _ = make_patient(j, st, is_test=True)
        shifted_test_rows.append(row)

    return baseline_rows, longitudinal_records, shifted_test_rows


def _build_engineered_rows(
    baseline_rows: List[Dict[str, Any]],
    longitudinal_records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, int]]:
    agg_map, audit_stats = aggregate_longitudinal_records(
        longitudinal_records,
        id_col="USUBJID",
        day_col="DAY",
        value_cols=("LAB_MARK", "QOL_GLOBAL", "VS_WEIGHT", "ECOG"),
        landmark_day=DAY_LANDMARK_CAP,
        prefix="L99",
    )
    meta_exclude = {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
    engineered: List[Dict[str, Any]] = []
    feat_set = set()
    for row in baseline_rows:
        merged = dict(row)
        merged.update(agg_map.get(row["USUBJID"], {}))
        eng = add_clinical_domain_features(merged, keep_raw=True)
        engineered.append(eng)
        for k in eng:
            if k not in meta_exclude:
                feat_set.add(k)
    return engineered, sorted(feat_set), audit_stats


def _known_binary_subset(
    times: List[float],
    events: List[int],
    scores: List[float],
    horizon: float,
) -> Tuple[List[int], List[float]]:
    y_bin: List[int] = []
    s_bin: List[float] = []
    for t_i, e_i, sc in zip(times, events, scores):
        if t_i <= horizon and e_i == 1:
            y_bin.append(1)
            s_bin.append(sc)
        elif t_i > horizon:
            y_bin.append(0)
            s_bin.append(sc)
    return y_bin, s_bin


def run_benchmark(output_dir: Path | None = None) -> Dict[str, Any]:
    out_dir = output_dir or (ROOT / "artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows, long_recs, shifted_test = generate_synthetic_cohort(n_patients=1200, seed=2027)
    eng_rows, eng_features, long_audit = _build_engineered_rows(raw_rows, long_recs)
    shift_report = detect_domain_shift_features(raw_rows, shifted_test, RAW_FEATURES)
    shifted_flags = {k: v["flags"] for k, v in shift_report.items() if v["flags"]}

    patient_ids = [r["USUBJID"] for r in raw_rows]
    events = [int(r["PROGRESS"]) for r in raw_rows]
    times = [float(r["PROGRESSDAY"]) for r in raw_rows]
    study_types = [int(r["STUDYTYPE"]) for r in raw_rows]

    folds = stratified_group_kfold(
        patient_ids, events, times, study_types=study_types, n_splits=5, seed=42
    )
    validate_folds(folds, patient_ids)

    n = len(raw_rows)
    oof_base_risk = [0.0] * n
    oof_base_prob = [0.0] * n
    oof_cox_risk = [0.0] * n
    oof_cox_prob = [0.0] * n
    oof_cox_prob_mat: List[List[float]] = [[0.0] * len(IBS_HORIZONS) for _ in range(n)]
    oof_log_logit = [0.0] * n
    oof_log_prob = [0.0] * n
    oof_blend_risk = [0.0] * n
    oof_blend_platt_prob = [0.0] * n
    oof_blend_iso_prob = [0.0] * n

    fold_base_c: List[float] = []
    fold_blend_c: List[float] = []
    fold_blend_ds_c: List[float] = []
    dropped_const_union = set()

    for tr_idx, va_idx in folds:
        tr_raw = [raw_rows[i] for i in tr_idx]
        va_raw = [raw_rows[i] for i in va_idx]
        tr_eng = [eng_rows[i] for i in tr_idx]
        va_eng = [eng_rows[i] for i in va_idx]
        tr_t = [times[i] for i in tr_idx]
        tr_e = [events[i] for i in tr_idx]
        va_t = [times[i] for i in va_idx]
        va_e = [events[i] for i in va_idx]
        va_st = [study_types[i] for i in va_idx]

        # BEFORE: Raw unengineered baseline (median-imputed raw features + Ridge time proxy).
        prep_raw = ClinicalPreprocessor(RAW_FEATURES, winsor_low=0.0, winsor_high=1.0, max_abs_z=10.0)
        X_tr_raw = prep_raw.fit_transform(tr_raw)
        X_va_raw = prep_raw.transform(va_raw)
        base_model = RidgeTimeProxyModel(l2_reg=80.0).fit(X_tr_raw, tr_t)
        va_base_r = base_model.predict_risk(X_va_raw)
        tr_base_r = base_model.predict_risk(X_tr_raw)

        # Uncalibrated baseline probability via raw sigmoid of unscaled standardized risk (shows calibration gap).
        r_mu = sum(tr_base_r) / float(len(tr_base_r))
        r_sd = max(1e-6, math.sqrt(sum((r - r_mu) ** 2 for r in tr_base_r) / float(len(tr_base_r))))
        va_base_p = [1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 2.2 * ((r - r_mu) / r_sd))))) for r in va_base_r]

        # AFTER: Fit-inside-fold engineered preprocessor + domain-shift safe scaling.
        prep_eng = ClinicalPreprocessor(
            eng_features, winsor_low=0.01, winsor_high=0.99, max_abs_z=4.5, add_missing_indicators=True
        )
        X_tr_eng = prep_eng.fit_transform(tr_eng)
        X_va_eng = prep_eng.transform(va_eng)
        dropped_const_union.update(prep_eng.dropped_constant_)

        cox_model = CoxPHRidgeModel(l2_reg=25.0, max_iter=35).fit(X_tr_eng, tr_t, tr_e)
        tr_cox_r = cox_model.predict_risk(X_tr_eng)
        va_cox_r = cox_model.predict_risk(X_va_eng)
        va_cox_p = cox_model.predict_event_prob(X_va_eng, HORIZON_DAY)
        horizon_cols = [cox_model.predict_event_prob(X_va_eng, h) for h in IBS_HORIZONS]
        va_cox_mat = [
            [horizon_cols[col_i][row_i] for col_i in range(len(IBS_HORIZONS))]
            for row_i in range(len(X_va_eng))
        ]

        log_model = LogisticHorizonRiskModel(l2_reg=25.0).fit_survival(
            X_tr_eng, tr_t, tr_e, HORIZON_DAY
        )
        tr_log_z = log_model.predict_logit(X_tr_eng)
        va_log_z = log_model.predict_logit(X_va_eng)
        va_log_p = log_model.predict_proba(X_va_eng)

        blender = WeightedBlendEnsemble({"cox": 0.70, "logistic": 0.30}, mode="zscore")
        va_blend_r = blender.blend({"cox": va_cox_r, "logistic": va_log_z})
        tr_blend_r = blender.blend({"cox": tr_cox_r, "logistic": tr_log_z})

        # Strictly fit calibrators inside the training fold using known-status binary subset.
        y_tr_bin, s_tr_bin = _known_binary_subset(tr_t, tr_e, tr_blend_r, HORIZON_DAY)
        platt = PlattCalibrator(l2_reg=1e-2).fit(s_tr_bin, y_tr_bin)
        iso = IsotonicCalibrator().fit(s_tr_bin, y_tr_bin)
        va_platt_p = platt.transform(va_blend_r)
        va_iso_p = iso.transform(va_blend_r)

        fold_base_c.append(harrell_c_index(va_t, va_base_r, va_e))
        fold_blend_c.append(harrell_c_index(va_t, va_blend_r, va_e))
        fold_blend_ds_c.append(domain_stratified_c_index(va_t, va_blend_r, va_e, va_st))

        for k, global_i in enumerate(va_idx):
            oof_base_risk[global_i] = va_base_r[k]
            oof_base_prob[global_i] = va_base_p[k]
            oof_cox_risk[global_i] = va_cox_r[k]
            oof_cox_prob[global_i] = va_cox_p[k]
            oof_cox_prob_mat[global_i] = va_cox_mat[k]
            oof_log_logit[global_i] = va_log_z[k]
            oof_log_prob[global_i] = va_log_p[k]
            oof_blend_risk[global_i] = va_blend_r[k]
            oof_blend_platt_prob[global_i] = va_platt_p[k]
            oof_blend_iso_prob[global_i] = va_iso_p[k]

    base_summary = evaluate_landmark_risk(
        times,
        events,
        oof_base_risk,
        study_types=study_types,
        train_times=times,
        train_events=events,
        event_probs_at_horizon=oof_base_prob,
        horizon=HORIZON_DAY,
    )
    cox_summary = evaluate_landmark_risk(
        times,
        events,
        oof_cox_risk,
        study_types=study_types,
        train_times=times,
        train_events=events,
        event_probs_at_horizon=oof_cox_prob,
        horizon=HORIZON_DAY,
    )
    blend_platt_summary = evaluate_landmark_risk(
        times,
        events,
        oof_blend_risk,
        study_types=study_types,
        train_times=times,
        train_events=events,
        event_probs_at_horizon=oof_blend_platt_prob,
        horizon=HORIZON_DAY,
    )
    y_all_bin, p_iso_bin = _known_binary_subset(times, events, oof_blend_iso_prob, HORIZON_DAY)
    iso_ece = expected_calibration_error(y_all_bin, p_iso_bin, n_bins=10)
    iso_brier = brier_score_ipcw(times, events, times, events, oof_blend_iso_prob, HORIZON_DAY)

    # Integrated Brier Score across horizons for baseline vs CoxPH.
    base_prob_mat = [
        [min(0.99, max(0.01, oof_base_prob[i] * (h / HORIZON_DAY))) for h in IBS_HORIZONS]
        for i in range(n)
    ]
    base_ibs = integrated_brier_score(times, events, times, events, base_prob_mat, IBS_HORIZONS)
    cox_ibs = integrated_brier_score(times, events, times, events, oof_cox_prob_mat, IBS_HORIZONS)

    # Demonstrate RankSafeDomainShiftAdapter on shifted test cohort and write submission check.
    adapter = RankSafeDomainShiftAdapter().fit_reference(raw_rows, RAW_FEATURES, oof_blend_risk)
    sanitized_test = adapter.sanitize_rows(shifted_test)
    eng_test = [add_clinical_domain_features(r, keep_raw=True) for r in sanitized_test]
    full_prep = ClinicalPreprocessor(
        eng_features, winsor_low=0.01, winsor_high=0.99, max_abs_z=4.5, add_missing_indicators=True
    )
    X_full_tr = full_prep.fit_transform(eng_rows)
    X_full_te = full_prep.transform(eng_test)
    final_cox = CoxPHRidgeModel(l2_reg=25.0).fit(X_full_tr, times, events)
    final_log = LogisticHorizonRiskModel(l2_reg=25.0).fit_survival(
        X_full_tr, times, events, HORIZON_DAY
    )
    final_blender = WeightedBlendEnsemble({"cox": 0.70, "logistic": 0.30}, mode="zscore")
    test_preds = adapter.stabilize_scores(
        final_blender.blend(
            {
                "cox": final_cox.predict_risk(X_full_te),
                "logistic": final_log.predict_logit(X_full_te),
            }
        )
    )
    sub_path = validate_and_write_submission(
        [r["USUBJID"] for r in shifted_test],
        test_preds,
        out_dir / "sample_submission_check.csv",
    )

    results: Dict[str, Any] = {
        "n_patients": n,
        "event_rate": sum(events) / float(n),
        "n_splits": 5,
        "patient_overlap": 0,
        "longitudinal_audit": long_audit,
        "n_raw_features": len(RAW_FEATURES),
        "n_engineered_features": len(eng_features),
        "dropped_constant_features": sorted(dropped_const_union),
        "domain_shift_flagged": shifted_flags,
        "before_raw_baseline": {
            **base_summary,
            "ibs_180_730": base_ibs,
            "fold_c_index_mean": statistics.mean(fold_base_c),
            "fold_c_index_std": statistics.stdev(fold_base_c),
        },
        "after_cox_only": {
            **cox_summary,
            "ibs_180_730": cox_ibs,
        },
        "after_calibrated_ensemble": {
            **blend_platt_summary,
            "isotonic_ece": iso_ece,
            "isotonic_ipcw_brier": iso_brier,
            "fold_c_index_mean": statistics.mean(fold_blend_c),
            "fold_c_index_std": statistics.stdev(fold_blend_c),
            "fold_ds_c_index_mean": statistics.mean(fold_blend_ds_c),
            "fold_ds_c_index_std": statistics.stdev(fold_blend_ds_c),
        },
        "deltas": {
            "c_index_gain": blend_platt_summary["c_index"] - base_summary["c_index"],
            "domain_stratified_c_index_gain": (
                blend_platt_summary["domain_stratified_c_index"]
                - base_summary["domain_stratified_c_index"]
            ),
            "roc_auc_gain": blend_platt_summary["roc_auc"] - base_summary["roc_auc"],
            "pr_auc_gain": blend_platt_summary["pr_auc"] - base_summary["pr_auc"],
            "ipcw_brier_delta": blend_platt_summary["ipcw_brier"] - base_summary["ipcw_brier"],
            "ece_delta_platt": blend_platt_summary["ece"] - base_summary["ece"],
            "ece_delta_isotonic": iso_ece - base_summary["ece"],
            "ibs_delta_cox": cox_ibs - base_ibs,
        },
        "sample_submission_path": str(sub_path.name),
        "sample_submission_rows": len(test_preds),
    }

    (out_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    res = run_benchmark()
    b = res["before_raw_baseline"]
    a = res["after_calibrated_ensemble"]
    d = res["deltas"]
    print(f"Cohort: n={res['n_patients']}, event_rate={res['event_rate']:.3f}, overlap={res['patient_overlap']}")
    print(f"Anti-leakage Day<=99 filter: kept={res['longitudinal_audit']['kept_rows']}, dropped_post_99={res['longitudinal_audit']['dropped_post_landmark']}")
    print(f"Shifted features flagged: {res['domain_shift_flagged']}")
    print(f"BEFORE (Raw Baseline)    | C-idx={b['c_index']:.4f} | DS-C={b['domain_stratified_c_index']:.4f} | ROC={b['roc_auc']:.4f} | PR={b['pr_auc']:.4f} | Brier={b['ipcw_brier']:.4f} | ECE={b['ece']:.4f} | IBS={b['ibs_180_730']:.4f}")
    print(f"AFTER  (Cal. Ensemble)   | C-idx={a['c_index']:.4f} | DS-C={a['domain_stratified_c_index']:.4f} | ROC={a['roc_auc']:.4f} | PR={a['pr_auc']:.4f} | Brier={a['ipcw_brier']:.4f} | ECE(P)={a['ece']:.4f} | ECE(I)={a['isotonic_ece']:.4f} | IBS(Cox)={res['after_cox_only']['ibs_180_730']:.4f}")
    print(f"DELTA  (After - Before)  | dC={d['c_index_gain']:+.4f} | dDS-C={d['domain_stratified_c_index_gain']:+.4f} | dROC={d['roc_auc_gain']:+.4f} | dPR={d['pr_auc_gain']:+.4f} | dBrier={d['ipcw_brier_delta']:+.4f} | dECE(P)={d['ece_delta_platt']:+.4f} | dECE(I)={d['ece_delta_isotonic']:+.4f} | dIBS={d['ibs_delta_cox']:+.4f}")
