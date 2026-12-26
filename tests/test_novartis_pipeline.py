"""Comprehensive unit tests (>=24) for the offline clinical progression starter kit."""

from __future__ import annotations

import csv
import math
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_offline_benchmark import run_benchmark  # noqa: E402
from src.features import (  # noqa: E402
    DAY_LANDMARK_CAP,
    ClinicalPreprocessor,
    add_clinical_domain_features,
    aggregate_longitudinal_records,
)
from src.metrics import (  # noqa: E402
    brier_score_ipcw,
    domain_stratified_c_index,
    domain_stratified_c_index_report,
    expected_calibration_error,
    harrell_c_index,
    harrell_c_index_naive,
    integrated_brier_score,
    kaplan_meier,
    pr_auc_score,
    roc_auc_score,
)
from src.models import (  # noqa: E402
    CoxPHRidgeModel,
    IsotonicCalibrator,
    LogisticHorizonRiskModel,
    OptionalKaggleGBDTWrappers,
    PlattCalibrator,
    RankSafeDomainShiftAdapter,
    WeightedBlendEnsemble,
    validate_and_write_submission,
)
from src.validation import (  # noqa: E402
    check_patient_disjoint,
    detect_domain_shift_features,
    stratified_group_kfold,
    validate_folds,
)


class TestMetrics(unittest.TestCase):
    def test_01_c_index_matches_naive_oracle_with_ties_and_censoring(self) -> None:
        rng = random.Random(101)
        for _ in range(15):
            n = 45
            times = [float(rng.randint(100, 118)) for _ in range(n)]
            risks = [float(rng.randint(-4, 4)) for _ in range(n)]
            events = [rng.choice([0, 1, 1]) for _ in range(n)]
            fast = harrell_c_index(times, risks, events)
            oracle = harrell_c_index_naive(times, risks, events)
            self.assertAlmostEqual(fast, oracle, places=12)

    def test_02_c_index_perfect_inverted_and_constant(self) -> None:
        times = [100.0, 200.0, 300.0, 400.0]
        events = [1, 1, 1, 0]
        self.assertAlmostEqual(harrell_c_index(times, [4, 3, 2, 1], events), 1.0, places=12)
        self.assertAlmostEqual(harrell_c_index(times, [1, 2, 3, 4], events), 0.0, places=12)
        self.assertAlmostEqual(harrell_c_index(times, [5, 5, 5, 5], events), 0.5, places=12)

    def test_03_c_index_tied_event_and_censored_time(self) -> None:
        # At t=100, patient 0 progressed (e=1) and patient 1 was censored (e=0) -> comparable.
        times = [100.0, 100.0]
        events = [1, 0]
        self.assertAlmostEqual(harrell_c_index(times, [2.0, 1.0], events), 1.0, places=12)
        self.assertAlmostEqual(harrell_c_index(times, [1.0, 2.0], events), 0.0, places=12)
        self.assertAlmostEqual(harrell_c_index(times, [1.0, 1.0], events), 0.5, places=12)

    def test_04_c_index_raises_when_no_comparable_pairs(self) -> None:
        with self.assertRaises(ValueError):
            harrell_c_index([100.0, 200.0], [1.0, 2.0], [0, 0])

    def test_05_domain_stratified_c_index_macro_average(self) -> None:
        times = [100, 200, 300, 100, 200, 300]
        events = [1, 1, 0, 1, 1, 0]
        study = [1, 1, 1, 2, 2, 2]
        # Study 1 perfect (1.0), Study 2 inverted (0.0) -> 0.5 macro score.
        risks = [3.0, 2.0, 1.0, 1.0, 2.0, 3.0]
        rep = domain_stratified_c_index_report(times, risks, events, study, required_strata=[1, 2])
        self.assertAlmostEqual(rep["per_stratum"][1], 1.0)
        self.assertAlmostEqual(rep["per_stratum"][2], 0.0)
        self.assertAlmostEqual(rep["score"], 0.5, places=12)
        self.assertAlmostEqual(domain_stratified_c_index(times, risks, events, study), 0.5, places=12)

    def test_06_domain_stratified_c_index_missing_required_stratum(self) -> None:
        with self.assertRaises(ValueError):
            domain_stratified_c_index([100, 200], [2, 1], [1, 0], [2, 2], required_strata=[1, 2])

    def test_07_kaplan_meier_exact_values(self) -> None:
        km = kaplan_meier([10, 20, 20, 30, 40], [1, 0, 1, 1, 0])
        self.assertAlmostEqual(km.predict(5), 1.0)
        self.assertAlmostEqual(km.predict(10), 0.8)
        self.assertAlmostEqual(km.predict(20, left_limit=True), 0.8)
        self.assertAlmostEqual(km.predict(20), 0.8 * (3.0 / 4.0))
        self.assertAlmostEqual(km.predict(30), 0.8 * (3.0 / 4.0) * 0.5)

    def test_08_ipcw_brier_and_integrated_brier(self) -> None:
        times = [150.0, 220.0, 310.0, 420.0, 500.0, 620.0]
        events = [1, 1, 0, 1, 0, 0]
        good_probs = [0.92, 0.88, 0.40, 0.20, 0.10, 0.08]
        bad_probs = [0.08, 0.12, 0.60, 0.85, 0.90, 0.92]
        bs_good = brier_score_ipcw(times, events, times, events, good_probs, 250.0)
        bs_bad = brier_score_ipcw(times, events, times, events, bad_probs, 250.0)
        self.assertLess(bs_good, bs_bad)
        self.assertGreaterEqual(bs_good, 0.0)

        p_mat_good = [[0.85, 0.95], [0.75, 0.90], [0.3, 0.5], [0.1, 0.55], [0.05, 0.15], [0.05, 0.1]]
        p_mat_bad = [[1.0 - p for p in row] for row in p_mat_good]
        ibs_good = integrated_brier_score(times, events, times, events, p_mat_good, [200.0, 450.0])
        ibs_bad = integrated_brier_score(times, events, times, events, p_mat_bad, [200.0, 450.0])
        self.assertLess(ibs_good, ibs_bad)

    def test_09_roc_auc_and_pr_auc_with_ties(self) -> None:
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc_score(y, [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertAlmostEqual(pr_auc_score(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(pr_auc_score(y, [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_10_ece_perfect_and_miscalibrated(self) -> None:
        y = [0] * 50 + [1] * 50
        p_perfect = [0.0] * 50 + [1.0] * 50
        p_bad = [0.9] * 50 + [0.1] * 50
        self.assertAlmostEqual(expected_calibration_error(y, p_perfect), 0.0, places=12)
        self.assertGreater(expected_calibration_error(y, p_bad), 0.7)


class TestValidation(unittest.TestCase):
    def test_11_check_patient_disjoint_detects_leak(self) -> None:
        check_patient_disjoint(["p1", "p2"], ["p3", "p4"])
        with self.assertRaises(ValueError):
            check_patient_disjoint(["p1", "p2"], ["p2", "p3"])

    def test_12_stratified_group_kfold_groups_duplicate_patient_rows(self) -> None:
        pids = [f"p{i // 2:03d}" for i in range(120)]  # 60 patients x 2 rows each
        events = [1 if (i // 2) % 3 == 0 else 0 for i in range(120)]
        times = [120.0 + (i // 2) * 10.0 for i in range(120)]
        study = [1 if (i // 2) < 25 else 2 for i in range(120)]
        folds = stratified_group_kfold(pids, events, times, study_types=study, n_splits=5, seed=7)
        validate_folds(folds, pids)
        for tr, va in folds:
            self.assertTrue(set(pids[i] for i in tr).isdisjoint(set(pids[i] for i in va)))

    def test_13_stratification_balances_event_rate_across_folds(self) -> None:
        rng = random.Random(21)
        pids = [f"u{i:04d}" for i in range(250)]
        events = [1 if rng.random() < 0.4 else 0 for _ in range(250)]
        times = [100.0 + rng.random() * 500.0 for _ in range(250)]
        folds = stratified_group_kfold(pids, events, times, n_splits=5, seed=99)
        global_rate = sum(events) / len(events)
        for _, va in folds:
            fold_rate = sum(events[i] for i in va) / len(va)
            self.assertAlmostEqual(fold_rate, global_rate, delta=0.06)

    def test_14_detect_domain_shift_flags_zero_in_train_feature(self) -> None:
        train = [{"THERAPY5": 0.0, "AGE": 60.0 + i} for i in range(20)]
        test = [{"THERAPY5": 1.0 if i % 2 == 0 else 0.0, "AGE": 61.0 + i} for i in range(20)]
        rep = detect_domain_shift_features(train, test, ["THERAPY5", "AGE"])
        self.assertTrue(rep["THERAPY5"]["zero_in_train_active_in_test"])
        self.assertIn("zero_in_train_active_in_test", rep["THERAPY5"]["flags"])
        self.assertFalse(rep["AGE"]["zero_in_train_active_in_test"])


class TestFeatures(unittest.TestCase):
    def test_15_longitudinal_landmark_cap_blocks_post_day99_leakage(self) -> None:
        records = [
            {"USUBJID": "p1", "DAY": 0, "LAB": 10.0},
            {"USUBJID": "p1", "DAY": 50, "LAB": 15.0},
            {"USUBJID": "p1", "DAY": 99, "LAB": 20.0},
            {"USUBJID": "p1", "DAY": 100, "LAB": 999.0},
            {"USUBJID": "p1", "DAY": 180, "LAB": 5000.0},
        ]
        feats, stats = aggregate_longitudinal_records(
            records, value_cols=("LAB",), landmark_day=DAY_LANDMARK_CAP
        )
        self.assertEqual(stats["kept_rows"], 3)
        self.assertEqual(stats["dropped_post_landmark"], 2)
        self.assertAlmostEqual(feats["p1"]["LAB_last"], 20.0)
        self.assertAlmostEqual(feats["p1"]["LAB_delta"], 10.0)
        self.assertAlmostEqual(feats["p1"]["LAB_velocity"], 10.0 / 99.0, places=6)

    def test_16_clinical_domain_features_handles_missing_and_excludes_therapy5(self) -> None:
        row = {
            "AGE": 70.0,
            "ER_STATUS": 1.0,
            "PR_STATUS": None,
            "HER2_STATUS": 1.0,
            "TUMOR_STAGE": 3.0,
            "TUMOR_GRADE": 2.0,
            "THERAPY1": 1.0,
            "THERAPY2": 0.0,
            "THERAPY3": 1.0,
            "THERAPY4": 0.0,
            "THERAPY5": 1.0,  # domain-shifted trial-only flag
            "LAB_MARK_BASE": 20.0,
            "LAB_MARK_LAST": 35.0,
            "LAB_DAYS_SPAN": 75.0,
        }
        eng = add_clinical_domain_features(row)
        self.assertEqual(eng["pr_status_missing"], 1.0)
        self.assertEqual(eng["er_status_missing"], 0.0)
        self.assertIsNone(eng["er_pr_sum"])
        self.assertAlmostEqual(eng["her2_x_grade"], 2.0)
        self.assertAlmostEqual(eng["stage_to_grade_ratio"], 1.5)
        self.assertAlmostEqual(eng["therapy_core_count"], 2.0)  # excludes THERAPY5
        self.assertAlmostEqual(eng["age_hinge_65"], 0.5)
        self.assertAlmostEqual(eng["lab_mark_velocity"], 15.0 / 75.0)

    def test_17_preprocessor_fits_strictly_inside_train_fold(self) -> None:
        train = [{"X": float(i), "CONST": 0.0} for i in range(1, 21)]
        val_extreme = [{"X": 1e9, "CONST": 1.0}]
        prep = ClinicalPreprocessor(["X", "CONST"], winsor_low=0.05, winsor_high=0.95, max_abs_z=4.0)
        prep.fit(train)
        med_before = prep.medians_["X"]
        out_val = prep.transform(val_extreme)
        self.assertEqual(prep.medians_["X"], med_before)
        self.assertEqual(prep.dropped_constant_, ["CONST"])
        self.assertEqual(len(out_val[0]), 1)
        self.assertLessEqual(abs(out_val[0][0]), 4.0)


class TestModelsAndEndToEnd(unittest.TestCase):
    def test_18_cox_ph_ridge_recovers_survival_signal(self) -> None:
        rng = random.Random(55)
        X, t, e = [], [], []
        for _ in range(320):
            x1 = rng.gauss(0, 1)
            x2 = rng.gauss(0, 1)
            eta = 1.8 * x1 - 1.4 * x2
            u = max(1e-6, min(1 - 1e-6, rng.random()))
            ev_t = 100.0 + 300.0 * (-math.log(u) / math.exp(eta))
            cen_t = 100.0 + rng.expovariate(1.0 / 900.0)
            X.append([x1, x2])
            t.append(min(ev_t, cen_t))
            e.append(1 if ev_t <= cen_t else 0)
        model = CoxPHRidgeModel(l2_reg=2.0).fit(X[:220], t[:220], e[:220])
        self.assertGreater(model.weights_[0], 0.8)
        self.assertLess(model.weights_[1], -0.6)
        preds = model.predict_risk(X[220:])
        c_idx = harrell_c_index(t[220:], preds, e[220:])
        self.assertGreater(c_idx, 0.78)
        probs = model.predict_event_prob(X[220:], 350.0)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_19_logistic_horizon_model_and_calibrators(self) -> None:
        rng = random.Random(77)
        scores = [rng.gauss(0, 2.0) for _ in range(300)]
        ys = [1 if rng.random() < (1.0 / (1.0 + math.exp(-s))) else 0 for s in scores]
        overconf = [1.0 / (1.0 + math.exp(-5.0 * s)) for s in scores]
        raw_ece = expected_calibration_error(ys, overconf)

        platt = PlattCalibrator().fit([s * 5.0 for s in scores[:200]], ys[:200])
        iso = IsotonicCalibrator().fit([s * 5.0 for s in scores[:200]], ys[:200])
        p_platt = platt.transform([s * 5.0 for s in scores[200:]])
        p_iso = iso.transform([s * 5.0 for s in scores[200:]])

        self.assertLess(expected_calibration_error(ys[200:], p_platt), raw_ece)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in p_iso))
        # Monotonicity check for isotonic calibrator.
        grid = iso.transform([-6.0, -2.0, 0.0, 2.0, 6.0])
        self.assertTrue(all(grid[i] <= grid[i + 1] + 1e-12 for i in range(len(grid) - 1)))

        X = [[s, -0.5 * s] for s in scores]
        times = [200.0 if y == 1 else 500.0 for y in ys]
        events = [1 if y == 1 else 0 for y in ys]
        log_m = LogisticHorizonRiskModel(l2_reg=2.0).fit_survival(X[:200], times[:200], events[:200], 365.0)
        lp = log_m.predict_proba(X[200:])
        self.assertGreater(roc_auc_score(ys[200:], lp), 0.75)

    def test_20_weighted_blend_ensemble_modes_and_validation(self) -> None:
        preds = {"m1": [10.0, 20.0, 30.0], "m2": [1.0, 2.0, 3.0]}
        b_z = WeightedBlendEnsemble({"m1": 0.6, "m2": 0.4}, mode="zscore").blend(preds)
        b_r = WeightedBlendEnsemble({"m1": 0.6, "m2": 0.4}, mode="rank").blend(preds)
        self.assertTrue(b_z[0] < b_z[1] < b_z[2])
        self.assertAlmostEqual(b_r[0], 0.0)
        self.assertAlmostEqual(b_r[2], 1.0)
        with self.assertRaises(ValueError):
            WeightedBlendEnsemble({"m1": 0.5, "m2": 0.5}).blend({"m1": [1, 2], "m2": [1]})

    def test_21_rank_safe_domain_shift_adapter(self) -> None:
        train = [{"THERAPY5": 0.0, "AGE": 55.0}, {"THERAPY5": 0.0, "AGE": 65.0}]
        test = [{"THERAPY5": 1.0, "AGE": 60.0}]
        adapter = RankSafeDomainShiftAdapter(clip_std_multiple=2.0).fit_reference(
            train, ["THERAPY5", "AGE"], [-1.0, 0.0, 1.0]
        )
        sanitized = adapter.sanitize_rows(test)
        self.assertEqual(sanitized[0]["THERAPY5"], 0.0)
        stabilized = adapter.stabilize_scores([-999.0, 0.0, 999.0])
        self.assertEqual(stabilized[1], 0.0)
        self.assertLess(abs(stabilized[0]), 5.0)
        self.assertLess(abs(stabilized[2]), 5.0)

    def test_22_optional_kaggle_wrappers_graceful_status(self) -> None:
        avail = OptionalKaggleGBDTWrappers.available_libraries()
        self.assertEqual(set(avail.keys()), {"lightgbm", "xgboost", "catboost", "lifelines"})
        params = OptionalKaggleGBDTWrappers.build_xgboost_aft_params(seed=7)
        self.assertEqual(params["objective"], "survival:aft")
        if not avail["xgboost"]:
            with self.assertRaises(ImportError):
                OptionalKaggleGBDTWrappers.fit_predict_xgboost_cox([[1.0]], [200.0], [1], [[1.0]])

    def test_23_submission_writer_schema_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "submission.csv"
            validate_and_write_submission(["a001", "a002"], [0.42, -0.15], p)
            with p.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0], ["USUBJID", "prediction"])
            self.assertEqual(len(rows), 3)
            with self.assertRaises(ValueError):
                validate_and_write_submission(["a001", "a001"], [0.1, 0.2], p)
            with self.assertRaises(ValueError):
                validate_and_write_submission(["a001"], [float("nan")], p)

    def test_24_offline_benchmark_after_beats_before_strictly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_benchmark(Path(tmp))
            self.assertEqual(res["patient_overlap"], 0)
            self.assertGreater(res["longitudinal_audit"]["dropped_post_landmark"], 0)
            self.assertIn("THERAPY5", res["domain_shift_flagged"])
            self.assertGreater(res["deltas"]["c_index_gain"], 0.03)
            self.assertGreater(res["deltas"]["domain_stratified_c_index_gain"], 0.03)
            self.assertLess(res["deltas"]["ipcw_brier_delta"], 0.0)
            self.assertLess(res["deltas"]["ece_delta_platt"], 0.0)

    def test_25_zero_private_leak_scan(self) -> None:
        patterns = [
            re.compile(r"C:\\\\" + r"Users", re.IGNORECASE),
            re.compile(r"C:\\" + r"Users", re.IGNORECASE),
            re.compile(r"192\." + r"168\."),
            re.compile(r"10\." + r"0\.0\."),
            re.compile(r"\b" + "E" + "MA" + r"\b"),
            re.compile("E" + "MA" + "_CORE", re.IGNORECASE),
            re.compile("E" + "MA" + "_TREZOR", re.IGNORECASE),
            re.compile("pop" + "zi", re.IGNORECASE),
        ]
        scan_targets = [
            p
            for p in ROOT.rglob("*")
            if p.is_file()
            and p.suffix in {".py", ".md", ".txt", ".json", ".csv"}
            and "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(scan_targets), 6)
        leaks = []
        for path in scan_targets:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in patterns:
                if pat.search(text):
                    leaks.append((path.name, pat.pattern))
        self.assertEqual(leaks, [], f"Detected private leaks: {leaks}")


if __name__ == "__main__":
    unittest.main()
