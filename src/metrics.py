"""Pure-Python survival, ranking, and calibration metrics for landmark oncology tasks.

Higher risk score means HIGHER risk of earlier progression (shorter event time),
matching ``lifelines.utils.concordance_index(event_times, -risk_scores, event_observed)``.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


class _FenwickTree:
    """1-indexed Fenwick tree (Binary Indexed Tree) for exact prefix sums."""

    __slots__ = ("_n", "_tree")

    def __init__(self, n: int) -> None:
        self._n = n
        self._tree = [0] * (n + 1)

    def add(self, idx: int, delta: int) -> None:
        i = idx + 1
        n = self._n
        tree = self._tree
        while i <= n:
            tree[i] += delta
            i += i & -i

    def prefix_sum(self, idx: int) -> int:
        if idx < 0:
            return 0
        if idx >= self._n:
            idx = self._n - 1
        i = idx + 1
        s = 0
        tree = self._tree
        while i > 0:
            s += tree[i]
            i -= i & -i
        return s

    def total(self) -> int:
        return self.prefix_sum(self._n - 1)


def _check_equal_lengths(*seqs: Sequence[Any]) -> int:
    lengths = [len(s) for s in seqs]
    if not lengths:
        return 0
    if len(set(lengths)) != 1:
        raise ValueError(f"Input sequences must have equal length, got {lengths}")
    return lengths[0]


def _validate_binary_events(events: Sequence[int]) -> List[int]:
    out: List[int] = []
    for e in events:
        val = int(e)
        if val not in (0, 1):
            raise ValueError(f"Event indicator must be 0 or 1, got {e!r}")
        out.append(val)
    return out


def _validate_finite_floats(values: Sequence[float], name: str) -> List[float]:
    out: List[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must contain only finite numbers, got {v!r}")
        out.append(fv)
    return out


def harrell_c_index_naive(
    times: Sequence[float],
    risk_scores: Sequence[float],
    events: Sequence[int],
    *,
    tie_tol: float = 1e-12,
) -> float:
    """Exact O(n^2) Harrell's C-index oracle for verification and small cohorts.

    Comparable pair rules (matching lifelines.utils.concordance_index with predicted
    times = -risk_scores):
      - (i, j) is comparable if t_i < t_j and e_i == 1 (i progressed before j's last time).
      - If t_i == t_j: comparable if exactly one had an event (e_i == 1, e_j == 0).
    Concordance:
      - risk_i > risk_j + tie_tol  -> +1.0
      - |risk_i - risk_j| <= tie_tol -> +0.5
      - otherwise -> 0.0
    """
    n = _check_equal_lengths(times, risk_scores, events)
    ts = _validate_finite_floats(times, "times")
    rs = _validate_finite_floats(risk_scores, "risk_scores")
    es = _validate_binary_events(events)

    comparable = 0.0
    concordant = 0.0
    for i in range(n):
        if es[i] != 1:
            continue
        ti = ts[i]
        ri = rs[i]
        for j in range(n):
            if i == j:
                continue
            tj = ts[j]
            if ti < tj or (ti == tj and es[j] == 0):
                comparable += 1.0
                diff = ri - rs[j]
                if diff > tie_tol:
                    concordant += 1.0
                elif abs(diff) <= tie_tol:
                    concordant += 0.5
    if comparable == 0.0:
        raise ValueError("No comparable pairs available to compute Harrell's C-index")
    return concordant / comparable


def harrell_c_index(
    times: Sequence[float],
    risk_scores: Sequence[float],
    events: Sequence[int],
    *,
    tie_tol: float = 1e-12,
) -> float:
    """Exact O(n log n) Harrell's C-index using a Fenwick tree over sorted risk scores.

    Handles right-censoring, tied risk scores (including tie_tol window), and tied
    event/censoring times identically to ``harrell_c_index_naive``.
    """
    n = _check_equal_lengths(times, risk_scores, events)
    if n == 0:
        raise ValueError("Cannot compute Harrell's C-index on empty input")

    ts = _validate_finite_floats(times, "times")
    rs = _validate_finite_floats(risk_scores, "risk_scores")
    es = _validate_binary_events(events)

    # Coordinate-compress unique risk values for Fenwick indexing.
    sorted_unique_risks = sorted(set(rs))
    n_ranks = len(sorted_unique_risks)
    risk_to_idx = {val: idx for idx, val in enumerate(sorted_unique_risks)}

    # Sort indices by descending time. Within identical time, place censored (e=0)
    # into the tree BEFORE querying uncensored events (e=1), so (event, censored)
    # at the same timestamp counts as comparable while (event, event) does not.
    order = sorted(range(n), key=lambda i: -ts[i])

    tree = _FenwickTree(n_ranks)
    total_seen = 0
    comparable = 0.0
    concordant = 0.0

    pos = 0
    while pos < n:
        cur_time = ts[order[pos]]
        end = pos
        while end < n and ts[order[end]] == cur_time:
            end += 1

        censored_batch: List[int] = []
        event_batch: List[int] = []
        for k in range(pos, end):
            idx = order[k]
            if es[idx] == 0:
                censored_batch.append(idx)
            else:
                event_batch.append(idx)

        # Censored observations at cur_time have t_j == t_i and e_j == 0 -> comparable.
        for idx in censored_batch:
            tree.add(risk_to_idx[rs[idx]], 1)
            total_seen += 1

        # Query all events at cur_time against strictly later times + same-time censored.
        for idx in event_batch:
            ri = rs[idx]
            comparable += float(total_seen)
            lo_val = ri - tie_tol
            hi_val = ri + tie_tol
            # Strictly smaller risk: val < ri - tie_tol
            lt_pos = bisect_left(sorted_unique_risks, lo_val) - 1
            # Strictly smaller or tied: val <= ri + tie_tol
            le_pos = bisect_right(sorted_unique_risks, hi_val) - 1

            strictly_lower = tree.prefix_sum(lt_pos)
            tied = tree.prefix_sum(le_pos) - strictly_lower
            concordant += strictly_lower + 0.5 * tied

        # Now add same-time events so earlier events can compare against them.
        for idx in event_batch:
            tree.add(risk_to_idx[rs[idx]], 1)
            total_seen += 1

        pos = end

    if comparable == 0.0:
        raise ValueError("No comparable pairs available to compute Harrell's C-index")
    return concordant / comparable


def domain_stratified_c_index_report(
    times: Sequence[float],
    risk_scores: Sequence[float],
    events: Sequence[int],
    study_types: Sequence[Any],
    *,
    required_strata: Optional[Sequence[Any]] = None,
    tie_tol: float = 1e-12,
) -> Dict[str, Any]:
    """Compute equal-weight Domain-Stratified Harrell's C-index across study types.

    For two study domains (e.g., 1 = interventional trial, 2 = observational registry):
        score = 0.5 * C-index(study=1) + 0.5 * C-index(study=2)
    """
    n = _check_equal_lengths(times, risk_scores, events, study_types)
    if n == 0:
        raise ValueError("Cannot compute domain-stratified C-index on empty input")

    grouped: Dict[Any, List[int]] = {}
    for idx, st in enumerate(study_types):
        grouped.setdefault(st, []).append(idx)

    if required_strata is not None:
        missing = [s for s in required_strata if s not in grouped or not grouped[s]]
        if missing:
            raise ValueError(f"Missing required study strata: {missing}")
        strata_keys = list(required_strata)
    else:
        strata_keys = sorted(grouped.keys(), key=lambda x: str(x))

    per_stratum: Dict[Any, float] = {}
    counts: Dict[Any, int] = {}
    for st in strata_keys:
        idxs = grouped[st]
        per_stratum[st] = harrell_c_index(
            [times[i] for i in idxs],
            [risk_scores[i] for i in idxs],
            [events[i] for i in idxs],
            tie_tol=tie_tol,
        )
        counts[st] = len(idxs)

    macro = sum(per_stratum.values()) / len(per_stratum)
    return {
        "score": macro,
        "per_stratum": per_stratum,
        "counts": counts,
    }


def domain_stratified_c_index(
    times: Sequence[float],
    risk_scores: Sequence[float],
    events: Sequence[int],
    study_types: Sequence[Any],
    *,
    required_strata: Optional[Sequence[Any]] = None,
    tie_tol: float = 1e-12,
) -> float:
    """Scalar equal-weight Domain-Stratified Harrell's C-index."""
    return float(
        domain_stratified_c_index_report(
            times,
            risk_scores,
            events,
            study_types,
            required_strata=required_strata,
            tie_tol=tie_tol,
        )["score"]
    )


class KaplanMeierEstimate:
    """Right-censored Kaplan-Meier survival step function S(t) = P(T > t)."""

    def __init__(self, times: List[float], survival: List[float]) -> None:
        self.times = times
        self.survival = survival

    def predict(self, t: float, *, left_limit: bool = False) -> float:
        """Evaluate S(t) or left-limit S(t-)."""
        if not self.times:
            return 1.0
        pos = bisect_left(self.times, t) - 1 if left_limit else bisect_right(self.times, t) - 1
        if pos < 0:
            return 1.0
        return self.survival[pos]


def kaplan_meier(times: Sequence[float], events: Sequence[int]) -> KaplanMeierEstimate:
    """Fit Kaplan-Meier step estimator on right-censored observations."""
    n = _check_equal_lengths(times, events)
    if n == 0:
        return KaplanMeierEstimate([], [])
    ts = _validate_finite_floats(times, "times")
    es = _validate_binary_events(events)

    order = sorted(range(n), key=lambda i: ts[i])
    km_times: List[float] = []
    km_surv: List[float] = []
    at_risk = n
    surv = 1.0

    pos = 0
    while pos < n:
        cur_t = ts[order[pos]]
        end = pos
        d = 0
        c = 0
        while end < n and ts[order[end]] == cur_t:
            if es[order[end]] == 1:
                d += 1
            else:
                c += 1
            end += 1
        if d > 0 and at_risk > 0:
            surv *= 1.0 - (d / float(at_risk))
            km_times.append(cur_t)
            km_surv.append(max(0.0, min(1.0, surv)))
        at_risk -= d + c
        pos = end

    return KaplanMeierEstimate(km_times, km_surv)


def brier_score_ipcw(
    train_times: Sequence[float],
    train_events: Sequence[int],
    eval_times: Sequence[float],
    eval_events: Sequence[int],
    eval_event_probs: Sequence[float],
    horizon: float,
    *,
    min_g: float = 0.05,
) -> float:
    """IPCW Brier score at a single horizon t* for predicted P(T <= t*).

    Weights:
      - Observed event at T_i <= t*: weight = 1 / max(G(T_i-), min_g), target = 1
      - Observed T_i > t* (event or censored later): weight = 1 / max(G(t*), min_g), target = 0
      - Censored at T_i <= t*: weight = 0
    """
    _check_equal_lengths(train_times, train_events)
    n_eval = _check_equal_lengths(eval_times, eval_events, eval_event_probs)
    if n_eval == 0:
        raise ValueError("eval arrays cannot be empty")

    # Censoring survival G(t) uses inverted event indicator (1 - e).
    censor_events = [1 - int(e) for e in _validate_binary_events(train_events)]
    g_hat = kaplan_meier(train_times, censor_events)
    g_horizon = max(g_hat.predict(float(horizon), left_limit=False), min_g)

    et = _validate_finite_floats(eval_times, "eval_times")
    ee = _validate_binary_events(eval_events)
    ep = _validate_finite_floats(eval_event_probs, "eval_event_probs")

    total = 0.0
    for t_i, e_i, p_i in zip(et, ee, ep):
        p_clip = max(0.0, min(1.0, p_i))
        if t_i <= horizon and e_i == 1:
            g_ti = max(g_hat.predict(t_i, left_limit=True), min_g)
            total += ((1.0 - p_clip) ** 2) / g_ti
        elif t_i > horizon:
            total += (p_clip ** 2) / g_horizon
    return total / float(n_eval)


def integrated_brier_score(
    train_times: Sequence[float],
    train_events: Sequence[int],
    eval_times: Sequence[float],
    eval_events: Sequence[int],
    prob_matrix: Sequence[Sequence[float]],
    horizons: Sequence[float],
    *,
    min_g: float = 0.05,
) -> float:
    """Trapezoidal Integrated IPCW Brier Score over a sorted horizon grid.

    ``prob_matrix`` has shape ``(n_eval, n_horizons)`` containing P(T <= h).
    """
    n_eval = len(eval_times)
    n_h = len(horizons)
    if n_h < 2:
        raise ValueError("Integrated Brier Score requires at least 2 horizons")
    if len(prob_matrix) != n_eval:
        raise ValueError(f"prob_matrix rows ({len(prob_matrix)}) != len(eval_times) ({n_eval})")
    h_vals = _validate_finite_floats(horizons, "horizons")
    for k in range(1, n_h):
        if h_vals[k] <= h_vals[k - 1]:
            raise ValueError("horizons must be strictly increasing")
    for row in prob_matrix:
        if len(row) != n_h:
            raise ValueError(f"Each prob_matrix row must have length {n_h}")

    scores = [
        brier_score_ipcw(
            train_times,
            train_events,
            eval_times,
            eval_events,
            [prob_matrix[i][k] for i in range(n_eval)],
            h_vals[k],
            min_g=min_g,
        )
        for k in range(n_h)
    ]

    area = 0.0
    for k in range(1, n_h):
        area += 0.5 * (scores[k - 1] + scores[k]) * (h_vals[k] - h_vals[k - 1])
    span = h_vals[-1] - h_vals[0]
    return area / span


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U statistic with average ranks for ties."""
    n = _check_equal_lengths(y_true, y_score)
    if n == 0:
        raise ValueError("Cannot compute ROC-AUC on empty input")
    yt = _validate_binary_events(y_true)
    ys = _validate_finite_floats(y_score, "y_score")

    n_pos = sum(yt)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative classes")

    order = sorted(range(n), key=lambda i: ys[i])
    rank_sum_pos = 0.0
    pos = 0
    while pos < n:
        end = pos
        cur_score = ys[order[pos]]
        while end < n and ys[order[end]] == cur_score:
            end += 1
        avg_rank = 0.5 * ((pos + 1) + end)
        for k in range(pos, end):
            if yt[order[k]] == 1:
                rank_sum_pos += avg_rank
        pos = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / float(n_pos * n_neg)


def pr_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Average precision (step-integrated PR-AUC) with tie-safe grouping."""
    n = _check_equal_lengths(y_true, y_score)
    if n == 0:
        raise ValueError("Cannot compute PR-AUC on empty input")
    yt = _validate_binary_events(y_true)
    ys = _validate_finite_floats(y_score, "y_score")

    n_pos = sum(yt)
    if n_pos == 0:
        raise ValueError("PR-AUC requires at least one positive label")

    order = sorted(range(n), key=lambda i: -ys[i])
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0

    pos = 0
    while pos < n:
        cur_score = ys[order[pos]]
        end = pos
        batch_pos = 0
        batch_neg = 0
        while end < n and ys[order[end]] == cur_score:
            if yt[order[end]] == 1:
                batch_pos += 1
            else:
                batch_neg += 1
            end += 1
        tp += batch_pos
        fp += batch_neg
        recall = tp / float(n_pos)
        precision = tp / float(tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        pos = end

    return ap


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    n_bins: int = 10,
) -> float:
    """Equal-width Expected Calibration Error (ECE) on probabilities in [0, 1]."""
    n = _check_equal_lengths(y_true, y_prob)
    if n == 0:
        raise ValueError("Cannot compute ECE on empty input")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    yt = _validate_binary_events(y_true)
    yp = _validate_finite_floats(y_prob, "y_prob")

    bin_counts = [0] * n_bins
    bin_prob_sums = [0.0] * n_bins
    bin_true_sums = [0.0] * n_bins

    for y, p in zip(yt, yp):
        pc = max(0.0, min(1.0, p))
        b = min(n_bins - 1, int(pc * n_bins))
        bin_counts[b] += 1
        bin_prob_sums[b] += pc
        bin_true_sums[b] += float(y)

    ece = 0.0
    for c, ps, ts in zip(bin_counts, bin_prob_sums, bin_true_sums):
        if c > 0:
            ece += (c / float(n)) * abs((ts / c) - (ps / c))
    return ece


def evaluate_landmark_risk(
    times: Sequence[float],
    events: Sequence[int],
    risk_scores: Sequence[float],
    *,
    study_types: Optional[Sequence[Any]] = None,
    train_times: Optional[Sequence[float]] = None,
    train_events: Optional[Sequence[int]] = None,
    event_probs_at_horizon: Optional[Sequence[float]] = None,
    horizon: Optional[float] = None,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Produce a comprehensive evaluation summary for landmark progression predictions."""
    report: Dict[str, Any] = {
        "c_index": harrell_c_index(times, risk_scores, events),
    }
    if study_types is not None:
        ds = domain_stratified_c_index_report(times, risk_scores, events, study_types)
        report["domain_stratified_c_index"] = ds["score"]
        report["per_study_c_index"] = ds["per_stratum"]
        report["per_study_counts"] = ds["counts"]

    if horizon is not None:
        # Known-status binary cohort at horizon t* (exclude patients censored <= t*).
        yt: List[int] = []
        yr: List[float] = []
        yp: List[float] = []
        for idx, (t_i, e_i, r_i) in enumerate(zip(times, events, risk_scores)):
            if t_i <= horizon and e_i == 1:
                yt.append(1)
                yr.append(float(r_i))
                if event_probs_at_horizon is not None:
                    yp.append(float(event_probs_at_horizon[idx]))
            elif t_i > horizon:
                yt.append(0)
                yr.append(float(r_i))
                if event_probs_at_horizon is not None:
                    yp.append(float(event_probs_at_horizon[idx]))
        report["horizon_known_n"] = len(yt)
        if yt and 0 < sum(yt) < len(yt):
            report["roc_auc"] = roc_auc_score(yt, yr)
            report["pr_auc"] = pr_auc_score(yt, yr)
            if event_probs_at_horizon is not None:
                report["ece"] = expected_calibration_error(yt, yp, n_bins=n_bins)
        if (
            event_probs_at_horizon is not None
            and train_times is not None
            and train_events is not None
        ):
            report["ipcw_brier"] = brier_score_ipcw(
                train_times, train_events, times, events, event_probs_at_horizon, horizon
            )
    return report
