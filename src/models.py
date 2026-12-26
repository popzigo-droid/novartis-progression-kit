"""Pure-Python survival models, calibration, ensembling, and optional Kaggle wrappers."""

from __future__ import annotations

import csv
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as _np  # Optional accelerator; pure-Python fallback always available.
except ImportError:  # pragma: no cover
    _np = None


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small/medium square systems."""
    p = len(b)
    mat = [list(row) + [b[i]] for i, row in enumerate(a)]

    for col in range(p):
        pivot_row = max(range(col, p), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-14:
            mat[col][col] += 1e-8
            pivot_row = col
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]

        pivot = mat[col][col]
        inv_pivot = 1.0 / pivot
        row_c = mat[col]
        for j in range(col, p + 1):
            row_c[j] *= inv_pivot

        for r in range(p):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            row_r = mat[r]
            for j in range(col, p + 1):
                row_r[j] -= factor * row_c[j]

    return [mat[i][p] for i in range(p)]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class RidgeTimeProxyModel:
    """Simple baseline model regressing on -log1p(time) with L2 penalty.

    Higher predicted score = higher risk (shorter expected progression time).
    Intentionally treats censored times naively to serve as a realistic raw baseline.
    """

    def __init__(self, l2_reg: float = 25.0) -> None:
        self.l2_reg = l2_reg
        self.weights_: List[float] = []
        self.bias_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], times: Sequence[float]) -> "RidgeTimeProxyModel":
        n = len(X)
        if n == 0:
            raise ValueError("Cannot fit on empty X")
        p = len(X[0])
        ys = [-math.log1p(max(0.0, float(t))) for t in times]
        y_mean = sum(ys) / float(n)
        yc = [y - y_mean for y in ys]

        xtx = [[0.0] * p for _ in range(p)]
        xty = [0.0] * p
        for row, y in zip(X, yc):
            for j in range(p):
                xj = row[j]
                if xj == 0.0:
                    continue
                xty[j] += xj * y
                row_j = xtx[j]
                for k in range(j, p):
                    row_j[k] += xj * row[k]
        for j in range(p):
            xtx[j][j] += self.l2_reg
            for k in range(j + 1, p):
                xtx[k][j] = xtx[j][k]

        self.weights_ = _solve_linear_system(xtx, xty)
        self.bias_ = y_mean
        return self

    def predict_risk(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self.bias_ + _dot(self.weights_, row) for row in X]


class CoxPHRidgeModel:
    """L2-regularized Cox Proportional Hazards model with Breslow ties.

    Optimizes the penalized partial log-likelihood via damped Newton-Raphson with
    backtracking line search and estimates Breslow baseline cumulative hazard H0(t)
    for calibrated survival probabilities S(t | x) = exp(-H0(t) * exp(x^T beta)).
    """

    def __init__(
        self,
        l2_reg: float = 10.0,
        max_iter: int = 40,
        tol: float = 1e-6,
        max_eta: float = 12.0,
    ) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.max_eta = float(max_eta)
        self.weights_: List[float] = []
        self.baseline_times_: List[float] = []
        self.baseline_cum_hazard_: List[float] = []
        self.n_iter_: int = 0

    def _partial_log_lik_grad_hess(
        self,
        X_sorted: Sequence[Sequence[float]],
        times_sorted: Sequence[float],
        events_sorted: Sequence[int],
        beta: Sequence[float],
        *,
        compute_hess: bool = True,
    ) -> Tuple[float, List[float], List[List[float]]]:
        n = len(X_sorted)
        p = len(beta)
        # X_sorted must be ordered by descending time.
        risk_exp = [
            math.exp(max(-self.max_eta, min(self.max_eta, _dot(X_sorted[i], beta))))
            for i in range(n)
        ]

        s0 = 0.0
        s1 = [0.0] * p
        s2 = [[0.0] * p for _ in range(p)] if compute_hess else []

        ll = 0.0
        grad = [0.0] * p
        hess = [[0.0] * p for _ in range(p)] if compute_hess else []

        pos = 0
        while pos < n:
            cur_t = times_sorted[pos]
            end = pos
            while end < n and times_sorted[end] == cur_t:
                end += 1

            # Include entire tie block in risk set (Breslow approximation).
            d = 0
            x_sum = [0.0] * p
            for i in range(pos, end):
                w = risk_exp[i]
                xi = X_sorted[i]
                s0 += w
                for j in range(p):
                    xj = xi[j]
                    s1[j] += w * xj
                    if compute_hess and xj != 0.0:
                        s2_j = s2[j]
                        wxj = w * xj
                        for k in range(j, p):
                            s2_j[k] += wxj * xi[k]
                if events_sorted[i] == 1:
                    d += 1
                    ll += max(-self.max_eta, min(self.max_eta, _dot(xi, beta)))
                    for j in range(p):
                        x_sum[j] += xi[j]

            if d > 0 and s0 > 0.0:
                ll -= d * math.log(s0)
                inv_s0 = 1.0 / s0
                xbar = [s1[j] * inv_s0 for j in range(p)]
                for j in range(p):
                    grad[j] += x_sum[j] - d * xbar[j]
                if compute_hess:
                    for j in range(p):
                        hess_j = hess[j]
                        s2_j = s2[j]
                        xbar_j = xbar[j]
                        for k in range(j, p):
                            hess_j[k] += d * (s2_j[k] * inv_s0 - xbar_j * xbar[k])

            pos = end

        # L2 penalty: -0.5 * lambda * ||beta||^2
        reg = self.l2_reg
        penalty = 0.5 * reg * sum(b * b for b in beta)
        ll -= penalty
        for j in range(p):
            grad[j] -= reg * beta[j]
            if compute_hess:
                hess[j][j] += reg
                for k in range(j + 1, p):
                    hess[k][j] = hess[j][k]
        return ll, grad, hess

    def _fit_baseline_hazard(
        self,
        X_sorted: Sequence[Sequence[float]],
        times_sorted: Sequence[float],
        events_sorted: Sequence[int],
        beta: Sequence[float],
    ) -> None:
        n = len(X_sorted)
        risk_exp = [
            math.exp(max(-self.max_eta, min(self.max_eta, _dot(X_sorted[i], beta))))
            for i in range(n)
        ]
        # Descending order accumulates risk set sum S0(t); reverse to build H0(t).
        increments: List[Tuple[float, float]] = []
        s0 = 0.0
        pos = 0
        while pos < n:
            cur_t = times_sorted[pos]
            end = pos
            d = 0
            while end < n and times_sorted[end] == cur_t:
                s0 += risk_exp[end]
                if events_sorted[end] == 1:
                    d += 1
                end += 1
            if d > 0 and s0 > 0.0:
                increments.append((cur_t, d / s0))
            pos = end

        increments.reverse()
        b_times: List[float] = []
        b_cum: List[float] = []
        cum = 0.0
        for t, inc in increments:
            cum += inc
            b_times.append(t)
            b_cum.append(cum)
        self.baseline_times_ = b_times
        self.baseline_cum_hazard_ = b_cum

    def fit(
        self,
        X: Sequence[Sequence[float]],
        times: Sequence[float],
        events: Sequence[int],
    ) -> "CoxPHRidgeModel":
        n = len(X)
        if n == 0 or not (len(times) == n and len(events) == n):
            raise ValueError("X, times, and events must be non-empty and equal length")
        if sum(int(e) for e in events) == 0:
            raise ValueError("CoxPHRidgeModel requires at least one uncensored event")

        p = len(X[0])
        order = sorted(range(n), key=lambda i: -float(times[i]))
        X_sorted = [list(X[i]) for i in order]
        t_sorted = [float(times[i]) for i in order]
        e_sorted = [int(events[i]) for i in order]

        if _np is not None:
            beta = self._fit_numpy(X_sorted, t_sorted, e_sorted)
            self.weights_ = [float(b) for b in beta]
            self._fit_baseline_hazard(X_sorted, t_sorted, e_sorted, self.weights_)
            return self

        beta = [0.0] * p
        cur_ll, grad, hess = self._partial_log_lik_grad_hess(
            X_sorted, t_sorted, e_sorted, beta, compute_hess=True
        )
        self.n_iter_ = 0

        for it in range(1, self.max_iter + 1):
            step = _solve_linear_system(hess, grad)
            max_step = max((abs(s) for s in step), default=0.0)
            if max_step < self.tol:
                self.n_iter_ = it
                break

            # Cap initial Newton step magnitude for stability.
            scale = 1.0
            if max_step > 3.0:
                scale = 3.0 / max_step

            accepted = False
            while scale >= 1e-4:
                cand = [b + scale * s for b, s in zip(beta, step)]
                cand_ll, _, _ = self._partial_log_lik_grad_hess(
                    X_sorted, t_sorted, e_sorted, cand, compute_hess=False
                )
                if math.isfinite(cand_ll) and cand_ll >= cur_ll - 1e-9:
                    delta_ll = abs(cand_ll - cur_ll)
                    beta = cand
                    cur_ll, grad, hess = self._partial_log_lik_grad_hess(
                        X_sorted, t_sorted, e_sorted, beta, compute_hess=True
                    )
                    accepted = True
                    if delta_ll < self.tol and max(abs(scale * s) for s in step) < 1e-3:
                        self.n_iter_ = it
                        scale = 0.0
                    break
                scale *= 0.5

            self.n_iter_ = it
            if not accepted or scale == 0.0:
                break

        self.weights_ = beta
        self._fit_baseline_hazard(X_sorted, t_sorted, e_sorted, beta)
        return self

    def _fit_numpy(
        self,
        X_sorted: Sequence[Sequence[float]],
        times_sorted: Sequence[float],
        events_sorted: Sequence[int],
    ) -> Any:
        np = _np
        X_arr = np.asarray(X_sorted, dtype=np.float64)
        t_arr = np.asarray(times_sorted, dtype=np.float64)
        e_arr = np.asarray(events_sorted, dtype=np.int64)
        n, p = X_arr.shape

        # Build Breslow tie-block boundaries on descending sorted times.
        starts = [0]
        for i in range(1, n):
            if t_arr[i] != t_arr[i - 1]:
                starts.append(i)
        ends = starts[1:] + [n]
        block_d = np.array([e_arr[s:e].sum() for s, e in zip(starts, ends)], dtype=np.float64)
        block_x_sum = np.array(
            [X_arr[s:e][e_arr[s:e] == 1].sum(axis=0) if d > 0 else np.zeros(p) for s, e, d in zip(starts, ends, block_d)],
            dtype=np.float64,
        )
        end_idx = np.array([e - 1 for e in ends], dtype=np.int64)
        event_blocks = block_d > 0
        end_idx_ev = end_idx[event_blocks]
        d_ev = block_d[event_blocks]
        x_sum_ev = block_x_sum[event_blocks]

        reg = self.l2_reg
        eye_reg = np.eye(p, dtype=np.float64) * reg

        def obj_grad_hess(beta_vec: Any, need_hess: bool = True) -> Tuple[float, Any, Any]:
            eta = np.clip(X_arr @ beta_vec, -self.max_eta, self.max_eta)
            w = np.exp(eta)
            s0_all = np.cumsum(w)[end_idx_ev]
            wx = X_arr * w[:, None]
            s1_all = np.cumsum(wx, axis=0)[end_idx_ev]

            ll = float((e_arr * eta).sum() - (d_ev * np.log(s0_all)).sum() - 0.5 * reg * np.dot(beta_vec, beta_vec))
            if not need_hess:
                return ll, None, None

            inv_s0 = 1.0 / s0_all
            xbar = s1_all * inv_s0[:, None]
            grad = (x_sum_ev - d_ev[:, None] * xbar).sum(axis=0) - reg * beta_vec

            # Exact cumulative second moment over unique event blocks only.
            hess = eye_reg.copy()
            # Precompute cumulative w * x_i x_i^T using block increments.
            s2_cur = np.zeros((p, p), dtype=np.float64)
            prev_end = 0
            for blk_i, end_pos in enumerate(end_idx_ev):
                slice_end = int(end_pos) + 1
                Xw_blk = wx[prev_end:slice_end]
                X_blk = X_arr[prev_end:slice_end]
                s2_cur += Xw_blk.T @ X_blk
                prev_end = slice_end
                xb = xbar[blk_i]
                hess += d_ev[blk_i] * (s2_cur * inv_s0[blk_i] - np.outer(xb, xb))
            return ll, grad, hess

        beta = np.zeros(p, dtype=np.float64)
        cur_ll, grad, hess = obj_grad_hess(beta, need_hess=True)
        self.n_iter_ = 0

        for it in range(1, self.max_iter + 1):
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
            max_step = float(np.max(np.abs(step))) if p else 0.0
            if max_step < self.tol:
                self.n_iter_ = it
                break

            scale = 1.0 if max_step <= 3.0 else 3.0 / max_step
            accepted = False
            while scale >= 1e-4:
                cand = beta + scale * step
                cand_ll, _, _ = obj_grad_hess(cand, need_hess=False)
                if math.isfinite(cand_ll) and cand_ll >= cur_ll - 1e-9:
                    delta_ll = abs(cand_ll - cur_ll)
                    beta = cand
                    cur_ll, grad, hess = obj_grad_hess(beta, need_hess=True)
                    accepted = True
                    if delta_ll < self.tol and float(np.max(np.abs(scale * step))) < 1e-3:
                        self.n_iter_ = it
                        scale = 0.0
                    break
                scale *= 0.5

            self.n_iter_ = it
            if not accepted or scale == 0.0:
                break
        return beta

    def predict_risk(self, X: Sequence[Sequence[float]]) -> List[float]:
        """Predict linear predictor eta = x^T beta (higher = higher progression risk)."""
        return [_dot(self.weights_, row) for row in X]

    def baseline_cum_hazard_at(self, horizon: float) -> float:
        if not self.baseline_times_:
            return 0.0
        pos = bisect_right(self.baseline_times_, float(horizon)) - 1
        if pos < 0:
            return 0.0
        return self.baseline_cum_hazard_[pos]

    def predict_event_prob(self, X: Sequence[Sequence[float]], horizon: float) -> List[float]:
        """Predict P(T <= horizon | x) = 1 - exp(-H0(horizon) * exp(eta))."""
        h0 = self.baseline_cum_hazard_at(horizon)
        probs: List[float] = []
        for eta in self.predict_risk(X):
            eta_clip = max(-self.max_eta, min(self.max_eta, eta))
            cum_h = h0 * math.exp(eta_clip)
            p_ev = 1.0 - math.exp(-cum_h)
            probs.append(max(0.0, min(1.0, p_ev)))
        return probs


class LogisticHorizonRiskModel:
    """L2-regularized Logistic Regression targeting progression by horizon t*.

    During survival training via ``fit_survival``, patients censored strictly at or
    before ``horizon`` are masked out (unknown status at t*).
    """

    def __init__(self, l2_reg: float = 10.0, max_iter: int = 30, tol: float = 1e-6) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.weights_: List[float] = []
        self.bias_: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticHorizonRiskModel":
        n = len(X)
        if n == 0 or len(y) != n:
            raise ValueError("X and y must be non-empty and equal length")
        p = len(X[0])
        beta = [0.0] * (p + 1)  # last entry is unpenalized intercept

        for _ in range(self.max_iter):
            grad = [0.0] * (p + 1)
            hess = [[0.0] * (p + 1) for _ in range(p + 1)]
            for row, target in zip(X, y):
                z = beta[p] + _dot(beta[:p], row)
                prob = _sigmoid(z)
                err = float(target) - prob
                w = max(prob * (1.0 - prob), 1e-8)

                for j in range(p):
                    xj = row[j]
                    if xj == 0.0:
                        continue
                    grad[j] += xj * err
                    hj = hess[j]
                    wxj = w * xj
                    for k in range(j, p):
                        hj[k] += wxj * row[k]
                    hj[p] += wxj
                grad[p] += err
                hess[p][p] += w

            for j in range(p):
                grad[j] -= self.l2_reg * beta[j]
                hess[j][j] += self.l2_reg
                for k in range(j + 1, p + 1):
                    hess[k][j] = hess[j][k]
            hess[p][p] += 1e-6

            step = _solve_linear_system(hess, grad)
            max_step = max((abs(s) for s in step), default=0.0)
            damp = 1.0 if max_step <= 3.0 else 3.0 / max_step
            beta = [b + damp * s for b, s in zip(beta, step)]
            if max_step < self.tol:
                break

        self.weights_ = beta[:p]
        self.bias_ = beta[p]
        return self

    def fit_survival(
        self,
        X: Sequence[Sequence[float]],
        times: Sequence[float],
        events: Sequence[int],
        horizon: float,
    ) -> "LogisticHorizonRiskModel":
        mask_X: List[Sequence[float]] = []
        mask_y: List[int] = []
        for row, t_i, e_i in zip(X, times, events):
            if float(t_i) <= horizon and int(e_i) == 1:
                mask_X.append(row)
                mask_y.append(1)
            elif float(t_i) > horizon:
                mask_X.append(row)
                mask_y.append(0)
        if not mask_y or sum(mask_y) in (0, len(mask_y)):
            raise ValueError(f"Insufficient known-status binary classes at horizon={horizon}")
        return self.fit(mask_X, mask_y)

    def predict_logit(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self.bias_ + _dot(self.weights_, row) for row in X]

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [_sigmoid(z) for z in self.predict_logit(X)]


class PlattCalibrator:
    """1D logistic (Platt) probability calibrator with internal standardization & backtracking."""

    def __init__(self, l2_reg: float = 1e-3, max_iter: int = 60) -> None:
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.a_: float = 0.0
        self.b_: float = 0.0
        self.mean_: float = 0.0
        self.std_: float = 1.0

    def _log_lik(self, zs: Sequence[float], ys: Sequence[float], a: float, b: float) -> float:
        ll = -0.5 * self.l2_reg * a * a
        for z, y in zip(zs, ys):
            logit = max(-40.0, min(40.0, a * z + b))
            # Numerically stable: y * logit - log(1 + exp(logit))
            if logit >= 0.0:
                ll += y * logit - logit - math.log1p(math.exp(-logit))
            else:
                ll += y * logit - math.log1p(math.exp(logit))
        return ll

    def fit(self, scores: Sequence[float], y_true: Sequence[int]) -> "PlattCalibrator":
        if len(scores) != len(y_true) or not scores:
            raise ValueError("scores and y_true must be non-empty and equal length")
        n = len(scores)
        sf_vals = [float(s) for s in scores]
        ys = [float(y) for y in y_true]

        mu = sum(sf_vals) / float(n)
        var = sum((s - mu) ** 2 for s in sf_vals) / float(n)
        sd = math.sqrt(max(0.0, var))
        self.mean_ = mu
        self.std_ = sd if sd > 1e-12 else 1.0
        zs = [(s - mu) / self.std_ for s in sf_vals]

        # Initialize at log-odds prior (globally concave Newton optimization).
        p0 = max(1e-4, min(1.0 - 1e-4, sum(ys) / float(n)))
        a = 0.0
        b = math.log(p0 / (1.0 - p0))
        cur_ll = self._log_lik(zs, ys, a, b)

        for _ in range(self.max_iter):
            g0 = g1 = 0.0
            h00 = h01 = h11 = 0.0
            for z, y in zip(zs, ys):
                p = _sigmoid(a * z + b)
                err = y - p
                w = max(p * (1.0 - p), 1e-8)
                g0 += z * err
                g1 += err
                h00 += w * z * z
                h01 += w * z
                h11 += w
            g0 -= self.l2_reg * a
            h00 += self.l2_reg
            h11 += 1e-6

            step = _solve_linear_system([[h00, h01], [h01, h11]], [g0, g1])
            max_step = max(abs(step[0]), abs(step[1]))
            if max_step < 1e-7:
                break

            scale = 1.0 if max_step <= 4.0 else 4.0 / max_step
            accepted = False
            while scale >= 1e-5:
                ca = a + scale * step[0]
                cb = b + scale * step[1]
                cand_ll = self._log_lik(zs, ys, ca, cb)
                if math.isfinite(cand_ll) and cand_ll >= cur_ll - 1e-12:
                    delta = abs(cand_ll - cur_ll)
                    a, b, cur_ll = ca, cb, cand_ll
                    accepted = True
                    if delta < 1e-8 and max(abs(scale * step[0]), abs(scale * step[1])) < 1e-6:
                        scale = 0.0
                    break
                scale *= 0.5
            if not accepted or scale == 0.0:
                break

        self.a_ = max(0.0, a)
        self.b_ = b
        return self

    def transform(self, scores: Sequence[float]) -> List[float]:
        return [
            _sigmoid(self.a_ * ((float(s) - self.mean_) / self.std_) + self.b_)
            for s in scores
        ]


class IsotonicCalibrator:
    """Monotone non-decreasing Isotonic Regression via Pool Adjacent Violators (PAVA)."""

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = eps
        self.knots_x_: List[float] = []
        self.knots_y_: List[float] = []

    def fit(self, scores: Sequence[float], y_true: Sequence[int]) -> "IsotonicCalibrator":
        if len(scores) != len(y_true) or not scores:
            raise ValueError("scores and y_true must be non-empty and equal length")

        # Group identical x scores before PAVA.
        grouped: Dict[float, List[float]] = {}
        for s, y in zip(scores, y_true):
            grouped.setdefault(float(s), []).append(float(y))
        xs = sorted(grouped.keys())

        # Blocks hold [sum_y, weight, min_x, max_x]
        blocks: List[List[float]] = []
        for x in xs:
            ys = grouped[x]
            blocks.append([sum(ys), float(len(ys)), x, x])
            while len(blocks) >= 2:
                prev_mean = blocks[-2][0] / blocks[-2][1]
                cur_mean = blocks[-1][0] / blocks[-1][1]
                if prev_mean <= cur_mean:
                    break
                cur = blocks.pop()
                blocks[-1][0] += cur[0]
                blocks[-1][1] += cur[1]
                blocks[-1][3] = cur[3]

        self.knots_x_ = []
        self.knots_y_ = []
        for sum_y, wt, min_x, max_x in blocks:
            val = max(self.eps, min(1.0 - self.eps, sum_y / wt))
            mid_x = 0.5 * (min_x + max_x)
            self.knots_x_.append(mid_x)
            self.knots_y_.append(val)
        return self

    def transform(self, scores: Sequence[float]) -> List[float]:
        if not self.knots_x_:
            raise RuntimeError("IsotonicCalibrator must be fit before transform")
        xs = self.knots_x_
        ys = self.knots_y_
        out: List[float] = []
        for s in scores:
            sf = float(s)
            if sf <= xs[0]:
                out.append(ys[0])
            elif sf >= xs[-1]:
                out.append(ys[-1])
            else:
                pos = bisect_right(xs, sf)
                x0, x1 = xs[pos - 1], xs[pos]
                y0, y1 = ys[pos - 1], ys[pos]
                frac = (sf - x0) / (x1 - x0) if x1 > x0 else 0.0
                out.append(y0 + frac * (y1 - y0))
        return out


class WeightedBlendEnsemble:
    """Convex risk blender with optional z-score or percentile-rank normalization."""

    def __init__(self, weights: Mapping[str, float], *, mode: str = "zscore") -> None:
        if not weights:
            raise ValueError("weights cannot be empty")
        if mode not in ("raw", "zscore", "rank"):
            raise ValueError(f"Unsupported blend mode: {mode!r}")
        if any(w < 0.0 for w in weights.values()):
            raise ValueError("Ensemble weights must be non-negative")
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError("Ensemble weights must sum to > 0")
        self.weights = {k: float(v) / total for k, v in weights.items()}
        self.mode = mode

    @staticmethod
    def _zscore(values: Sequence[float]) -> List[float]:
        n = len(values)
        mu = sum(values) / float(n)
        var = sum((v - mu) ** 2 for v in values) / float(max(1, n))
        sd = math.sqrt(max(0.0, var))
        if sd <= 1e-12:
            return [0.0] * n
        return [(v - mu) / sd for v in values]

    @staticmethod
    def _rank_norm(values: Sequence[float]) -> List[float]:
        n = len(values)
        if n <= 1:
            return [0.5] * n
        order = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        pos = 0
        while pos < n:
            end = pos
            val = values[order[pos]]
            while end < n and values[order[end]] == val:
                end += 1
            avg_r = 0.5 * (pos + end - 1) / float(n - 1)
            for k in range(pos, end):
                ranks[order[k]] = avg_r
            pos = end
        return ranks

    def blend(self, predictions_by_model: Mapping[str, Sequence[float]]) -> List[float]:
        missing = [k for k in self.weights if k not in predictions_by_model]
        if missing:
            raise KeyError(f"Missing predictions for models: {missing}")

        lengths = {len(predictions_by_model[k]) for k in self.weights}
        if len(lengths) != 1:
            raise ValueError(f"All model predictions must have equal length, got {lengths}")
        n = next(iter(lengths))
        if n == 0:
            return []

        blended = [0.0] * n
        for name, weight in self.weights.items():
            raw = [float(v) for v in predictions_by_model[name]]
            if self.mode == "zscore":
                vals = self._zscore(raw)
            elif self.mode == "rank":
                vals = self._rank_norm(raw)
            else:
                vals = raw
            for i in range(n):
                blended[i] += weight * vals[i]
        return blended


class RankSafeDomainShiftAdapter:
    """Safeguard risk pipelines against shifted or zero-in-train test columns.

    Identifies columns that are strictly constant in train (e.g., trial-only indicators
    like THERAPY5) and clamps them to their train median on test rows before scaling,
    then optionally aligns test risk dispersion toward the reference study variance.
    """

    def __init__(self, *, clip_std_multiple: float = 4.0) -> None:
        self.clip_std_multiple = float(clip_std_multiple)
        self.constant_defaults_: Dict[str, float] = {}
        self.ref_mean_: float = 0.0
        self.ref_std_: float = 1.0

    def fit_reference(
        self,
        train_rows: Sequence[Mapping[str, Any]],
        feature_names: Sequence[str],
        oof_risk_scores: Optional[Sequence[float]] = None,
    ) -> "RankSafeDomainShiftAdapter":
        self.constant_defaults_.clear()
        for col in feature_names:
            vals = []
            for row in train_rows:
                raw = row.get(col)
                if raw is None or raw == "":
                    continue
                try:
                    fv = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    vals.append(fv)
            if not vals:
                self.constant_defaults_[col] = 0.0
            elif max(vals) - min(vals) <= 1e-12:
                self.constant_defaults_[col] = vals[0]

        if oof_risk_scores:
            n = len(oof_risk_scores)
            mu = sum(oof_risk_scores) / float(n)
            var = sum((r - mu) ** 2 for r in oof_risk_scores) / float(max(1, n))
            self.ref_mean_ = mu
            self.ref_std_ = math.sqrt(max(1e-12, var))
        return self

    def sanitize_rows(self, rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        cleaned: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            for col, default_val in self.constant_defaults_.items():
                item[col] = default_val
            cleaned.append(item)
        return cleaned

    def stabilize_scores(self, scores: Sequence[float]) -> List[float]:
        lo = self.ref_mean_ - self.clip_std_multiple * self.ref_std_
        hi = self.ref_mean_ + self.clip_std_multiple * self.ref_std_
        return [max(lo, min(hi, float(s))) for s in scores]


class OptionalKaggleGBDTWrappers:
    """Lazy-import wrappers for LightGBM, XGBoost, CatBoost, and lifelines on Kaggle."""

    @staticmethod
    def available_libraries() -> Dict[str, bool]:
        status: Dict[str, bool] = {}
        for lib in ("lightgbm", "xgboost", "catboost", "lifelines"):
            try:
                __import__(lib)
                status[lib] = True
            except ImportError:
                status[lib] = False
        return status

    @staticmethod
    def build_xgboost_aft_params(seed: int = 42) -> Dict[str, Any]:
        return {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": 1.2,
            "tree_method": "hist",
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 15,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "seed": seed,
        }

    @staticmethod
    def build_catboost_cox_params(seed: int = 42) -> Dict[str, Any]:
        return {
            "loss_function": "Cox",
            "eval_metric": "Cox",
            "iterations": 1200,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 12.0,
            "random_seed": seed,
            "verbose": 0,
        }

    @staticmethod
    def fit_predict_xgboost_cox(
        X_train: Any,
        t_train: Sequence[float],
        e_train: Sequence[int],
        X_val: Any,
        *,
        num_boost_round: int = 300,
        seed: int = 42,
    ) -> List[float]:
        try:
            import xgboost as xgb  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed in this offline environment; run inside a Kaggle notebook."
            ) from exc
        # XGBoost Cox encodes right-censored labels as negative survival time.
        labels = [float(t) if int(e) == 1 else -float(t) for t, e in zip(t_train, e_train)]
        dtrain = xgb.DMatrix(X_train, label=labels)
        dval = xgb.DMatrix(X_val)
        params = {
            "objective": "survival:cox",
            "eval_metric": "cox-nloglik",
            "learning_rate": 0.03,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_lambda": 10.0,
            "seed": seed,
        }
        booster = xgb.train(params, dtrain, num_boost_round=num_boost_round)
        preds = booster.predict(dval)
        return [float(x) for x in preds]

    @staticmethod
    def fit_predict_catboost_cox(
        X_train: Any,
        t_train: Sequence[float],
        e_train: Sequence[int],
        X_val: Any,
        *,
        seed: int = 42,
    ) -> List[float]:
        try:
            from catboost import CatBoostRegressor  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "catboost is not installed in this offline environment; run inside a Kaggle notebook."
            ) from exc
        labels = [float(t) if int(e) == 1 else -float(t) for t, e in zip(t_train, e_train)]
        model = CatBoostRegressor(**OptionalKaggleGBDTWrappers.build_catboost_cox_params(seed))
        model.fit(X_train, labels)
        return [float(x) for x in model.predict(X_val)]

    @staticmethod
    def fit_predict_lightgbm_logtime(
        X_train: Any,
        t_train: Sequence[float],
        e_train: Sequence[int],
        X_val: Any,
        *,
        seed: int = 42,
    ) -> List[float]:
        try:
            import lightgbm as lgb  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "lightgbm is not installed in this offline environment; run inside a Kaggle notebook."
            ) from exc
        # Event-weighted -log(time) baseline hook for quick Kaggle blending.
        y = [-math.log1p(max(0.0, float(t))) for t in t_train]
        w = [1.0 if int(e) == 1 else 0.35 for e in e_train]
        ds = lgb.Dataset(X_train, label=y, weight=w)
        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_data_in_leaf": 25,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 10.0,
            "seed": seed,
            "verbose": -1,
        }
        booster = lgb.train(params, ds, num_boost_round=300)
        return [float(x) for x in booster.predict(X_val)]

    @staticmethod
    def compute_lifelines_c_index(
        times: Sequence[float],
        risk_scores: Sequence[float],
        events: Sequence[int],
    ) -> float:
        try:
            from lifelines.utils import concordance_index  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "lifelines is not installed in this offline environment; use src.metrics.harrell_c_index."
            ) from exc
        return float(concordance_index(times, [-float(r) for r in risk_scores], events))


def validate_and_write_submission(
    patient_ids: Sequence[str],
    predictions: Sequence[float],
    output_path: str | Path,
) -> Path:
    """Write a strict UTF-8 CSV submission with columns ``USUBJID,prediction``."""
    if len(patient_ids) != len(predictions):
        raise ValueError("patient_ids and predictions must have equal length")
    if not patient_ids:
        raise ValueError("Submission cannot be empty")
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("Submission contains duplicate USUBJID values")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["USUBJID", "prediction"])
        for pid, pred in zip(patient_ids, predictions):
            if pid is None or str(pid).strip() == "":
                raise ValueError("Submission contains empty USUBJID")
            fv = float(pred)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite prediction for {pid}: {pred!r}")
            writer.writerow([str(pid), f"{fv:.8f}"])
    return out
