"""Cox proportional-hazards regression by Newton-Raphson on the partial likelihood.

Ties are handled with Breslow's approximation, matching
``survival::coxph(..., ties="breslow")``. Covariates are centred internally
(which leaves the partial likelihood and every coefficient unchanged, because
the Cox model has no intercept and a constant shift cancels exactly in each
risk-set ratio) purely to keep the exponentials in a safe range.

Reported quantities: ``beta``, standard error, hazard ratio, 95% Wald interval,
Wald ``z``/``p``, the likelihood-ratio test against the null model, and
Harrell's concordance index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .stats_math import Z_975, chi2_sf, invert_matrix, solve_linear, two_sided_normal_p


@dataclass
class Coefficient:
    name: str
    beta: float
    se: float
    z: float
    p_value: float

    @property
    def hr(self) -> float:
        return math.exp(self.beta)

    @property
    def ci_low(self) -> float:
        return math.exp(self.beta - Z_975 * self.se)

    @property
    def ci_high(self) -> float:
        return math.exp(self.beta + Z_975 * self.se)


@dataclass
class CoxResult:
    coefficients: list[Coefficient]
    loglik_null: float
    loglik_full: float
    n: int
    events: int
    c_index: float
    ties: str = "breslow"
    iterations: int = 0
    converged: bool = False
    reference_levels: dict[str, str] = field(default_factory=dict)
    _design_names: list[str] = field(default_factory=list, repr=False)

    @property
    def lr_statistic(self) -> float:
        return 2.0 * (self.loglik_full - self.loglik_null)

    @property
    def lr_df(self) -> int:
        return len(self.coefficients)

    @property
    def lr_p_value(self) -> float:
        return chi2_sf(self.lr_statistic, self.lr_df) if self.lr_df else float("nan")


@dataclass
class DesignMatrix:
    names: list[str]
    columns: list[list[float]]
    reference_levels: dict[str, str]


def _is_numeric(values: Sequence[str]) -> bool:
    try:
        for value in values:
            float(value)
    except ValueError:
        return False
    return True


def build_design(rows, covariates: Sequence[str]) -> DesignMatrix:
    """Expand numeric columns as-is and categorical columns into dummies.

    The reference level for a categorical covariate is the alphabetically
    first level, matching R's default treatment contrasts.
    """
    names: list[str] = []
    columns: list[list[float]] = []
    reference: dict[str, str] = {}

    for covariate in covariates:
        values = [row.covariates[covariate] for row in rows]
        if _is_numeric(values):
            names.append(covariate)
            columns.append([float(v) for v in values])
            continue
        levels = sorted(set(values))
        if len(levels) < 2:
            raise ValueError(f"covariate {covariate!r} has a single level; it carries no information")
        reference[covariate] = levels[0]
        for level in levels[1:]:
            names.append(f"{covariate}_{level}")
            columns.append([1.0 if v == level else 0.0 for v in values])

    return DesignMatrix(names=names, columns=columns, reference_levels=reference)


def _evaluate(
    times: Sequence[float], events: Sequence[int], columns: Sequence[Sequence[float]], beta: Sequence[float]
) -> tuple[float, list[float], list[list[float]]]:
    """Return (log partial likelihood, gradient, hessian) at ``beta``."""
    n = len(times)
    p = len(beta)
    eta = [math.fsum(columns[j][i] * beta[j] for j in range(p)) for i in range(n)]
    # Guard the exponential; covariates are centred so this is never reached in
    # practice, but a pathological input must not produce inf.
    eta = [max(-700.0, min(700.0, e)) for e in eta]
    weights = [math.exp(e) for e in eta]

    loglik = 0.0
    gradient = [0.0] * p
    hessian = [[0.0] * p for _ in range(p)]

    # Suffix sums over the risk set, rebuilt per distinct event time.
    event_times = sorted({times[i] for i in range(n) if events[i] == 1})
    for t in event_times:
        s0 = 0.0
        s1 = [0.0] * p
        s2 = [[0.0] * p for _ in range(p)]
        d = 0
        lin = 0.0
        for i in range(n):
            if times[i] >= t:
                wi = weights[i]
                s0 += wi
                for j in range(p):
                    xij = columns[j][i]
                    s1[j] += wi * xij
                    for k in range(j, p):
                        s2[j][k] += wi * xij * columns[k][i]
        for i in range(n):
            if times[i] == t and events[i] == 1:
                d += 1
                lin += eta[i]
        if s0 <= 0.0:
            continue
        loglik += lin - d * math.log(s0)
        a = [s1[j] / s0 for j in range(p)]
        # Gradient: observed covariate sums at this time minus d * mean at risk.
        for i in range(n):
            if times[i] == t and events[i] == 1:
                for j in range(p):
                    gradient[j] += columns[j][i]
        for j in range(p):
            gradient[j] -= d * a[j]
        for j in range(p):
            for k in range(j, p):
                upper = s2[j][k] / s0
                value = d * (upper - a[j] * a[k])
                hessian[j][k] -= value
                if j != k:
                    hessian[k][j] -= value

    # De-duplicate the mirrored upper-triangle accumulation.
    return loglik, gradient, hessian


def _harrell_c(times: Sequence[float], events: Sequence[int], risk: Sequence[float]) -> float:
    """Harrell's concordance index.

    A pair is usable when the ordering of the two survival times is known:
    either one time is strictly earlier and that subject had an event, or the
    times are equal and exactly one subject had an event (the event is taken
    to precede the censoring). Pairs tied on time *and* status carry no
    ordering and are dropped. A tied risk score contributes one half. This is
    the convention used by ``survival::concordance``.
    """
    concordant = 0.0
    comparable = 0
    n = len(times)
    for i in range(n):
        for j in range(i + 1, n):
            if times[i] == times[j]:
                if events[i] + events[j] != 1:
                    continue
                earlier = i if events[i] == 1 else j
                later = j if earlier == i else i
            elif times[i] < times[j]:
                earlier, later = i, j
                if events[earlier] != 1:
                    continue
            else:
                earlier, later = j, i
                if events[earlier] != 1:
                    continue
            comparable += 1
            if risk[earlier] > risk[later]:
                concordant += 1.0
            elif risk[earlier] == risk[later]:
                concordant += 0.5
    return concordant / comparable if comparable else float("nan")


def fit_cox(
    times: Sequence[float],
    events: Sequence[int],
    covariates: dict[str, Sequence[float]],
    ties: str = "breslow",
    max_iter: int = 100,
    tol: float = 1e-13,
) -> CoxResult:
    """Fit a Cox model from already-numeric columns."""
    if ties != "breslow":
        raise ValueError("only Breslow ties are implemented; pass ties='breslow'")
    if len(times) != len(events):
        raise ValueError("times and events must have equal length")
    n = len(times)
    if n == 0:
        raise ValueError("empty sample")

    names = list(covariates)
    raw = [list(covariates[name]) for name in names]
    for name, column in zip(names, raw):
        if len(column) != n:
            raise ValueError(f"covariate {name!r} has {len(column)} values for {n} subjects")

    # Centre each column; coefficients are invariant, conditioning improves.
    offsets = [math.fsum(col) / n for col in raw]
    centred = [[v - off for v in col] for col, off in zip(raw, offsets)]

    beta = [0.0] * len(names)
    loglik, gradient, hessian = _evaluate(times, events, centred, beta)
    loglik_null = loglik

    iterations = 0
    converged = False
    for iterations in range(1, max_iter + 1):
        info = [[-v for v in row] for row in hessian]
        try:
            step = solve_linear(info, gradient)
        except ValueError:
            break
        # Step halving keeps the Newton iteration monotone in the likelihood.
        multiplier = 1.0
        improved = False
        while multiplier > 1e-6:
            candidate = [b + multiplier * s for b, s in zip(beta, step)]
            cand_ll, cand_grad, cand_hess = _evaluate(times, events, centred, candidate)
            if cand_ll >= loglik - 1e-12:
                beta, loglik, gradient, hessian = candidate, cand_ll, cand_grad, cand_hess
                improved = True
                break
            multiplier /= 2.0
        if not improved:
            break
        if max(abs(multiplier * s) for s in step) < tol:
            converged = True
            break

    info = [[-v for v in row] for row in hessian]
    covariance = invert_matrix(info)

    coefficients: list[Coefficient] = []
    for j, name in enumerate(names):
        se = math.sqrt(max(covariance[j][j], 0.0))
        z = beta[j] / se if se > 0 else float("nan")
        coefficients.append(
            Coefficient(name=name, beta=beta[j], se=se, z=z, p_value=two_sided_normal_p(z))
        )

    risk = [math.fsum(centred[j][i] * beta[j] for j in range(len(beta))) for i in range(n)]

    return CoxResult(
        coefficients=coefficients,
        loglik_null=loglik_null,
        loglik_full=loglik,
        n=n,
        events=sum(events),
        c_index=_harrell_c(times, events, risk),
        ties=ties,
        iterations=iterations,
        converged=converged,
        _design_names=names,
    )


def fit_cox_from_rows(rows, covariates: Sequence[str], ties: str = "breslow") -> CoxResult:
    """Fit a Cox model directly from :class:`surv_calc.dataset.Row` objects."""
    design = build_design(rows, covariates)
    times = [row.time for row in rows]
    events = [row.event for row in rows]
    columns = {name: design.columns[j] for j, name in enumerate(design.names)}
    result = fit_cox(times, events, columns, ties=ties)
    result.reference_levels = design.reference_levels
    return result
