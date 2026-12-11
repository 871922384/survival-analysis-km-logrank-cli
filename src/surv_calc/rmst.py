"""Restricted mean survival time (RMST) and the between-group difference.

RMST is the area under the survival curve up to a horizon ``tau``::

    RMST(tau) = integral_0^tau S(u) du = sum_k S(t_{k-1}) * (t_k - t_{k-1})

evaluated exactly on the Kaplan-Meier step function, so no numerical
quadrature error is introduced. The variance is the Greenwood-type sum
(Klein & Moeschberger, *Survival Analysis*, 2nd ed., eq. 4.5.4 / 7.5)::

    Var(RMST) = sum_{t_i <= tau} ( integral_{t_i}^{tau} S(u) du )^2
                * d_i / ( n_i * (n_i - d_i) )

which is the estimator used by ``survRM2``. Unlike the hazard ratio, RMST is
well defined when hazards are not proportional, which is why it has become the
default summary for many contemporary trials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .kaplan_meier import KMResult, fit_km
from .stats_math import two_sided_normal_p


@dataclass
class RMSTResult:
    label: str
    tau: float
    rmst: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    events: int

    @property
    def variance(self) -> float:
        return self.se * self.se


@dataclass
class RMSTComparison:
    tau: float
    group_a: RMSTResult
    group_b: RMSTResult

    @property
    def difference(self) -> float:
        """``RMST(a) - RMST(b)``, i.e. the extra event-free time in group a."""
        return self.group_a.rmst - self.group_b.rmst

    @property
    def se(self) -> float:
        return math.sqrt(self.group_a.variance + self.group_b.variance)

    @property
    def ci_low(self) -> float:
        return self.difference - 1.959963984540054 * self.se

    @property
    def ci_high(self) -> float:
        return self.difference + 1.959963984540054 * self.se

    @property
    def z(self) -> float:
        return self.difference / self.se if self.se > 0 else float("nan")

    @property
    def p_value(self) -> float:
        return two_sided_normal_p(self.z)


def _survival_at(km: KMResult, time: float) -> float:
    """Right-continuous step value of the KM estimate at ``time``."""
    value = 1.0
    for point in km.points:
        if point.time <= time:
            value = point.survival
        else:
            break
    return value


def rmst_from_km(km: KMResult, tau: float) -> RMSTResult:
    """RMST and its Greenwood-type standard error for one fitted curve."""
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if tau > km.max_time:
        raise ValueError(
            f"tau={tau:g} exceeds the largest observed follow-up ({km.max_time:g}); "
            "RMST would be extrapolated and is not defined"
        )

    # Segments of the step function: (start, width, height). The height is the
    # post-jump value, so the area is exact rather than quadratically approximated.
    boundaries = sorted({0.0, tau} | {p.time for p in km.points if 0.0 < p.time < tau})
    segments = [
        (left, right - left, _survival_at(km, left))
        for left, right in zip(boundaries, boundaries[1:])
    ]
    area = math.fsum(width * height for _, width, height in segments)

    # Variance: each event time contributes the squared area still ahead of it.
    variance = 0.0
    for index, point in enumerate(km.points):
        if point.time > tau:
            break
        if point.n_risk - point.n_event <= 0:
            continue
        remaining = math.fsum(
            width * height for start, width, height in segments if start >= point.time
        )
        variance += remaining * remaining * point.n_event / (
            point.n_risk * (point.n_risk - point.n_event)
        )

    se = math.sqrt(variance)
    return RMSTResult(
        label=km.label,
        tau=tau,
        rmst=area,
        se=se,
        ci_low=area - 1.959963984540054 * se,
        ci_high=area + 1.959963984540054 * se,
        n=km.n,
        events=km.events,
    )


def compare_rmst(
    times: Sequence[float],
    events: Sequence[int],
    groups: Sequence[str],
    tau: float,
) -> RMSTComparison:
    """RMST for two groups plus the difference, its interval and p-value."""
    labels = sorted(set(groups))
    if len(labels) != 2:
        raise ValueError("the RMST comparison needs exactly two groups")
    fits = {}
    for label in labels:
        mask = [g == label for g in groups]
        fits[label] = fit_km(
            [t for t, keep in zip(times, mask) if keep],
            [e for e, keep in zip(events, mask) if keep],
            label=label,
        )
    a, b = labels
    return RMSTComparison(
        tau=tau,
        group_a=rmst_from_km(fits[a], tau),
        group_b=rmst_from_km(fits[b], tau),
    )
