"""Non-parametric tests for equality of survival curves.

All of these are members of one weighted Mantel-Haenszel family; they differ
only in the weight given to each distinct event time:

=================  =========================  ==================================
test               weight ``w(t)``             reference
=================  =========================  ==================================
Log-Rank           ``1``                      Mantel & Haenszel (1959)
Gehan-Breslow      ``n(t)``                   Gehan (1965); Breslow (1970)
Tarone-Ware        ``sqrt(n(t))``             Tarone & Ware (1977)
Peto-Peto          ``S_KM(t-)``               Peto & Peto (1972)
=================  =========================  ==================================

``n(t)`` is the number at risk just before ``t`` and ``S_KM(t-)`` is the
left-continuous Kaplan-Meier estimate of the *pooled* sample.

A naming trap worth knowing: R's ``survdiff(..., rho = 1)`` is documented as
"the Peto-Peto test, also called the Gehan-Wilcoxon test", but its weight is
``S_KM(t-)``, not ``n(t)``. The two coincide in ordering but not in value.
This module therefore exposes ``peto`` for exact parity with R's ``rho = 1``
and ``breslow`` for the literal Gehan-Breslow weight ``n(t)``.

For two groups the statistic has one degree of freedom; for ``k`` groups it is
a quadratic form in the observed-minus-expected vector using the
hypergeometric covariance matrix, with ``k - 1`` degrees of freedom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .stats_math import chi2_sf, invert_matrix

TESTS = ("logrank", "breslow", "tarone-ware", "peto")

_WEIGHT_LABELS = {
    "logrank": "1",
    "breslow": "n(t)",
    "tarone-ware": "sqrt(n(t))",
    "peto": "S_KM(t-)",
}


@dataclass
class TestResult:
    """Result of one weighted log-rank-family comparison."""

    test: str
    statistic: float
    df: int
    p_value: float
    observed: list[float]
    expected: list[float]
    labels: list[str]
    weight: str = ""

    @property
    def o_minus_e(self) -> list[float]:
        return [o - e for o, e in zip(self.observed, self.expected)]


@dataclass
class _TimeSlice:
    time: float
    n_risk: int
    n_event: int
    per_group_risk: list[int]
    per_group_events: list[int]


def _slices(times: Sequence[float], events: Sequence[int], codes: Sequence[int], k: int) -> list[_TimeSlice]:
    out: list[_TimeSlice] = []
    for t in sorted({t for t, e in zip(times, events) if e == 1}):
        n_risk = 0
        n_event = 0
        risk = [0] * k
        evts = [0] * k
        for tt, ee, cc in zip(times, events, codes):
            if tt >= t:
                n_risk += 1
                risk[cc] += 1
                if ee == 1 and tt == t:
                    n_event += 1
                    evts[cc] += 1
        out.append(_TimeSlice(t, n_risk, n_event, risk, evts))
    return out


def pooled_survival_left(times: Sequence[float], events: Sequence[int]) -> dict[float, float]:
    """Kaplan-Meier estimate of the pooled sample just *before* each event time.

    Returns a mapping from every distinct event time to ``S(t-)``, the value
    used as the Peto-Peto weight.
    """
    ordered = sorted(zip(times, events), key=lambda pair: pair[0])
    event_times = sorted({t for t, e in zip(times, events) if e == 1})
    out: dict[float, float] = {}
    survival = 1.0
    for t in event_times:
        out[t] = survival
        n_risk = sum(1 for tt, _ in ordered if tt >= t)
        n_event = sum(1 for tt, ee in ordered if tt == t and ee == 1)
        survival *= 1.0 - n_event / n_risk
    return out


def _weight(test: str, n_risk: int, surv_left: float) -> float:
    if test == "logrank":
        return 1.0
    if test == "breslow":
        return float(n_risk)
    if test == "tarone-ware":
        return math.sqrt(n_risk)
    if test == "peto":
        return surv_left
    raise ValueError(f"unknown test {test!r}; choose from {TESTS}")


def weighted_test(
    times: Sequence[float],
    events: Sequence[int],
    groups: Sequence[str],
    test: str = "logrank",
) -> TestResult:
    """Run one weighted test, for any number of groups ``k >= 2``."""
    if len(times) != len(events) or len(times) != len(groups):
        raise ValueError("times, events and groups must have equal length")
    labels = sorted(set(groups))
    k = len(labels)
    if k < 2:
        raise ValueError("at least two groups are required")
    index = {label: i for i, label in enumerate(labels)}
    codes = [index[g] for g in groups]
    surv_left = pooled_survival_left(times, events) if test == "peto" else {}

    observed = [0.0] * k
    expected = [0.0] * k
    # Covariance matrix of O - E, accumulated time slice by time slice.
    covariance = [[0.0] * k for _ in range(k)]

    for chunk in _slices(times, events, codes, k):
        w = _weight(test, chunk.n_risk, surv_left.get(chunk.time, 0.0))
        w2 = w * w
        fractions = [r / chunk.n_risk for r in chunk.per_group_risk]
        for i in range(k):
            observed[i] += w * chunk.per_group_events[i]
            expected[i] += w * chunk.n_event * fractions[i]
        if chunk.n_risk > 1:
            scale = w2 * chunk.n_event * (chunk.n_risk - chunk.n_event) / (chunk.n_risk - 1)
            for i in range(k):
                for j in range(k):
                    delta = 1.0 if i == j else 0.0
                    covariance[i][j] += scale * fractions[i] * (delta - fractions[j])

    # Drop the last group: its row/column is redundant (rows sum to zero).
    reduced = [[covariance[i][j] for j in range(k - 1)] for i in range(k - 1)]
    diff = [observed[i] - expected[i] for i in range(k - 1)]

    if k == 2:
        variance = reduced[0][0]
        statistic = diff[0] ** 2 / variance if variance > 0 else float("nan")
    else:
        inv = invert_matrix(reduced)
        quadratic = [math.fsum(row[j] * diff[j] for j in range(k - 1)) for row in inv]
        statistic = math.fsum(d * q for d, q in zip(diff, quadratic))

    return TestResult(
        test=test,
        statistic=statistic,
        df=k - 1,
        p_value=chi2_sf(statistic, k - 1),
        observed=observed,
        expected=expected,
        labels=labels,
        weight=_WEIGHT_LABELS[test],
    )


def logrank_test(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> TestResult:
    """Mantel-Haenszel log-rank test (equal weighting)."""
    return weighted_test(times, events, groups, "logrank")


def breslow_test(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> TestResult:
    """Gehan-Breslow-Wilcoxon test (weights ``n(t)``)."""
    return weighted_test(times, events, groups, "breslow")


def tarone_ware_test(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> TestResult:
    """Tarone-Ware test (weights ``sqrt(n(t))``)."""
    return weighted_test(times, events, groups, "tarone-ware")


def peto_test(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> TestResult:
    """Peto-Peto test (weights ``S_KM(t-)``); equals R's ``survdiff(rho = 1)``."""
    return weighted_test(times, events, groups, "peto")


def all_tests(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> list[TestResult]:
    """Run log-rank, Gehan-Breslow, Tarone-Ware and Peto-Peto in one call."""
    return [weighted_test(times, events, groups, name) for name in TESTS]
