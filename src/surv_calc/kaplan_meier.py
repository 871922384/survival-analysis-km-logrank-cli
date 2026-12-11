"""Kaplan-Meier product-limit estimator with Greenwood and log-log intervals.

The implementation follows the estimator as defined in Kaplan & Meier (1958)
and the variance/interval conventions used by R's ``survival::survfit``:

* Greenwood's variance of ``S(t)``;
* confidence bands on the ``log(-log S)`` scale (``conf.type="log-log"``),
  which is the default recommended for survival probabilities because it
  keeps the interval inside (0, 1);
* median survival with a Brookmeyer-Crowley interval, i.e. the set of times
  whose confidence band still contains 0.5.

All arithmetic is IEEE-754 double precision; no randomness and no global
state, so repeated calls on the same input return bit-identical results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .stats_math import Z_975, norm_ppf

CONF_TYPES = ("log-log", "log", "plain")


@dataclass(frozen=True)
class KMPoint:
    """One row of the life table, at an observed event time."""

    time: float
    n_risk: int
    n_event: int
    n_censor: int
    survival: float
    se: float | None
    ci_low: float | None
    ci_high: float | None


@dataclass
class KMResult:
    """Full Kaplan-Meier fit for one group."""

    label: str
    n: int
    events: int
    censored: int
    points: list[KMPoint] = field(default_factory=list)
    conf_level: float = 0.95
    conf_type: str = "log-log"
    max_time: float = 0.0
    censor_times: list[float] = field(default_factory=list)

    # -- point evaluation -------------------------------------------------
    def at(self, time: float) -> KMPoint:
        """Survival estimate at an arbitrary time, carrying the step forward.

        Before the first event the estimate is 1 with a degenerate interval;
        after the last event the final estimate is carried forward, which is
        what ``summary(fit, times=..., extend=TRUE)`` reports in R.
        """
        chosen = None
        for point in self.points:
            if point.time <= time:
                chosen = point
            else:
                break
        if chosen is None:
            return KMPoint(time, self.n, 0, 0, 1.0, 0.0, 1.0, 1.0)
        return KMPoint(
            time=time,
            n_risk=self.number_at_risk(time),
            n_event=0,
            n_censor=0,
            survival=chosen.survival,
            se=chosen.se,
            ci_low=chosen.ci_low,
            ci_high=chosen.ci_high,
        )

    def number_at_risk(self, time: float) -> int:
        """Subjects still under observation at ``time`` (``time_i >= time``)."""
        return sum(1 for t in self._times if t >= time)

    def landmarks(self, times: Sequence[float]) -> list[KMPoint]:
        return [self.at(t) for t in times]

    def risk_table(self, times: Sequence[float]) -> list[int]:
        return [self.number_at_risk(t) for t in times]

    # -- median -----------------------------------------------------------
    @property
    def median(self) -> float | None:
        """Smallest time at which the estimate has fallen to or below 0.5."""
        for point in self.points:
            if point.survival <= 0.5 + 1e-15:
                return point.time
        return None

    @property
    def median_ci(self) -> tuple[float | None, float | None]:
        """Brookmeyer-Crowley interval for the median.

        The interval is ``{t : 0.5 in CI(t)}``. The band is monotone, so the
        set is the stretch between the first time the lower limit reaches 0.5
        (the earliest admissible median) and the first time the upper limit
        reaches 0.5 (the latest one). An endpoint stays ``None`` when the
        curve never gets there within follow-up, which is how R reports an
        unreached bound.
        """
        low = None
        high = None
        for point in self.points:
            if low is None and point.ci_low is not None and point.ci_low <= 0.5:
                low = point.time
            if high is None and point.ci_high is not None and point.ci_high <= 0.5:
                high = point.time
        return low, high

    # -- plumbing ---------------------------------------------------------
    _times: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self._times:
            self._times = [p.time for p in self.points]


def fit_km(
    times: Sequence[float],
    events: Sequence[int],
    label: str = "all",
    conf_level: float = 0.95,
    conf_type: str = "log-log",
) -> KMResult:
    """Fit the Kaplan-Meier estimator to one group of observations."""
    if len(times) != len(events):
        raise ValueError("times and events must have equal length")
    if not times:
        raise ValueError("empty sample")
    if conf_type not in CONF_TYPES:
        raise ValueError(f"conf_type must be one of {CONF_TYPES}")
    if not 0.0 < conf_level < 1.0:
        raise ValueError("conf_level must lie strictly between 0 and 1")

    z = Z_975 if abs(conf_level - 0.95) < 1e-12 else norm_ppf(1.0 - (1.0 - conf_level) / 2.0)

    ordered = sorted(zip(times, events), key=lambda pair: pair[0])
    all_times = [t for t, _ in ordered]
    n_total = len(ordered)

    distinct = sorted({t for t, e in ordered if e == 1})
    points: list[KMPoint] = []
    survival = 1.0
    greenwood = 0.0

    for t in distinct:
        n_risk = sum(1 for tt in all_times if tt >= t)
        n_event = sum(1 for tt, ee in ordered if tt == t and ee == 1)
        n_censor = sum(1 for tt, ee in ordered if tt == t and ee == 0)

        survival *= 1.0 - n_event / n_risk

        denominator = n_risk - n_event
        if denominator > 0:
            greenwood += n_event / (n_risk * denominator)
            se: float | None = survival * math.sqrt(greenwood)
        else:
            se = None

        if survival >= 1.0:
            se = 0.0
            ci_low: float | None = 1.0
            ci_high: float | None = 1.0
        elif se is None:
            ci_low = None
            ci_high = None
        elif conf_type == "plain":
            ci_low = max(0.0, survival - z * se)
            ci_high = min(1.0, survival + z * se)
        elif conf_type == "log":
            if survival > 0.0 and se > 0.0:
                factor = z * se / survival
                ci_low = survival * math.exp(-factor)
                ci_high = min(1.0, survival * math.exp(factor))
            else:
                ci_low, ci_high = survival, survival
        else:  # log-log
            if survival > 0.0 and se is not None and se > 0.0:
                log_s = math.log(survival)
                se_theta = se / (survival * abs(log_s))
                theta = math.log(-log_s)
                # theta increases as S decreases, so the upper theta endpoint
                # maps to the lower survival bound.
                ci_low = math.exp(-math.exp(theta + z * se_theta))
                ci_high = math.exp(-math.exp(theta - z * se_theta))
            else:
                ci_low, ci_high = survival, survival

        points.append(
            KMPoint(
                time=t,
                n_risk=n_risk,
                n_event=n_event,
                n_censor=n_censor,
                survival=survival,
                se=se,
                ci_low=ci_low,
                ci_high=ci_high,
            )
        )

    # Panic guard: numerical noise must never produce a non-monotone curve.
    previous = 1.0
    for point in points:
        if point.survival > previous + 1e-12:
            raise AssertionError("Kaplan-Meier estimate increased; input is corrupt")
        previous = point.survival

    return KMResult(
        label=label,
        n=n_total,
        events=sum(events),
        censored=n_total - sum(events),
        points=points,
        conf_level=conf_level,
        conf_type=conf_type,
        max_time=max(all_times),
        censor_times=sorted(t for t, e in zip(times, events) if e == 0),
        _times=all_times,
    )


def fit_km_by_group(
    times: Sequence[float],
    events: Sequence[int],
    groups: Sequence[str],
    conf_level: float = 0.95,
    conf_type: str = "log-log",
) -> dict[str, KMResult]:
    """Fit one Kaplan-Meier curve per distinct group label."""
    labels = sorted(set(groups))
    out: dict[str, KMResult] = {}
    for label in labels:
        mask = [g == label for g in groups]
        out[label] = fit_km(
            [t for t, keep in zip(times, mask) if keep],
            [e for e, keep in zip(events, mask) if keep],
            label=label,
            conf_level=conf_level,
            conf_type=conf_type,
        )
    return out
