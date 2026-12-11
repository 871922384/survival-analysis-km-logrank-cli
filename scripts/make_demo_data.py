#!/usr/bin/env python3
"""Generate the two synthetic teaching tables shipped in ``data/``.

Run this to regenerate byte-identical CSVs::

    python3 scripts/make_demo_data.py

Design notes
------------
* Times are simulated from a Weibull hazard with the treatment effect applied
  as a proportional shift of the time scale, so the true hazard ratio is known
  in advance and can be compared with the fitted Cox estimate.
* Both tables are rounded to whole months/days. That intentionally produces
  tied event times, which is exactly the situation Breslow's approximation
  exists for; the R cross-check exercises the tied path.
* Every row carries ``synthetic_demo_only = yes``. No real patient, record,
  registry or trial contributes any value here; the numbers exist only to
  demonstrate the estimator.
"""

from __future__ import annotations

import csv
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

TRIAL_SEED = 20260101
ICU_SEED = 20260202


def weibull_time(u: float, shape: float, scale: float) -> float:
    """Inverse-CDF draw from a Weibull with the given shape and scale."""
    return scale * (-math.log(u)) ** (1.0 / shape)


def write(path: str, header: list[str], rows: list[list[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def make_trial() -> list[list[object]]:
    rng = random.Random(TRIAL_SEED)
    shape, base_scale = 1.20, 26.0
    rows: list[list[object]] = []
    for patient in range(1, 181):
        treatment = patient % 2 == 1
        group = "Treatment" if treatment else "Control"
        age = int(round(rng.gauss(62, 9)))
        age = max(34, min(86, age))
        stage = rng.choices(["I", "II", "III"], weights=[0.34, 0.40, 0.26])[0]
        sex = "F" if rng.random() < 0.48 else "M"

        # Multiplicative modifiers on the time scale: later stage and older age
        # shorten event-free time, treatment lengthens it (true HR 0.55).
        scale = base_scale
        if treatment:
            scale *= 0.55 ** (-1.0 / shape)
        scale *= {"I": 1.00, "II": 0.80, "III": 0.62}[stage]
        scale *= math.exp(-0.018 * (age - 62))

        event_time = weibull_time(rng.random(), shape, scale)
        accrual = rng.uniform(0.0, 24.0)
        administrative = 48.0 - accrual
        loss = rng.expovariate(1.0 / 120.0)
        censoring = min(administrative, loss)

        observed = min(event_time, censoring)
        event = 1 if event_time <= censoring else 0
        rows.append(
            [
                f"SYN-{patient:03d}",
                int(round(observed)),
                event,
                group,
                age,
                stage,
                sex,
                "yes",
            ]
        )
    return rows


def make_icu() -> list[list[object]]:
    rng = random.Random(ICU_SEED)
    shape, base_scale = 1.05, 21.0
    rows: list[list[object]] = []
    for patient in range(1, 141):
        protocol = patient % 3 != 0
        group = "Protocol" if protocol else "Standard"
        age = int(round(rng.gauss(64, 12)))
        age = max(19, min(90, age))
        sofa = int(max(0, min(24, round(rng.gauss(9, 3.6)))))
        vasopressor = "yes" if rng.random() < 0.46 else "no"

        scale = base_scale
        if protocol:
            scale *= 0.62 ** (-1.0 / shape)
        scale *= math.exp(-0.016 * (age - 64))
        scale *= math.exp(-0.035 * (sofa - 9))
        if vasopressor == "yes":
            scale *= 0.78

        event_time = weibull_time(rng.random(), shape, scale)
        administrative = 28.0
        loss = rng.expovariate(1.0 / 120.0)
        observed = min(event_time, administrative, loss)
        event = 1 if event_time <= min(administrative, loss) else 0
        rows.append(
            [
                f"SYNICU-{patient:03d}",
                int(round(max(observed, 1.0))),
                event,
                group,
                age,
                sofa,
                vasopressor,
                "yes",
            ]
        )
    return rows


def main() -> None:
    os.makedirs(DATA, exist_ok=True)
    write(
        os.path.join(DATA, "demo_trial.csv"),
        ["patient_id", "time", "event", "group", "age", "stage", "sex", "synthetic_demo_only"],
        make_trial(),
    )
    write(
        os.path.join(DATA, "demo_icu.csv"),
        ["patient_id", "time", "event", "group", "age", "sofa", "vasopressor", "synthetic_demo_only"],
        make_icu(),
    )
    print("wrote data/demo_trial.csv and data/demo_icu.csv")


if __name__ == "__main__":
    main()
