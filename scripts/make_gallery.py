#!/usr/bin/env python3
"""Render the committed gallery figure from the synthetic demonstration data.

    python3 scripts/make_gallery.py

Output is byte-stable: re-running produces the identical SVG, which the test
suite checks by rebuilding the figure in memory and comparing bytes.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from surv_calc import cox, dataset, kaplan_meier, logrank, rmst, svg_plots  # noqa: E402


def p_text(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}".rstrip("0").rstrip(".")


def build_svg(show_ci: bool = True) -> str:
    data = dataset.load_csv(os.path.join(ROOT, "data", "demo_trial.csv"), covariate_columns=["age", "stage"])
    fits = {
        label: kaplan_meier.fit_km(data.subset(label).times, data.subset(label).events, label)
        for label in data.group_labels
    }

    tests = logrank.logrank_test(data.times, data.events, data.groups)

    # Treatment effect as a hazard ratio, from a univariable Cox model on group.
    labels = data.group_labels
    indicator = [1.0 if g == labels[1] else 0.0 for g in data.groups]
    group_model = cox.fit_cox(data.times, data.events, {labels[1]: indicator})
    coefficient = group_model.coefficients[0]

    comparison = rmst.compare_rmst(data.times, data.events, data.groups, 36.0)

    annotations = [
        f"Log-rank p {p_text(tests.p_value)}",
        f"HR {coefficient.hr:.3f} (95% CI {coefficient.ci_low:.3f}-{coefficient.ci_high:.3f})",
        f"RMST(36) difference {comparison.difference:+.2f} months",
    ]

    return svg_plots.render_km_svg(
        fits,
        xmax=48,
        title="Kaplan-Meier estimates by treatment arm (synthetic demo)",
        x_label="Time since enrolment (months)",
        y_label="Overall survival probability",
        show_ci=show_ci,
        annotations=annotations,
    )


def main() -> None:
    svg = build_svg(show_ci=True)
    path = os.path.join(ROOT, "gallery", "km_demo.svg")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(svg)
    print(f"wrote {os.path.relpath(path, ROOT)} ({len(svg.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
