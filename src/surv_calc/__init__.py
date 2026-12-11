"""Public API for :mod:`surv_calc`.

The package is intentionally small and flat: four estimators plus a figure
renderer, all reachable from the top level so a notebook can do::

    import surv_calc

    km = surv_calc.fit_km(times, events)
    km.median, km.median_ci
    surv_calc.logrank_test(times, events, groups)
    surv_calc.fit_cox(times, events, {"age": ages})
    surv_calc.compare_rmst(times, events, groups, tau=24)
    svg = surv_calc.render_km_svg({"Control": km_a, "Treatment": km_b})

There are no third-party runtime dependencies; everything is standard library.
"""

from __future__ import annotations

from .cox import Coefficient, CoxResult, build_design, fit_cox, fit_cox_from_rows
from .dataset import DataError, Dataset, Row, load_csv
from .kaplan_meier import KMPoint, KMResult, fit_km, fit_km_by_group
from .logrank import (
    TestResult,
    all_tests,
    breslow_test,
    logrank_test,
    peto_test,
    tarone_ware_test,
    weighted_test,
)
from .rmst import RMSTComparison, RMSTResult, compare_rmst, rmst_from_km
from .stats_math import chi2_sf, norm_cdf, norm_ppf
from .svg_plots import render_km_svg, write_km_svg

__all__ = [
    "Coefficient",
    "CoxResult",
    "DataError",
    "Dataset",
    "KMPoint",
    "KMResult",
    "RMSTComparison",
    "RMSTResult",
    "Row",
    "TestResult",
    "all_tests",
    "breslow_test",
    "build_design",
    "chi2_sf",
    "compare_rmst",
    "fit_cox",
    "fit_cox_from_rows",
    "fit_km",
    "fit_km_by_group",
    "load_csv",
    "logrank_test",
    "norm_cdf",
    "norm_ppf",
    "peto_test",
    "render_km_svg",
    "rmst_from_km",
    "tarone_ware_test",
    "weighted_test",
    "write_km_svg",
]

__version__ = "1.0.0"
