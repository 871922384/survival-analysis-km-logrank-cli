"""Test suite for surv-calc.

Run with::

    python3 -m unittest discover -s tests -v

Two classes of test are mixed here on purpose:

* self-contained checks with hand-computed or closed-form answers, which run
  everywhere;
* a cross-check against R's ``survival`` package, which is skipped with a
  clear message when R is not installed.

Reference values marked "R golden" were produced by ``examples/r_survival_cross_check.R``
and are embedded so the suite still validates against R on machines without R.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for extra in (str(SRC), str(ROOT / "scripts")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import surv_calc as sc  # noqa: E402
from surv_calc import cox, dataset, kaplan_meier, logrank, rmst, stats_math, svg_plots  # noqa: E402

DEMO = ROOT / "data" / "demo_trial.csv"
DEMO_ICU = ROOT / "data" / "demo_icu.csv"
GALLERY = ROOT / "gallery" / "km_demo.svg"
SITEMAP_DIR = Path(
    os.environ.get(
        "JIKEYAN_SITEMAP_DIR",
        "/Users/rex/code/astro_junshian/site-icon18/dist/jikeyan",
    )
)

# --------------------------------------------------------------------------
# Small fixture with hand-computable answers
# --------------------------------------------------------------------------
SMALL = dataset.Dataset(
    rows=[
        dataset.Row(2.0, 1, "A", {}),
        dataset.Row(3.0, 1, "A", {}),
        dataset.Row(4.0, 0, "A", {}),
        dataset.Row(5.0, 1, "A", {}),
        dataset.Row(6.0, 1, "A", {}),
        dataset.Row(3.0, 1, "B", {}),
        dataset.Row(4.0, 1, "B", {}),
        dataset.Row(6.0, 0, "B", {}),
        dataset.Row(7.0, 1, "B", {}),
        dataset.Row(8.0, 1, "B", {}),
        dataset.Row(9.0, 0, "B", {}),
        dataset.Row(5.0, 1, "B", {}),
    ],
    group_column="group",
)

# R goldens for the fixture above (survival 3.8.6).
R_GOLDEN = {
    "km_a_at3_survival": 0.600000000000000,
    "km_a_at3_se": 0.219089023002066,
    "km_a_at3_low": 0.12573018,
    "km_a_at3_high": 0.8817564,
    "km_a_at5_survival": 0.300000000000000,
    "km_a_at5_se": 0.238746732232040,
    "km_a_at5_low": 0.01230153,
    "km_a_at5_high": 0.7192180,
    "km_b_at5_survival": 0.571428571428571,
    "km_b_at5_se": 0.1870439,
    "km_b_at5_low": 0.17186602,
    "km_b_at5_high": 0.8370828,
    "median_a": 5.0,
    "median_a_low": 2.0,
    "median_b": 7.0,
    "median_b_low": 3.0,
    "logrank_chisq": 2.219373504305,
    "logrank_p": 0.136288354332376,
    "peto_chisq": 1.72555014138295,
    "logrank3_chisq": 3.15183089709578,
    "cox_beta": -0.134794193807222,
    "cox_se": 0.0548784777777961,
    "cox_p": 0.0140403048221286,
    "cox_c": 0.87037037037037,
    "cox_lrt": 7.10937254760745,
    "rmst_a_tau6": 4.300000,
    "rmst_a_tau6_se": 0.7049823,
    "rmst_b_tau9": 6.285714,
    "rmst_b_tau9_se": 0.8204544,
}


def run_cli(args: list[str], expect: int = 0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "surv_calc", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    if result.returncode != expect:
        raise AssertionError(
            f"surv-calc {' '.join(args)} exited {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


# --------------------------------------------------------------------------
class SpecialFunctionsTest(unittest.TestCase):
    def test_chi2_sf_matches_table_values(self):
        # x = 3.841458820694124 is the 95th percentile of chi-square(1).
        self.assertAlmostEqual(stats_math.chi2_sf(3.841458820694124, 1), 0.05, places=12)
        self.assertAlmostEqual(stats_math.chi2_sf(5.991464547107979, 2), 0.05, places=12)
        self.assertAlmostEqual(stats_math.chi2_sf(7.814727903251179, 3), 0.05, places=12)
        self.assertAlmostEqual(stats_math.chi2_sf(0.0, 1), 1.0, places=15)

    def test_chi2_upper_tail_is_monotone(self):
        values = [stats_math.chi2_sf(x, 2) for x in (0.1, 1.0, 5.0, 20.0)]
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_normal_cdf_and_ppf(self):
        self.assertAlmostEqual(stats_math.norm_cdf(0.0), 0.5, places=15)
        self.assertAlmostEqual(stats_math.norm_cdf(1.959963984540054), 0.975, places=14)
        for p in (0.001, 0.025, 0.5, 0.975, 0.999):
            self.assertAlmostEqual(stats_math.norm_cdf(stats_math.norm_ppf(p)), p, places=13)

    def test_two_sided_p(self):
        self.assertAlmostEqual(stats_math.two_sided_normal_p(1.959963984540054), 0.05, places=13)


# --------------------------------------------------------------------------
class KaplanMeierTest(unittest.TestCase):
    def setUp(self):
        self.km_a = kaplan_meier.fit_km([r.time for r in SMALL.rows if r.group == "A"], [r.event for r in SMALL.rows if r.group == "A"], "A")
        self.km_b = kaplan_meier.fit_km([r.time for r in SMALL.rows if r.group == "B"], [r.event for r in SMALL.rows if r.group == "B"], "B")

    def test_exact_survival_steps(self):
        # Product limit arithmetic on a censored sample is exactly rational.
        self.assertAlmostEqual(self.km_a.at(2).survival, 4 / 5, places=15)
        self.assertAlmostEqual(self.km_a.at(3).survival, 3 / 5, places=15)
        self.assertAlmostEqual(self.km_a.at(4).survival, 3 / 5, places=15)  # censoring only
        self.assertAlmostEqual(self.km_a.at(5).survival, 3 / 10, places=15)
        self.assertAlmostEqual(self.km_a.at(6).survival, 0.0, places=15)

    def test_greenwood_variance(self):
        # Var = S^2 * sum d/(n(n-d)); checked against the rational sum.
        self.assertAlmostEqual(self.km_a.at(3).se, 0.6 * math.sqrt(1 / 20 + 1 / 12), places=14)
        self.assertAlmostEqual(self.km_a.at(3).se, R_GOLDEN["km_a_at3_se"], places=12)

    def test_log_log_interval_matches_r(self):
        point = self.km_a.at(3)
        self.assertAlmostEqual(point.ci_low, R_GOLDEN["km_a_at3_low"], places=6)
        self.assertAlmostEqual(point.ci_high, R_GOLDEN["km_a_at3_high"], places=6)
        point5 = self.km_a.at(5)
        self.assertAlmostEqual(point5.ci_low, R_GOLDEN["km_a_at5_low"], places=6)
        self.assertAlmostEqual(point5.ci_high, R_GOLDEN["km_a_at5_high"], places=6)
        pointb = self.km_b.at(5)
        self.assertAlmostEqual(pointb.ci_low, R_GOLDEN["km_b_at5_low"], places=6)
        self.assertAlmostEqual(pointb.ci_high, R_GOLDEN["km_b_at5_high"], places=6)

    def test_interval_always_contains_estimate_and_stays_in_unit_range(self):
        for km in (self.km_a, self.km_b):
            for point in km.points:
                if point.ci_low is None or point.ci_high is None:
                    continue
                self.assertLessEqual(point.ci_low, point.survival + 1e-12)
                self.assertGreaterEqual(point.ci_high, point.survival - 1e-12)
                self.assertGreaterEqual(point.ci_low, 0.0)
                self.assertLessEqual(point.ci_high, 1.0)

    def test_median_and_brookmeyer_crowley_interval(self):
        self.assertEqual(self.km_a.median, R_GOLDEN["median_a"])
        self.assertEqual(self.km_b.median, R_GOLDEN["median_b"])
        low, high = self.km_a.median_ci
        self.assertEqual(low, R_GOLDEN["median_a_low"])
        self.assertIsNone(high)  # never reaches 0.5 inside follow-up
        low_b, _ = self.km_b.median_ci
        self.assertEqual(low_b, R_GOLDEN["median_b_low"])

    def test_risk_table(self):
        self.assertEqual(self.km_a.risk_table([0, 3, 5, 8]), [5, 4, 2, 0])
        self.assertEqual(self.km_b.risk_table([0, 3, 5, 9]), [7, 7, 5, 1])

    def test_estimate_is_non_increasing(self):
        values = [1.0] + [p.survival for p in self.km_b.points]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_estimate_before_first_event_is_one(self):
        point = self.km_b.at(0.5)
        self.assertEqual(point.survival, 1.0)
        self.assertEqual(point.se, 0.0)

    def test_confidence_type_alternatives(self):
        log = kaplan_meier.fit_km([2, 3, 4], [1, 1, 0], conf_type="log")
        plain = kaplan_meier.fit_km([2, 3, 4], [1, 1, 0], conf_type="plain")
        self.assertLess(log.at(3).ci_low, log.at(3).survival)
        self.assertLess(plain.at(3).ci_low, plain.at(3).survival)
        with self.assertRaises(ValueError):
            kaplan_meier.fit_km([1], [1], conf_type="bogus")

    def test_group_split(self):
        fits = kaplan_meier.fit_km_by_group(SMALL.times, SMALL.events, SMALL.groups)
        self.assertEqual(sorted(fits), ["A", "B"])
        self.assertEqual(fits["A"].n, 5)
        self.assertEqual(fits["A"].events, 4)
        self.assertEqual(fits["A"].censored, 1)

    def test_rejects_empty_and_mismatched_input(self):
        with self.assertRaises(ValueError):
            kaplan_meier.fit_km([], [])
        with self.assertRaises(ValueError):
            kaplan_meier.fit_km([1, 2], [1])


# --------------------------------------------------------------------------
class LogRankTest(unittest.TestCase):
    def test_logrank_matches_r(self):
        result = logrank.logrank_test(SMALL.times, SMALL.events, SMALL.groups)
        self.assertAlmostEqual(result.statistic, R_GOLDEN["logrank_chisq"], places=10)
        self.assertAlmostEqual(result.p_value, R_GOLDEN["logrank_p"], places=10)
        self.assertEqual(result.df, 1)

    def test_peto_weight_matches_r_rho1(self):
        result = logrank.peto_test(SMALL.times, SMALL.events, SMALL.groups)
        self.assertAlmostEqual(result.statistic, R_GOLDEN["peto_chisq"], places=10)

    def test_three_group_quadratic_form_matches_r(self):
        groups = ["I", "II", "I", "II", "III", "I", "II", "I", "II", "III", "III", "I"]
        result = logrank.logrank_test(SMALL.times, SMALL.events, groups)
        self.assertEqual(result.df, 2)
        self.assertAlmostEqual(result.statistic, R_GOLDEN["logrank3_chisq"], places=10)

    def test_observed_and_expected_balance(self):
        result = logrank.logrank_test(SMALL.times, SMALL.events, SMALL.groups)
        self.assertAlmostEqual(sum(result.observed), sum(result.expected), places=9)
        self.assertAlmostEqual(sum(result.o_minus_e), 0.0, places=9)
        self.assertAlmostEqual(result.observed[0], 4.0, places=12)

    def test_gehan_and_tarone_ware_ordering(self):
        gehan = logrank.breslow_test(SMALL.times, SMALL.events, SMALL.groups)
        tarone = logrank.tarone_ware_test(SMALL.times, SMALL.events, SMALL.groups)
        peto = logrank.peto_test(SMALL.times, SMALL.events, SMALL.groups)
        for result in (gehan, tarone, peto):
            self.assertEqual(result.df, 1)
            self.assertTrue(0.0 <= result.p_value <= 1.0)
            self.assertGreater(result.statistic, 0.0)
        self.assertNotAlmostEqual(gehan.statistic, tarone.statistic, places=6)

    def test_all_tests_and_constants(self):
        results = logrank.all_tests(SMALL.times, SMALL.events, SMALL.groups)
        self.assertEqual([r.test for r in results], list(logrank.TESTS))

    def test_rejects_single_group(self):
        with self.assertRaises(ValueError):
            logrank.logrank_test([1, 2], [1, 1], ["A", "A"])


# --------------------------------------------------------------------------
class CoxTest(unittest.TestCase):
    def test_univariable_matches_r(self):
        ages = [50, 55, 60, 65, 70, 52, 58, 61, 66, 71, 74, 49]
        result = cox.fit_cox(SMALL.times, SMALL.events, {"age": ages})
        coefficient = result.coefficients[0]
        self.assertAlmostEqual(coefficient.beta, R_GOLDEN["cox_beta"], places=8)
        self.assertAlmostEqual(coefficient.se, R_GOLDEN["cox_se"], places=8)
        self.assertAlmostEqual(coefficient.p_value, R_GOLDEN["cox_p"], places=8)
        self.assertAlmostEqual(result.lr_statistic, R_GOLDEN["cox_lrt"], places=8)
        self.assertAlmostEqual(result.c_index, R_GOLDEN["cox_c"], places=10)

    def test_hazard_ratio_and_interval(self):
        ages = [50, 55, 60, 65, 70, 52, 58, 61, 66, 71, 74, 49]
        coefficient = cox.fit_cox(SMALL.times, SMALL.events, {"age": ages}).coefficients[0]
        self.assertAlmostEqual(coefficient.hr, math.exp(coefficient.beta), places=14)
        self.assertLess(coefficient.ci_low, coefficient.hr)
        self.assertGreater(coefficient.ci_high, coefficient.hr)
        self.assertAlmostEqual(
            math.log(coefficient.ci_high) - coefficient.beta,
            coefficient.beta - math.log(coefficient.ci_low),
            places=12,
        )

    def test_multivariable_recovers_two_effects(self):
        data = dataset.load_csv(str(DEMO), covariate_columns=["age", "stage"])
        result = cox.fit_cox_from_rows(data.rows, ["age", "stage"])
        names = [c.name for c in result.coefficients]
        self.assertEqual(names, ["age", "stage_II", "stage_III"])
        self.assertEqual(result.reference_levels, {"stage": "I"})
        self.assertEqual(result.lr_df, 3)
        self.assertTrue(result.converged)
        self.assertTrue(0.5 < result.c_index < 0.75)

    def test_c_index_limits(self):
        # Checked directly on risk scores so the test does not depend on fitting
        # a model whose maximum-likelihood estimate runs to infinity.
        from surv_calc.cox import _harrell_c

        times = [1.0, 2.0, 3.0, 4.0]
        events = [1, 1, 1, 1]
        self.assertAlmostEqual(_harrell_c(times, events, [4.0, 3.0, 2.0, 1.0]), 1.0, places=12)
        self.assertAlmostEqual(_harrell_c(times, events, [1.0, 2.0, 3.0, 4.0]), 0.0, places=12)
        self.assertAlmostEqual(_harrell_c(times, events, [1.0, 1.0, 1.0, 1.0]), 0.5, places=12)

    def test_c_index_tie_conventions(self):
        # A pair tied on time counts only when exactly one member had an event;
        # tied scores contribute one half.
        from surv_calc.cox import _harrell_c

        self.assertAlmostEqual(_harrell_c([1.0, 1.0], [1, 0], [2.0, 1.0]), 1.0, places=12)
        self.assertAlmostEqual(_harrell_c([1.0, 2.0], [1, 1], [3.0, 3.0]), 0.5, places=12)
        self.assertTrue(math.isnan(_harrell_c([1.0, 1.0], [1, 1], [2.0, 1.0])))

    def test_gradient_vanishes_at_the_solution(self):
        data = dataset.load_csv(str(DEMO), covariate_columns=["age", "stage"])
        design = cox.build_design(data.rows, ["age", "stage"])
        beta = [c.beta for c in cox.fit_cox_from_rows(data.rows, ["age", "stage"]).coefficients]
        _, gradient, _ = cox._evaluate(data.times, data.events, design.columns, beta)
        self.assertLess(max(abs(g) for g in gradient), 1e-7)

    def test_design_matrix_reference_levels(self):
        rows = [dataset.Row(1, 1, "A", {"s": "II"}), dataset.Row(2, 1, "A", {"s": "III"}), dataset.Row(3, 0, "A", {"s": "II"})]
        design = cox.build_design(rows, ["s"])
        self.assertEqual(design.names, ["s_III"])
        self.assertEqual(design.reference_levels["s"], "II")

    def test_rejects_unsupported_ties(self):
        with self.assertRaises(ValueError):
            cox.fit_cox([1, 2], [1, 1], {"x": [1.0, 2.0]}, ties="efron")


# --------------------------------------------------------------------------
class RMSTTest(unittest.TestCase):
    def test_matches_r_rmean(self):
        km_a = kaplan_meier.fit_km([2, 3, 4, 5, 6], [1, 1, 0, 1, 1], "A")
        result = rmst.rmst_from_km(km_a, 6.0)
        self.assertAlmostEqual(result.rmst, R_GOLDEN["rmst_a_tau6"], places=6)
        self.assertAlmostEqual(result.se, R_GOLDEN["rmst_a_tau6_se"], places=5)
        km_b = kaplan_meier.fit_km([3, 4, 5, 6, 7, 8, 9], [1, 1, 1, 0, 1, 1, 0], "B")
        self.assertAlmostEqual(rmst.rmst_from_km(km_b, 9.0).rmst, R_GOLDEN["rmst_b_tau9"], places=6)

    def test_area_of_a_flat_curve(self):
        km = kaplan_meier.fit_km([100, 200], [0, 0], "flat")
        # Every subject is censored, so the curve is 1 everywhere.
        self.assertAlmostEqual(rmst.rmst_from_km(km, 10.0).rmst, 10.0, places=12)

    def test_difference_and_inference(self):
        comparison = rmst.compare_rmst(SMALL.times, SMALL.events, SMALL.groups, 6.0)
        self.assertAlmostEqual(comparison.difference, comparison.group_a.rmst - comparison.group_b.rmst, places=12)
        self.assertAlmostEqual(comparison.se, math.hypot(comparison.group_a.se, comparison.group_b.se), places=12)
        self.assertLess(comparison.ci_low, comparison.difference)
        self.assertGreater(comparison.ci_high, comparison.difference)
        self.assertTrue(0.0 <= comparison.p_value <= 1.0)

    def test_tau_beyond_follow_up_is_rejected(self):
        km = kaplan_meier.fit_km([2, 3, 4], [1, 1, 0], "A")
        with self.assertRaises(ValueError):
            rmst.rmst_from_km(km, 99.0)

    def test_requires_two_groups(self):
        with self.assertRaises(ValueError):
            rmst.compare_rmst([1, 2, 3], [1, 1, 1], ["A", "A", "A"], 2.0)


# --------------------------------------------------------------------------
class SvgTest(unittest.TestCase):
    def _fits(self):
        data = dataset.load_csv(str(DEMO), covariate_columns=["age", "stage"])
        return {
            label: kaplan_meier.fit_km(data.subset(label).times, data.subset(label).events, label)
            for label in data.group_labels
        }

    def test_output_is_well_formed_xml(self):
        svg = svg_plots.render_km_svg(self._fits())
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("Number at risk", svg)

    def test_byte_level_determinism(self):
        first = svg_plots.render_km_svg(self._fits(), show_ci=True)
        second = svg_plots.render_km_svg(self._fits(), show_ci=True)
        self.assertEqual(first, second)
        self.assertEqual(first.encode("utf-8"), second.encode("utf-8"))

    def test_no_volatile_content(self):
        svg = svg_plots.render_km_svg(self._fits())
        self.assertNotIn("<script", svg)
        self.assertNotIn("http://www.w3.org/1999/xlink", svg)
        self.assertNotRegex(svg, r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")

    def test_gallery_matches_generator(self):
        import make_gallery

        self.assertEqual(make_gallery.build_svg(show_ci=True), GALLERY.read_text(encoding="utf-8"))

    def test_single_group_renders(self):
        km = kaplan_meier.fit_km([1, 2, 3], [1, 1, 0], "one")
        svg = svg_plots.render_km_svg({"one": km})
        ET.fromstring(svg)
        self.assertIn("Number at risk", svg)

    def test_ticks_cover_the_axis(self):
        ticks = svg_plots.nice_ticks(48)
        self.assertEqual(ticks[0], 0.0)
        self.assertGreaterEqual(ticks[-1], 48)
        self.assertTrue(all(b > a for a, b in zip(ticks, ticks[1:])))


# --------------------------------------------------------------------------
class DatasetTest(unittest.TestCase):
    def test_loads_demo_files(self):
        data = dataset.load_csv(str(DEMO))
        self.assertEqual(len(data), 180)
        self.assertEqual(data.group_labels, ["Control", "Treatment"])
        self.assertTrue(all(row.covariates == {} for row in data.rows))

    def test_rejects_missing_column(self):
        with self.assertRaises(dataset.DataError):
            dataset.load_csv(str(DEMO), time_column="nope")

    def test_rejects_bad_event_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("time,event,group\n1,maybe,A\n", encoding="utf-8")
            with self.assertRaises(dataset.DataError):
                dataset.load_csv(str(path))

    def test_synthetic_marker_present(self):
        for path in (DEMO, DEMO_ICU):
            with open(path, encoding="utf-8") as handle:
                header = handle.readline().strip().split(",")
                self.assertIn("synthetic_demo_only", header)
                self.assertTrue(all(line.rstrip("\n").endswith(",yes") for line in handle))


# --------------------------------------------------------------------------
class CliTest(unittest.TestCase):
    def test_km_human_output(self):
        result = run_cli(["km", str(DEMO), "--landmarks", "12,24,36"])
        self.assertIn("Kaplan-Meier estimates", result.stdout)
        self.assertIn("Number at risk", result.stdout)
        self.assertIn("Control", result.stdout)

    def test_km_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "km.json"
            run_cli(["km", str(DEMO), "--landmarks", "12,24", "--json", str(out), "--quiet"])
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["command"], "km")
            self.assertEqual(sorted(payload["groups"]), ["Control", "Treatment"])
            self.assertIn("median", payload["groups"]["Control"])

    def test_km_markdown(self):
        result = run_cli(["km", str(DEMO), "--landmarks", "12,24", "--markdown"])
        self.assertIn("| Group | n | Events | Median (95% CI) |", result.stdout)

    def test_km_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "km.svg"
            run_cli(["km", str(DEMO), "--svg", str(out), "--quiet"])
            ET.fromstring(out.read_text(encoding="utf-8"))

    def test_logrank_output(self):
        result = run_cli(["logrank", str(DEMO)])
        for name in ("logrank", "breslow", "tarone-ware", "peto"):
            self.assertIn(name, result.stdout)

    def test_cox_output(self):
        result = run_cli(["cox", str(DEMO), "--covariates", "age,stage"])
        self.assertIn("Harrell's C-index", result.stdout)
        self.assertIn("univariable", result.stdout)
        self.assertIn("multivariable", result.stdout)

    def test_rmst_output(self):
        result = run_cli(["rmst", str(DEMO), "--tau", "24"])
        self.assertIn("Restricted mean survival time", result.stdout)
        self.assertIn("95% CI", result.stdout)

    def test_bad_input_exits_with_message(self):
        result = run_cli(["km", str(DEMO), "--time-column", "nope"], expect=2)
        self.assertIn("missing column", result.stderr)


# --------------------------------------------------------------------------
class ComplianceTest(unittest.TestCase):
    # Written as patterns rather than literals so this module does not trip its
    # own scan, and so the scan tolerates stray whitespace or a line break
    # inside a claim.
    BANNED_PATTERNS = [
        r"impact\s+factor",
        r"\bjcr\b",
        r"中\s*科院",
        r"分\s*区",
        r"zot[e]ro",
        r"sci[-\s]?hub",
        r"payw[a]ll",
        r"付费\s*墙",
        r"sal[a]ry",
        r"工\s*资",
        r"薪\s*资",
        r"endorsed\s+by",
        r"医院\s*官方",
        r"诊断\s*建议",
        r"治疗\s*建议",
        r"clinical\s+decision\s+support",
    ]

    def _text_files(self):
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in {".git", ".venv", "__pycache__", "dist", "build", ".mypy_cache"} for part in path.parts):
                continue
            if path.suffix.lower() in {".md", ".py", ".toml", ".cff", ".txt", ".yml", ".yaml", ".r", ".csv", ".svg"} or path.name in {"LICENSE"}:
                yield path

    def test_no_banned_claims(self):
        hits = []
        for path in self._text_files():
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pattern in self.BANNED_PATTERNS:
                if re.search(pattern, text, re.IGNORECASE):
                    for lineno, line in enumerate(text.splitlines(), 1):
                        if re.search(pattern, line, re.IGNORECASE):
                            hits.append(f"{path.relative_to(ROOT)}:{lineno}: /{pattern}/")
        self.assertEqual(hits, [], "banned claim found:\n" + "\n".join(hits))

    def test_no_personal_identifiers_in_data(self):
        email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
        phone = re.compile(r"(?<!\d)(?:\+?86)?1[3-9]\d{9}(?!\d)")
        for path in ROOT.glob("data/*.csv"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(email.search(text), f"email-like value in {path.name}")
            self.assertIsNone(phone.search(text), f"phone-like value in {path.name}")

    def test_disclaimer_present(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("synthetic", readme.lower())
        self.assertIn("not a medical diagnosis", readme.lower())


# --------------------------------------------------------------------------
class JikeyanUrlTest(unittest.TestCase):
    URL_PATTERN = re.compile(r"https://jikeyan\.cn/[^\s)\]\"'<>|]*")

    def _sitemap_urls(self):
        if not SITEMAP_DIR.is_dir():
            self.skipTest(f"sitemap directory not available: {SITEMAP_DIR}")
        urls = set()
        for path in sorted(SITEMAP_DIR.glob("sitemap-*.xml")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            urls.update(re.findall(r"<loc>([^<]+)</loc>", text))
        if not urls:
            self.skipTest("no <loc> entries found in sitemap files")
        return urls

    def test_every_referenced_url_exists_in_sitemap(self):
        sitemap = self._sitemap_urls()
        referenced = {}
        for path in sorted(ROOT.rglob("*.md")):
            if ".git" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for match in self.URL_PATTERN.finditer(text):
                url = match.group(0).rstrip(".,;")
                referenced.setdefault(url, set()).add(path.name)
        self.assertTrue(referenced, "README should reference the jikeyan source pages")
        missing = {u: sorted(v) for u, v in referenced.items() if u not in sitemap}
        self.assertEqual(missing, {}, f"URLs not present in sitemap: {missing}")

    def test_manifest_urls_exist_in_sitemap(self):
        manifest_path = ROOT / "docs" / "jikeyan-links.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sitemap = self._sitemap_urls()
        for group in manifest["groups"]:
            for entry in group["links"]:
                self.assertIn(entry["url"], sitemap, f"{entry['url']} missing from sitemap")


# --------------------------------------------------------------------------
class RCrossCheckTest(unittest.TestCase):
    """Runs R's survival package against the same data and compares numbers."""

    TOLERANCE = 1e-6

    @classmethod
    def setUpClass(cls):
        cls.rscript = shutil.which("Rscript")
        if not cls.rscript:
            raise unittest.SkipTest("Rscript not installed; skipping R cross-check")
        probe = subprocess.run(
            [cls.rscript, "-e", 'cat(requireNamespace("survival", quietly=TRUE))'],
            capture_output=True,
            text=True,
        )
        if probe.stdout.strip() != "TRUE":
            raise unittest.SkipTest("R package 'survival' not installed; skipping cross-check")
        script = ROOT / "examples" / "r_survival_cross_check.R"
        proc = subprocess.run(
            [cls.rscript, str(script), str(DEMO)],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        if proc.returncode != 0 or "DONE" not in proc.stdout:
            raise AssertionError(f"R script failed:\n{proc.stdout}\n{proc.stderr}")
        cls.reference = {}
        for line in proc.stdout.splitlines():
            if " = " in line:
                key, value = line.split(" = ", 1)
                cls.reference[key.strip()] = value.strip()

    def reference_float(self, key):
        self.assertIn(key, self.reference, f"R output missing {key}")
        return float(self.reference[key])

    def assert_close(self, ours, r_value, label):
        if math.isnan(ours) or math.isnan(r_value):
            self.assertEqual(math.isnan(ours), math.isnan(r_value), label)
            return
        self.assertLessEqual(
            abs(ours - r_value),
            self.TOLERANCE * max(1.0, abs(r_value)),
            f"{label}: ours={ours!r} R={r_value!r}",
        )

    def test_versions_reported(self):
        self.assertRegex(self.reference["R_VERSION"], r"^\d+\.\d+")
        self.assertRegex(self.reference["SURVIVAL_VERSION"], r"^\d+\.\d+")

    def test_kaplan_meier_landmarks(self):
        data = dataset.load_csv(str(DEMO))
        fits = kaplan_meier.fit_km_by_group(data.times, data.events, data.groups)
        for label, km in fits.items():
            self.assertEqual(km.n, int(self.reference_float(f"KM_{label}_N")))
            self.assertEqual(km.events, int(self.reference_float(f"KM_{label}_EVENTS")))
            self.assert_close(km.median, self.reference_float(f"KM_{label}_MEDIAN"), f"{label} median")
            low, high = km.median_ci
            if low is not None:
                self.assert_close(low, self.reference_float(f"KM_{label}_MEDIAN_LCL"), f"{label} median lower")
            for t in (12, 24, 36):
                point = km.at(t)
                self.assert_close(point.survival, self.reference_float(f"KM_{label}_T{t}_S"), f"{label} S({t})")
                self.assert_close(point.se, self.reference_float(f"KM_{label}_T{t}_SE"), f"{label} SE({t})")
                self.assert_close(point.ci_low, self.reference_float(f"KM_{label}_T{t}_LCL"), f"{label} LCL({t})")
                self.assert_close(point.ci_high, self.reference_float(f"KM_{label}_T{t}_UCL"), f"{label} UCL({t})")
                self.assertEqual(point.n_risk, int(self.reference_float(f"KM_{label}_T{t}_NRISK")))

    def test_logrank_family(self):
        data = dataset.load_csv(str(DEMO))
        mapping = {
            "LOGRANK": logrank.logrank_test(data.times, data.events, data.groups),
            "PETO": logrank.peto_test(data.times, data.events, data.groups),
        }
        for key, result in mapping.items():
            self.assert_close(result.statistic, self.reference_float(f"{key}_CHISQ"), f"{key} chisq")
            self.assert_close(result.p_value, self.reference_float(f"{key}_P"), f"{key} p")

    def test_gehan_and_tarone_ware_against_r_risk_sets(self):
        data = dataset.load_csv(str(DEMO))
        for key, test in (("GEHAN", "breslow"), ("TARONE", "tarone-ware")):
            result = logrank.weighted_test(data.times, data.events, data.groups, test)
            self.assert_close(result.statistic, self.reference_float(f"{key}_CHISQ"), f"{key} chisq")
            self.assert_close(result.p_value, self.reference_float(f"{key}_P"), f"{key} p")

    def test_cox_models(self):
        data = dataset.load_csv(str(DEMO), covariate_columns=["age", "stage"])
        for key, covariates in (("AGE", ["age"]), ("STAGE", ["stage"]), ("MULTI", ["age", "stage"])):
            model = cox.fit_cox_from_rows(data.rows, covariates)
            self.assert_close(model.loglik_full, self.reference_float(f"COX_{key}_LOGLIK"), f"{key} loglik")
            self.assert_close(model.lr_statistic, self.reference_float(f"COX_{key}_LRT"), f"{key} LRT")
            self.assert_close(model.lr_p_value, self.reference_float(f"COX_{key}_LRT_P"), f"{key} LRT p")
            self.assert_close(model.c_index, self.reference_float(f"COX_{key}_CONCORDANCE"), f"{key} C-index")
            for coefficient in model.coefficients:
                stem = f"COX_{key}_{coefficient.name.replace('_', '')}"
                self.assert_close(coefficient.beta, self.reference_float(f"{stem}_BETA"), f"{stem} beta")
                self.assert_close(coefficient.se, self.reference_float(f"{stem}_SE"), f"{stem} se")
                self.assert_close(coefficient.z, self.reference_float(f"{stem}_Z"), f"{stem} z")
                self.assert_close(coefficient.hr, self.reference_float(f"{stem}_HR"), f"{stem} HR")

    def test_rmst_matches_survfit_rmean(self):
        data = dataset.load_csv(str(DEMO))
        for tau in (24, 36):
            comparison = rmst.compare_rmst(data.times, data.events, data.groups, float(tau))
            for label, block in (("Control", comparison.group_a), ("Treatment", comparison.group_b)):
                self.assert_close(block.rmst, self.reference_float(f"RMST_{label}_T{tau}_RMEAN"), f"{label} RMST({tau})")
                self.assert_close(block.se, self.reference_float(f"RMST_{label}_T{tau}_RMEAN_SE"), f"{label} SE({tau})")

    def test_rmst_difference_scale(self):
        data = dataset.load_csv(str(DEMO))
        comparison = rmst.compare_rmst(data.times, data.events, data.groups, 24.0)
        self.assert_close(comparison.difference, self.reference_float("RMST_DIFF"), "delta RMST")
        bootstrap = self.reference_float("RMST_DIFF_BOOT_SE")
        # The analytic standard error should sit near the bootstrap scale.
        self.assertLess(abs(comparison.se / bootstrap - 1.0), 0.35)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    unittest.main(verbosity=2)
