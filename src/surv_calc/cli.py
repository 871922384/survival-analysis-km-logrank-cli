"""``surv-calc``: a thin, scriptable command line over the estimators.

Four subcommands mirror the four analysis steps people actually ask for:

    surv-calc km       cohort.csv --landmarks 12,24,36 --svg km.svg --markdown
    surv-calc logrank  cohort.csv
    surv-calc cox      cohort.csv --covariates age,stage
    surv-calc rmst     cohort.csv --tau 24

Every subcommand can also emit ``--json`` so results can be piped into a
notebook, a manuscript table generator or a downstream agent.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Sequence

from . import cox as cox_module
from . import kaplan_meier, logrank, rmst, svg_plots
from .dataset import DataError, load_csv
from .stats_math import fmt


def _split(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _number(value: float | None) -> float | None:
    """JSON-safe float: full precision, or ``None`` where a float is undefined."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    return float(value)


def _load(args: argparse.Namespace):
    covariates = _split(args.covariates) if getattr(args, "covariates", None) else []
    return load_csv(
        args.csv,
        time_column=args.time_column,
        event_column=args.event_column,
        group_column=args.group_column,
        covariate_columns=covariates,
    )


def _write_json(payload: dict, path: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    if path and path != "-":
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)


# --------------------------------------------------------------------------
# km
# --------------------------------------------------------------------------
def cmd_km(args: argparse.Namespace) -> int:
    data = _load(args)
    landmarks = [float(v) for v in _split(args.landmarks)] if args.landmarks else []
    fits = {label: kaplan_meier.fit_km(data.subset(label).times, data.subset(label).events, label)
            for label in data.group_labels}

    payload = {
        "command": "km",
        "conf_type": args.conf_type,
        "groups": {},
    }
    for label, km in fits.items():
        low, high = km.median_ci
        payload["groups"][label] = {
            "n": km.n,
            "events": km.events,
            "censored": km.censored,
            "median": _number(km.median),
            "median_ci_low": _number(low),
            "median_ci_high": _number(high),
            "landmarks": {
                f"{value:g}": {
                    "survival": _number(km.at(value).survival),
                    "se": _number(km.at(value).se),
                    "ci_low": _number(km.at(value).ci_low),
                    "ci_high": _number(km.at(value).ci_high),
                    "n_risk": km.number_at_risk(value),
                }
                for value in landmarks
            },
            "life_table": [
                {
                    "time": point.time,
                    "n_risk": point.n_risk,
                    "n_event": point.n_event,
                    "n_censor": point.n_censor,
                    "survival": _number(point.survival),
                    "se": _number(point.se),
                    "ci_low": _number(point.ci_low),
                    "ci_high": _number(point.ci_high),
                }
                for point in km.points
            ],
        }

    if args.json:
        _write_json(payload, args.json)

    if not args.quiet:
        _print_km(payload, fits, landmarks, as_markdown=args.markdown)

    if args.svg:
        # Optional headline statistics are embedded so a figure stands alone.
        annotations = list(args.annotate or [])
        if len(fits) >= 2:
            result = logrank.logrank_test(data.times, data.events, data.groups)
            annotations.insert(0, f"Log-rank p = {_p_text(result.p_value)}")
        svg_plots.write_km_svg(
            args.svg,
            fits,
            title=args.title,
            x_label=args.x_label,
            y_label=args.y_label,
            show_ci=args.ci,
            annotations=annotations,
        )
        if not args.quiet:
            sys.stdout.write(f"\nWrote {args.svg}\n")
    return 0


def _p_text(p: float) -> str:
    if p != p:
        return "NA"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}".rstrip("0").rstrip(".")


def _print_km(payload: dict, fits: dict, landmarks: Sequence[float], as_markdown: bool) -> None:
    if as_markdown:
        sys.stdout.write("| Group | n | Events | Median (95% CI) |\n|---|---:|---:|---|\n")
        for label, info in payload["groups"].items():
            median = fmt(info["median"], 1) if info["median"] is not None else "not reached"
            ci = "NA"
            if info["median_ci_low"] is not None:
                ci = f"{fmt(info['median_ci_low'], 1)}-"
                ci += fmt(info["median_ci_high"], 1) if info["median_ci_high"] is not None else "NA"
            sys.stdout.write(f"| {label} | {info['n']} | {info['events']} | {median} ({ci}) |\n")
    else:
        sys.stdout.write("Kaplan-Meier estimates (Greenwood SE, log-log 95% CI)\n")
        for label, info in payload["groups"].items():
            median = fmt(info["median"], 1) if info["median"] is not None else "not reached"
            low = fmt(info["median_ci_low"], 1) if info["median_ci_low"] is not None else "NA"
            high = fmt(info["median_ci_high"], 1) if info["median_ci_high"] is not None else "NA"
            sys.stdout.write(
                f"\n{label}: n={info['n']}, events={info['events']}, censored={info['censored']}\n"
                f"  median survival {median} (95% CI {low} to {high})\n"
            )

    if landmarks:
        if as_markdown:
            header = "| Group | " + " | ".join(f"S({t:g})" for t in landmarks) + " |"
            sys.stdout.write("\n" + header + "\n|" + "---|" * (len(landmarks) + 1) + "\n")
            for label, info in payload["groups"].items():
                cells = []
                for value in landmarks:
                    item = info["landmarks"][f"{value:g}"]
                    cells.append(
                        f"{fmt(item['survival'], 3)} ({fmt(item['ci_low'], 3)}-{fmt(item['ci_high'], 3)})"
                    )
                sys.stdout.write(f"| {label} | " + " | ".join(cells) + " |\n")
        else:
            sys.stdout.write("\nSurvival at landmark times (95% CI)\n")
            for label, info in payload["groups"].items():
                line = f"  {label:>12}: "
                for value in landmarks:
                    item = info["landmarks"][f"{value:g}"]
                    line += (
                        f"{value:g}={fmt(item['survival'], 3)} "
                        f"({fmt(item['ci_low'], 3)}-{fmt(item['ci_high'], 3)})  "
                    )
                sys.stdout.write(line.rstrip() + "\n")

    sys.stdout.write("\nNumber at risk\n")
    for label, info in payload["groups"].items():
        counts = ", ".join(
            f"{value:g}: {info['landmarks'][f'{value:g}']['n_risk']}" for value in landmarks
        ) if landmarks else f"0: {info['n']}"
        sys.stdout.write(f"  {label:>12}: {counts}\n")


# --------------------------------------------------------------------------
# logrank
# --------------------------------------------------------------------------
def cmd_logrank(args: argparse.Namespace) -> int:
    data = _load(args)
    if len(data.group_labels) < 2:
        raise DataError("log-rank needs at least two groups; check the group column")

    results = logrank.all_tests(data.times, data.events, data.groups)
    payload = {
        "command": "logrank",
        "groups": data.group_labels,
        "tests": [
            {
                "test": r.test,
                "weight": r.weight,
                "statistic": _number(r.statistic),
                "df": r.df,
                "p_value": _number(r.p_value),
                "observed": [_number(v) for v in r.observed],
                "expected": [_number(v) for v in r.expected],
            }
            for r in results
        ],
    }
    if args.json:
        _write_json(payload, args.json)

    if not args.quiet:
        sys.stdout.write(f"Survival comparison across {len(data.group_labels)} groups\n\n")
        rows = [
            (result.test, result.weight, f"{result.statistic:.4f}", str(result.df), _p_text(result.p_value))
            for result in results
        ]
        headers = ("test", "weight", "chi-square", "df", "p")
        widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(5)]
        sys.stdout.write(
            f"{headers[0].ljust(widths[0])}  {headers[1].rjust(widths[1])}  "
            f"{headers[2].rjust(widths[2])}  {headers[3].rjust(widths[3])}  {headers[4].rjust(widths[4])}\n"
        )
        for row in rows:
            sys.stdout.write(
                f"{row[0].ljust(widths[0])}  {row[1].rjust(widths[1])}  "
                f"{row[2].rjust(widths[2])}  {row[3].rjust(widths[3])}  {row[4].rjust(widths[4])}\n"
            )
        if len(data.group_labels) == 2:
            first = results[0]
            obs = ", ".join(f"{v:g}" for v in first.observed)
            exp = ", ".join(f"{v:.2f}" for v in first.expected)
            sys.stdout.write(
                f"\nObserved events ({', '.join(first.labels)}): {obs}\n"
                f"Expected under the null:            {exp}\n"
            )
        sys.stdout.write(
            "\nNote: R's survdiff(rho=1) uses the Peto-Peto weight S(t-), reported here as 'peto'.\n"
            "      'breslow' is the literal Gehan-Breslow weight n(t); 'tarone-ware' uses sqrt(n(t)).\n"
        )
    return 0


# --------------------------------------------------------------------------
# cox
# --------------------------------------------------------------------------
def cmd_cox(args: argparse.Namespace) -> int:
    data = _load(args)
    covariates = _split(args.covariates)
    if not covariates:
        raise DataError("--covariates is required, e.g. --covariates age,stage")

    models = {}
    for single in covariates:
        models[single] = cox_module.fit_cox_from_rows(data.rows, [single])
    if len(covariates) > 1:
        models["all"] = cox_module.fit_cox_from_rows(data.rows, covariates)

    payload = {
        "command": "cox",
        "n": len(data.rows),
        "events": sum(data.events),
        "ties": "breslow",
        "models": {},
    }
    for name, model in models.items():
        payload["models"][name] = {
            "covariates": [c.name for c in model.coefficients],
            "reference_levels": model.reference_levels,
            "coefficients": [
                {
                    "name": c.name,
                    "beta": _number(c.beta),
                    "se": _number(c.se),
                    "hr": _number(c.hr),
                    "ci_low": _number(c.ci_low),
                    "ci_high": _number(c.ci_high),
                    "z": _number(c.z),
                    "p_value": _number(c.p_value),
                }
                for c in model.coefficients
            ],
            "log_likelihood": _number(model.loglik_full),
            "log_likelihood_null": _number(model.loglik_null),
            "lrt_statistic": _number(model.lr_statistic),
            "lrt_df": model.lr_df,
            "lrt_p_value": _number(model.lr_p_value),
            "harrell_c_index": _number(model.c_index),
            "converged": model.converged,
            "iterations": model.iterations,
        }
    if args.json:
        _write_json(payload, args.json)

    if not args.quiet:
        sys.stdout.write(
            f"Cox proportional hazards (Breslow ties), n={payload['n']}, events={payload['events']}\n"
        )
        for name, block in payload["models"].items():
            heading = "multivariable" if name == "all" else f"univariable: {name}"
            sys.stdout.write(f"\n-- {heading} --\n")
            rows = []
            for c in block["coefficients"]:
                rows.append(
                    (
                        c["name"],
                        f"{c['beta']:.4f}",
                        f"{c['se']:.4f}",
                        f"{c['hr']:.3f}",
                        f"{c['ci_low']:.3f}-{c['ci_high']:.3f}",
                        f"{c['z']:.3f}",
                        _p_text(c["p_value"]),
                    )
                )
            headers = ("term", "beta", "SE", "HR", "95% CI", "z", "p")
            widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(7)]
            sys.stdout.write(
                "  ".join(headers[i].rjust(widths[i]) for i in range(7)) + "\n"
            )
            for row in rows:
                sys.stdout.write(
                    "  ".join(row[i].rjust(widths[i]) for i in range(7)) + "\n"
                )
            sys.stdout.write(
                f"\nLR test: chi-square {block['lrt_statistic']:.4f} on {block['lrt_df']} df, "
                f"p = {_p_text(block['lrt_p_value'])}\n"
                f"Harrell's C-index: {block['harrell_c_index']:.4f}\n"
            )
    return 0


# --------------------------------------------------------------------------
# rmst
# --------------------------------------------------------------------------
def cmd_rmst(args: argparse.Namespace) -> int:
    data = _load(args)
    labels = data.group_labels
    if len(labels) != 2:
        raise DataError("rmst compares exactly two groups; found " + ", ".join(labels))

    comparison = rmst.compare_rmst(data.times, data.events, data.groups, args.tau)
    a, b = comparison.group_a, comparison.group_b
    payload = {
        "command": "rmst",
        "tau": args.tau,
        "groups": {
            a.label: {
                "n": a.n,
                "events": a.events,
                "rmst": _number(a.rmst),
                "se": _number(a.se),
                "ci_low": _number(a.ci_low),
                "ci_high": _number(a.ci_high),
            },
            b.label: {
                "n": b.n,
                "events": b.events,
                "rmst": _number(b.rmst),
                "se": _number(b.se),
                "ci_low": _number(b.ci_low),
                "ci_high": _number(b.ci_high),
            },
        },
        "difference": {
            "estimate": _number(comparison.difference),
            "se": _number(comparison.se),
            "ci_low": _number(comparison.ci_low),
            "ci_high": _number(comparison.ci_high),
            "z": _number(comparison.z),
            "p_value": _number(comparison.p_value),
            "direction": f"{a.label} - {b.label}",
        },
    }
    if args.json:
        _write_json(payload, args.json)

    if not args.quiet:
        sys.stdout.write(f"Restricted mean survival time, tau = {args.tau:g}\n\n")
        for label, info in payload["groups"].items():
            sys.stdout.write(
                f"  {label:>12}: RMST {fmt(info['rmst'], 3)} "
                f"(SE {fmt(info['se'], 3)}, 95% CI {fmt(info['ci_low'], 3)} to {fmt(info['ci_high'], 3)})\n"
            )
        diff = payload["difference"]
        sys.stdout.write(
            f"\n  {diff['direction']}: {fmt(diff['estimate'], 3)} "
            f"(95% CI {fmt(diff['ci_low'], 3)} to {fmt(diff['ci_high'], 3)}), "
            f"p = {_p_text(diff['p_value'])}\n"
        )
        sys.stdout.write(
            "\nThe difference is in the same time unit as the input; positive values "
            "favour the first group.\n"
        )
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="surv-calc",
        description="Zero-dependency clinical survival analysis: Kaplan-Meier, log-rank family, "
                    "Cox proportional hazards and RMST, with SVG figures.",
    )
    parser.add_argument("--version", action="version", version="surv-calc 1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("csv", help="input CSV file")
        p.add_argument("--time-column", default="time", help="survival time column (default: time)")
        p.add_argument("--event-column", default="event", help="event indicator column (default: event)")
        p.add_argument("--group-column", default="group", help="group column (default: group)")
        p.add_argument("--json", metavar="PATH", help="write machine-readable JSON to PATH (or - for stdout)")
        p.add_argument("--quiet", action="store_true", help="suppress the human-readable report")

    p_km = sub.add_parser("km", help="Kaplan-Meier estimates, landmarks and number at risk")
    common(p_km)
    p_km.add_argument("--landmarks", default="12,24,36", help="comma-separated landmark times")
    p_km.add_argument("--svg", metavar="PATH", help="write a self-contained SVG figure")
    p_km.add_argument("--ci", action="store_true", help="draw the 95% confidence band in the SVG")
    p_km.add_argument("--markdown", action="store_true", help="print the summary as a Markdown table")
    p_km.add_argument("--conf-type", default="log-log", choices=("log-log", "log", "plain"))
    p_km.add_argument("--annotate", action="append", metavar="TEXT",
                      help="extra annotation line inside the SVG (repeatable)")
    p_km.add_argument("--title", default="Kaplan-Meier survival estimates")
    p_km.add_argument("--x-label", default="Time (months)")
    p_km.add_argument("--y-label", default="Survival probability")
    p_km.set_defaults(func=cmd_km)

    p_lr = sub.add_parser("logrank", help="log-rank, Gehan-Breslow, Tarone-Ware and Peto-Peto tests")
    common(p_lr)
    p_lr.set_defaults(func=cmd_logrank)

    p_cox = sub.add_parser("cox", help="Cox proportional hazards regression with Harrell's C")
    common(p_cox)
    p_cox.add_argument("--covariates", required=True, help="comma-separated covariate columns")
    p_cox.set_defaults(func=cmd_cox)

    p_rmst = sub.add_parser("rmst", help="restricted mean survival time and its difference")
    common(p_rmst)
    p_rmst.add_argument("--tau", type=float, required=True, help="restriction horizon")
    p_rmst.set_defaults(func=cmd_rmst)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "json", None) == "-":
        # Keep stdout machine-readable when JSON is the requested format.
        args.quiet = True
    try:
        return args.func(args)
    except (DataError, ValueError) as exc:
        sys.stderr.write(f"surv-calc: {exc}\n")
        return 2
