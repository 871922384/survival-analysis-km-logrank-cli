# survival-analysis-km-logrank-cli

**Zero-dependency Python library and `surv-calc` CLI for clinical survival analysis** — Kaplan-Meier with Greenwood and log-log intervals, the log-rank test family, Cox proportional hazards with Harrell's C-index, restricted mean survival time, and a built-in deterministic SVG figure with a number-at-risk table.

**纯 Python 标准库、零第三方运行依赖的临床生存分析库与 `surv-calc` 命令行工具**，逐项与 R `survival` 包实跑对齐，并内置出版级矢量 SVG Kaplan-Meier 曲线（含风险人数表）。

[![CI](https://github.com/871922384/survival-analysis-km-logrank-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/survival-analysis-km-logrank-cli/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/871922384/survival-analysis-km-logrank-cli)
[![Dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)](https://github.com/871922384/survival-analysis-km-logrank-cli)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Kaplan-Meier example figure produced by this library](gallery/km_demo.svg)

*Above: `gallery/km_demo.svg`, rendered by this library from `data/demo_trial.csv`. Stepped curves, censoring ticks, 95% log-log confidence bands, log-rank p / hazard ratio / ΔRMST annotations and an aligned number-at-risk table — one file, no plotting library.*

---

## 为什么需要它 / Why this exists

Survival analysis is the single most common quantitative step in oncology, cardiology, ICU and clinical-epidemiology papers, and the tooling is split in an awkward way: R's `survival` package is the reference implementation but needs a full R stack; Python's options pull in pandas, NumPy, lifelines or matplotlib, which is heavy for a container, a CI job, or an AI agent that just needs a number.

This library is the narrow, careful middle: the estimators that account for the overwhelming majority of published analyses, implemented directly from the primary methodological literature in pure Python, validated number-by-number against `survival`, with a figure renderer that emits a self-contained SVG instead of depending on a plotting stack.

生存分析是肿瘤、心内、ICU 与临床流行病学论文里最高频的统计步骤，而现有工具的分工很尴尬：R 的 `survival` 是公认参照实现，但需要整套 R 环境；Python 侧的方案往往依赖 pandas / NumPy / lifelines / matplotlib，对一个容器、一条 CI 流水线或一个只需要一个数的 AI Agent 来说太重。

本项目取其中间那条窄路：把覆盖绝大多数已发表分析的那几个估计量，按原始方法学文献直接用纯 Python 实现，逐项与 `survival` 对账，并自带一个输出自包含 SVG 的绘图器，不依赖任何绘图栈。

---

## 安装 / Install

```bash
pip install .                     # from a clone
# or, for development
pip install -e ".[dev]"
```

Python ≥ 3.10. No runtime dependencies: `pyproject.toml` declares `dependencies = []`.

---

## 60 秒上手 / Quickstart

```bash
# 1. Kaplan-Meier: median, landmark survival, number at risk, and a figure
surv-calc km data/demo_trial.csv --landmarks 12,24,36 --svg km.svg

# 2. Log-rank family (log-rank, Gehan-Breslow, Tarone-Ware, Peto-Peto)
surv-calc logrank data/demo_trial.csv

# 3. Cox proportional hazards, univariable and multivariable, with Harrell's C
surv-calc cox data/demo_trial.csv --covariates age,stage

# 4. Restricted mean survival time and the between-arm difference
surv-calc rmst data/demo_trial.csv --tau 24
```

The multivariable block of the third command reads:

```
Cox proportional hazards (Breslow ties), n=180, events=118

-- multivariable --
     term    beta      SE     HR       95% CI      z       p
      age  0.0299  0.0102  1.030  1.010-1.051  2.936  0.0033
 stage_II  0.1082  0.2316  1.114  0.708-1.754  0.467  0.6404
stage_III  0.3635  0.2264  1.438  0.923-2.242  1.605  0.1084

LR test: chi-square 10.6514 on 3 df, p = 0.0138
Harrell's C-index: 0.5802
```

Every subcommand also takes `--json out.json` (or `--json -` for stdout) if you would rather feed the numbers to a table generator, a notebook or another agent.

---

## Python API

```python
import surv_calc

# Vectors in, results out — no DataFrame required.
times  = [2, 3, 4, 6, 7, 9, 10, 11]
events = [1, 1, 0, 1, 0, 1, 1, 0]
groups = ["A", "A", "A", "A", "B", "B", "B", "B"]

km = surv_calc.fit_km(times, events)
km.at(3).survival                  # step estimate at t = 3 -> 0.75
km.at(3).ci_low, km.at(3).ci_high  # log-log 95% interval
km.median, km.median_ci            # median and Brookmeyer-Crowley CI
km.risk_table([0, 3, 6])           # number at risk

surv_calc.logrank_test(times, events, groups).p_value       # 0.0207
surv_calc.peto_test(times, events, groups).statistic        # 4.8531
surv_calc.compare_rmst(times, events, groups, tau=6).difference   # -1.75

# Or point it at a study table. Column names stay explicit, so a mislabelled
# column fails loudly instead of silently inverting the analysis.
data  = surv_calc.load_csv("data/demo_trial.csv", covariate_columns=["age", "stage"])
model = surv_calc.fit_cox_from_rows(data.rows, ["age", "stage"])
model.coefficients[0].hr, model.coefficients[0].ci_low, model.c_index   # 1.030, 1.010, 0.580

fits = surv_calc.fit_km_by_group(data.times, data.events, data.groups)
svg  = surv_calc.render_km_svg(fits, show_ci=True, annotations=["Log-rank p = 0.0004"])
```

---

## 计算内容 / What is computed

| Quantity | Definition | Matches |
|---|---|---|
| `S(t)` | Product-limit estimator over event times | `survfit()` |
| `SE(S)` | Greenwood: `S² Σ d/(n(n−d))` | `survfit()` |
| 95% CI | `log(−log S)` scale, back-transformed | `conf.type="log-log"` |
| Median + CI | First `S(t) ≤ 0.5`; Brookmeyer-Crowley band | `summary(fit)$table` |
| Number at risk | `#{i : tᵢ ≥ t}` | `summary(fit, times=)` |
| Log-rank | Mantel-Haenszel, weight `1`, any *k* groups | `survdiff(rho=0)` |
| Gehan-Breslow | weight `n(t)` | `survdiff` risk sets |
| Tarone-Ware | weight `√n(t)` | `survdiff` risk sets |
| Peto-Peto | weight `S_KM(t−)` | `survdiff(rho=1)` |
| Cox PH | Breslow ties, Newton-Raphson partial likelihood | `coxph(ties="breslow")` |
| HR, CI, Wald `z`/`p` | `exp(β)`, `exp(β ± 1.96·SE)` | `summary(coxph)` |
| LRT | `2(ℓ_full − ℓ_null)`, `df = #covariates` | `summary(coxph)$logtest` |
| Harrell's C | Concordant pairs / comparable pairs | `concordance()` |
| RMST(τ) | `∫₀^τ S(u) du`, exact on the step function | `summary(fit, rmean=τ)` |
| SE(RMST) | Greenwood-type `Σ (∫_{tᵢ}^τ S)² · d/(n(n−d))` | `se(rmean)` |
| ΔRMST | Difference, `√(v₁+v₂)`, normal CI and p | — |

**A naming trap worth knowing.** R's `survdiff(rho = 1)` is documented as "the Peto-Peto test, also called the Gehan-Wilcoxon test", but its weight is the left-continuous pooled `S_KM(t−)`, not `n(t)`. The two are often conflated in the literature and give different chi-squares. This library exposes both under their correct names: `breslow` (weight `n(t)`) and `peto` (weight `S_KM(t−)`, exactly R's `rho = 1`).

---

## 与 R `survival` 的实跑对账 / Reconciliation against R

`examples/r_survival_cross_check.R` runs R's own `survfit`, `survdiff`, `coxph`, `concordance` and `summary(fit, rmean=)` on the same CSV and prints one `key = value` line per quantity at 15 significant digits. The test suite parses that output and asserts agreement. Measured on `data/demo_trial.csv` (n = 180, 118 events), R 4.6.1 / survival 3.8.6:

| Quantity | surv-calc | R survival 3.8.6 | abs. diff |
|---|---:|---:|---:|
| KM S(24) — Control | 0.3621525212 | 0.3621525212 | 1.7e-16 |
| KM SE(24) — Control | 0.0540620850 | 0.0540620850 | 3.5e-17 |
| KM 95% CI low(24) — Control | 0.2580066858 | 0.2580066858 | 3.9e-16 |
| KM 95% CI high(24) — Control | 0.4669762640 | 0.4669762640 | 2.2e-16 |
| KM S(24) — Treatment | 0.5637155092 | 0.5637155092 | 5.6e-16 |
| KM 95% CI low(24) — Treatment | 0.4508676175 | 0.4508676175 | 2.2e-16 |
| Median — Control | 19.0000000000 | 19.0000000000 | 0 |
| Median — Treatment | 30.0000000000 | 30.0000000000 | 0 |
| Log-Rank χ² | 12.4550867142 | 12.4550867142 | 2.0e-14 |
| Log-Rank p | 0.0004168550 | 0.0004168550 | 5.4e-18 |
| Peto-Peto χ² | 8.7456680824 | 8.7456680824 | 1.8e-14 |
| Gehan-Breslow χ² | 7.8392979333 | 7.8392979333 | 3.6e-15 |
| Tarone-Ware χ² | 10.1225773829 | 10.1225773829 | 7.3e-14 |
| Cox β age (multivariable) | 0.0298718771 | 0.0298718771 | 1.7e-12 |
| Cox β stage III (multivariable) | 0.3634583923 | 0.3634583928 | 4.7e-10 |
| Cox z stage III (multivariable) | 1.6052978399 | 1.6052978418 | 1.9e-09 |
| Harrell's C (age) | 0.5642243516 | 0.5642243516 | 3.3e-16 |
| Harrell's C (age + stage) | 0.5802494631 | 0.5802494631 | 4.4e-16 |
| LRT χ² (age + stage) | 10.6513879814 | 10.6513879814 | 5.0e-14 |
| RMST(24) — Control | 15.9623343252 | 15.9623343252 | 3.9e-14 |
| RMST(24) SE — Control | 0.8952104602 | 0.8952104602 | 1.1e-16 |
| RMST(36) — Treatment | 24.1620279499 | 24.1620279499 | 5.3e-14 |

**The largest discrepancy anywhere in the suite is 1.9e−09**, on one Cox
coefficient's `z`. That residue is convergence tolerance, not modelling: R stops
Newton-Raphson at its own `eps = 1e-9`, while `surv-calc` continues until the step
is below 1e-13 — the analytic gradient of the partial likelihood at the reported
solution is `< 5e-10`, i.e. the point reported here is the exact stationary point
and R's is within its stopping rule. On Kaplan-Meier quantities the two agree to
machine precision (1e-16).

Reproduce locally:

```bash
Rscript examples/r_survival_cross_check.R data/demo_trial.csv
python3 -m unittest tests.test_surv_calc.RCrossCheckTest -v
```

The RMST **variance** is additionally compared against a fixed-seed nonparametric
bootstrap of the difference (`RMST_DIFF_BOOT_SE`), which agrees with the analytic
standard error to a few percent.

---

## CLI 参考 / CLI reference

```
surv-calc km       <csv> [--landmarks 12,24,36] [--svg PATH] [--ci] [--markdown]
                         [--json PATH] [--conf-type log-log|log|plain]
surv-calc logrank  <csv>
surv-calc cox      <csv> --covariates age,stage
surv-calc rmst     <csv> --tau 24
```

Shared options: `--time-column`, `--event-column`, `--group-column`, `--json`,
`--quiet`. Exit code 2 signals a data problem with a readable message instead of
a traceback.

---

## 输入格式 / Input format

A plain CSV with a time column, an event indicator (1 = event, 0 = censored;
`TRUE`/`FALSE`/`yes`/`no` are also accepted) and a group column:

```csv
patient_id,time,event,group,age,stage,sex,synthetic_demo_only
SYN-001,3,1,Treatment,69,I,M,yes
```

Categorical covariates are dummy-coded automatically using the alphabetically
first level as reference, which is R's default treatment contrast, so
`--covariates age,stage` produces `age`, `stage_II`, `stage_III`.

Two example tables ship in `data/`, both regenerated deterministically by
`scripts/make_demo_data.py` with a fixed seed:

| File | Rows | Design |
|---|---|---|
| `data/demo_trial.csv` | 180 | two-arm oncology-style trial, months, age/stage/sex, 118 events |
| `data/demo_icu.csv` | 140 | ICU cohort, days, age/SOFA/vasopressor, 91 events |

Every row carries `synthetic_demo_only = yes`. **No real patient, record,
registry or trial contributes any value**; the numbers exist so the estimators
and the figure can be demonstrated and regression-tested.

---

## 内置 SVG / Built-in SVG output

`render_km_svg()` produces SVG 1.1 with no script, no external font, image or
CSS reference and no timestamp. The same inputs give the same bytes, which is why
`gallery/km_demo.svg` doubles as a regression fixture: `tests/test_surv_calc.py`
rebuilds the figure and compares it byte-for-byte.

Included: stepped curves per arm, censoring ticks, optional 95% confidence band
(`show_ci=True` / `--ci`), a legend with n and event counts, up to three
annotation lines, and a number-at-risk table aligned to the x-axis ticks. The
palette keeps the first two arms distinguishable in grey-scale print.

---

## 八语种检索导览 / Eight-language index

Every link below was matched byte-for-byte against `jikeyan.cn`'s generated
sitemap; the full verified list lives in [`docs/jikeyan-links.json`](docs/jikeyan-links.json)
and the test suite re-checks each URL against the sitemap on every run.

| Language | Landing page | Kaplan-Meier | Cox PH | Log-Rank | Median |
|---|---|---|---|---|---|
| **EN** | [survival analysis](https://jikeyan.cn/en/stats/kaplan-meier-logrank/) | [Kaplan-Meier](https://jikeyan.cn/en/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/en/glossary/cox-proportional-hazards/) | [log-rank](https://jikeyan.cn/en/glossary/log-rank-test/) | [median](https://jikeyan.cn/en/glossary/survival-median/) |
| **ZH-CN** | [生存分析](https://jikeyan.cn/stats/kaplan-meier-logrank/) | [Kaplan-Meier](https://jikeyan.cn/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/glossary/cox-proportional-hazards/) | [Log-Rank](https://jikeyan.cn/glossary/log-rank-test/) | [中位生存期](https://jikeyan.cn/glossary/survival-median/) |
| **JA** | [生存時間解析](https://jikeyan.cn/ja/calculators/survival-logrank/) | [Kaplan-Meier](https://jikeyan.cn/ja/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/ja/glossary/cox-proportional-hazards/) | [log-rank](https://jikeyan.cn/ja/glossary/log-rank-test/) | [中央値](https://jikeyan.cn/ja/glossary/survival-median/) |
| **ES** | [análisis de supervivencia](https://jikeyan.cn/es/calculators/survival-logrank/) | [Kaplan-Meier](https://jikeyan.cn/es/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/es/glossary/cox-proportional-hazards/) | [log-rank](https://jikeyan.cn/es/glossary/log-rank-test/) | [mediana](https://jikeyan.cn/es/glossary/survival-median/) |
| **DE** | [Überlebenszeitanalyse](https://jikeyan.cn/de/calculators/survival-logrank/) | [Kaplan-Meier](https://jikeyan.cn/de/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/de/glossary/cox-proportional-hazards/) | [Log-Rank](https://jikeyan.cn/de/glossary/log-rank-test/) | [Median](https://jikeyan.cn/de/glossary/survival-median/) |
| **KO** | [생존분석](https://jikeyan.cn/ko/calculators/survival-logrank/) | [Kaplan-Meier](https://jikeyan.cn/ko/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/ko/glossary/cox-proportional-hazards/) | [log-rank](https://jikeyan.cn/ko/glossary/log-rank-test/) | [중앙값](https://jikeyan.cn/ko/glossary/survival-median/) |
| **FR** | [analyse de survie](https://jikeyan.cn/fr/calculators/survival-logrank/) | [Kaplan-Meier](https://jikeyan.cn/fr/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/fr/glossary/cox-proportional-hazards/) | [log-rank](https://jikeyan.cn/fr/glossary/log-rank-test/) | [médiane](https://jikeyan.cn/fr/glossary/survival-median/) |
| **PT** | [análise de sobrevivência](https://jikeyan.cn/pt/calculators/survival-logrank/) | [Kaplan-Meier](https://jikeyan.cn/pt/glossary/kaplan-meier/) | [Cox](https://jikeyan.cn/pt/glossary/cox-proportional-hazards/) | [log-rank](https://jikeyan.cn/pt/glossary/log-rank-test/) | [mediana](https://jikeyan.cn/pt/glossary/survival-median/) |

### 深入阅读 / Further reading

- 方法页：[Kaplan-Meier 与 Log-Rank](https://jikeyan.cn/stats/kaplan-meier-logrank/)、[Cox 回归](https://jikeyan.cn/stats/cox-regression/)、[优效/非劣效样本量](https://jikeyan.cn/stats/sample-size-superiority-noninferiority/)
- 工具：[Kaplan-Meier 工具](https://jikeyan.cn/tools/kaplan-meier-estimator/)、[Log-Rank 计算器](https://jikeyan.cn/calculators/survival-logrank/)、[样本量工具](https://jikeyan.cn/tools/sample-size-estimator/)
- 概念：[风险比](https://jikeyan.cn/glossary/hazard-ratio/)、[C-index](https://jikeyan.cn/glossary/c-index/)、[Schoenfeld 残差](https://jikeyan.cn/glossary/schoenfeld-residuals/)、[Landmark 分析](https://jikeyan.cn/glossary/landmark-analysis/)、[竞争风险](https://jikeyan.cn/glossary/fine-gray-competing-risks/)、[Mantel-Haenszel](https://jikeyan.cn/glossary/mantel-haenszel/)、[人年](https://jikeyan.cn/glossary/person-years/)、[似然比检验](https://jikeyan.cn/glossary/likelihood-ratio/)、[样本量与失访](https://jikeyan.cn/glossary/sample-size-dropout/)、[把握度](https://jikeyan.cn/glossary/power-analysis/)、[时依 Cox](https://jikeyan.cn/glossary/time-dependent-cox/)、[限制性立方样条](https://jikeyan.cn/glossary/restricted-cubic-spline/)、[Breslow-Day](https://jikeyan.cn/glossary/breslow-day/)
- 术语与句式：[生存分析术语](https://jikeyan.cn/phrases/survival-kaplan-meier-cox/)、[样本量估计入门](https://jikeyan.cn/guides/sample-size-estimation-primer/)

---

## 生态 / Ecosystem

Companion repositories in the same family, all zero-dependency and
R-cross-checked:

- [diagnostic-test-accuracy-cli](https://github.com/871922384/diagnostic-test-accuracy-cli) — sensitivity/specificity, ROC-AUC, predictive values
- [meta-analysis-calculator-cli](https://github.com/871922384/meta-analysis-calculator-cli) — pooled effects, heterogeneity, forest data
- [pubmed-doi-open-access-cli](https://github.com/871922384/pubmed-doi-open-access-cli) — literature lookup and open-access resolution
- [clinical-biostatistics-and-reporting-checklists](https://github.com/871922384/clinical-biostatistics-and-reporting-checklists) — STROBE/CONSORT/PRISMA style reporting checklists
- [clinical-research-figure-templates](https://github.com/871922384/clinical-research-figure-templates) — publication figure templates

---

## 方法学边界 / Methodological scope

This is a **methods library**, deliberately narrow:

- **Right-censored, single-event data only.** Competing risks need Fine-Gray or
  cause-specific hazards; interval censoring, left truncation and multi-state
  models are out of scope.
- **Ties in Cox are Breslow.** Efron and exact partial likelihood are not
  implemented; with heavy ties Breslow is slightly conservative on the standard
  errors. R's default is Efron, so pass `ties="breslow"` when comparing.
- **Proportional hazards is assumed, not tested.** There is no Schoenfeld
  residual test or time-varying coefficient here; when hazards are not
  proportional, RMST is the more defensible summary and is provided for exactly
  that reason.
- **RMST requires a pre-specified τ** inside the follow-up of every arm. Asking
  for a τ beyond the largest observed time raises an error rather than silently
  extrapolating.
- **No weighting, stratification, clustering or competing-risk adjustment.** For
  propensity scores, survey weights or robust variance, use R or a full
  modelling package.
- **Harrell's C only**, with the `survival::concordance` tie conventions
  (tied times count only when exactly one member had an event; tied scores
  contribute one half). No Uno or Gönen-Klein alternative.

### 数据与用途声明 / Data and intended use

All bundled data are **100% synthetic teaching examples**, marked
`synthetic_demo_only = yes` on every row. They contain no real patient
information and no protected health information. This library is for research
methodology and statistical computing. **It is not a medical diagnosis, prognostic
assessment, or patient-data collection tool, and its output must not be used to
guide the care of any individual.** 全部示例数据均为合成数据，仅用于科研方法学与统计计算；不构成医疗诊断、预后评估或患者数据采集，输出结果不得用于任何个体的诊疗。

---

## 开发 / Development

```bash
python3 -m unittest discover -s tests -v      # full suite (R cross-check auto-skips without R)
python3 scripts/make_demo_data.py             # regenerate the synthetic CSVs
python3 scripts/make_gallery.py               # regenerate gallery/km_demo.svg
python3 -m build                              # wheel + sdist
```

The suite checks survival estimates against hand-computable rationals, the CI and
test statistics against embedded R goldens, the SVG for well-formedness and
byte-level determinism, all four CLI subcommands end to end, every referenced
`jikeyan.cn` URL against the sitemap, and a repository-wide scan for claims this
project must never make.

CI runs on Python 3.10 / 3.11 / 3.12: unit tests, an SVG determinism check, and a
wheel build that is installed into a clean virtual environment and exercised
through the `surv-calc` entry point.

---

## 引用 / Citation

See [`CITATION.cff`](CITATION.cff). If this library contributes to published
work, cite it together with the primary methodological references it implements:
Kaplan & Meier (1958); Mantel & Haenszel (1959); Gehan (1965); Breslow (1970);
Cox (1972); Peto & Peto (1972); Tarone & Ware (1977); Brookmeyer & Crowley (1982);
Harrell et al. (1982, 1996); Klein & Moeschberger (2003).

## 许可 / License

MIT — see [`LICENSE`](LICENSE).
