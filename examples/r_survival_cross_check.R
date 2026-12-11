#!/usr/bin/env Rscript
# --------------------------------------------------------------------------
# Cross-check surv-calc against R's survival package.
#
#   Rscript examples/r_survival_cross_check.R [data/demo_trial.csv]
#
# Prints one "key = value" line per quantity, with 15 significant digits, so
# the Python test suite can parse the file and assert agreement. Reference
# calls used:
#
#   survfit(..., conf.type = "log-log")   Kaplan-Meier + log-log band
#   survdiff(..., rho = 0)                Mantel-Haenszel log-rank
#   survdiff(..., rho = 1)                Gehan-Breslow-Wilcoxon
#   coxph(..., ties = "breslow")          Cox partial likelihood
#   concordance()                         Harrell's C
#
# RMST has no base-R implementation; this script integrates the KM step
# function reported by survfit (an independent code path from the library's)
# and also prints a fixed-seed bootstrap standard error for comparison with
# the analytic Greenwood-type variance.
# --------------------------------------------------------------------------

suppressPackageStartupMessages(library(survival))

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "data/demo_trial.csv"
data <- read.csv(path, stringsAsFactors = FALSE)

data$group <- factor(data$group)
data$stage <- factor(data$stage)
if ("vasopressor" %in% names(data)) data$vasopressor <- factor(data$vasopressor)

emit <- function(key, value) {
  if (is.numeric(value)) {
    cat(sprintf("%s = %.15g\n", key, value))
  } else {
    cat(sprintf("%s = %s\n", key, value))
  }
}

surv_obj <- Surv(data$time, data$event)

# -- Kaplan-Meier ----------------------------------------------------------
fit <- survfit(surv_obj ~ group, data = data, conf.type = "log-log")
tab <- summary(fit)$table
labels <- levels(data$group)

for (i in seq_along(labels)) {
  tag <- labels[i]
  emit(paste0("KM_", tag, "_N"), tab[i, "records"])
  emit(paste0("KM_", tag, "_EVENTS"), tab[i, "events"])
  emit(paste0("KM_", tag, "_MEDIAN"), unname(tab[i, "median"]))
  emit(paste0("KM_", tag, "_MEDIAN_LCL"), unname(tab[i, "0.95LCL"]))
  emit(paste0("KM_", tag, "_MEDIAN_UCL"), unname(tab[i, "0.95UCL"]))
}

landmarks <- c(12, 24, 36)
sm <- summary(fit, times = landmarks, extend = TRUE)
for (i in seq_along(labels)) {
  tag <- labels[i]
  keep <- sm$strata == paste0("group=", tag)
  for (j in seq_along(landmarks)) {
    k <- paste0("KM_", tag, "_T", landmarks[j])
    emit(paste0(k, "_S"), sm$surv[keep][j])
    emit(paste0(k, "_SE"), sm$std.err[keep][j])
    emit(paste0(k, "_LCL"), sm$lower[keep][j])
    emit(paste0(k, "_UCL"), sm$upper[keep][j])
    emit(paste0(k, "_NRISK"), sm$n.risk[keep][j])
  }
}

# -- Log-rank family -------------------------------------------------------
# survdiff(rho = 0) is the Mantel-Haenszel log-rank test. survdiff(rho = 1) is
# documented as "Peto-Peto, also called Gehan-Wilcoxon"; its weight is the
# left-continuous pooled KM estimate S(t-), so we label it PETO here. The
# literal Gehan-Breslow weight n(t) and the Tarone-Ware weight sqrt(n(t)) are
# not offered by survdiff, so they are computed below from survdiff's own risk
# sets with the standard weighted Mantel-Haenszel formulas.

weighted_manual <- function(group_vec, w_fun) {
  group_vec <- factor(group_vec)
  labels <- levels(group_vec)
  k <- length(labels)
  times <- sort(unique(data$time[data$event == 1]))
  oe <- numeric(k)
  vv <- matrix(0, k, k)
  pooled <- survfit(Surv(data$time, data$event) ~ 1)
  surv_left <- function(t) {
    i <- which(pooled$time < t)
    if (length(i)) pooled$surv[max(i)] else 1
  }
  for (t in times) {
    risk <- data$time >= t
    n <- sum(risk)
    dd <- sum(data$time == t & data$event == 1)
    frac <- sapply(labels, function(g) sum(risk & group_vec == g) / n)
    d1 <- sapply(labels, function(g) sum(data$time == t & data$event == 1 & group_vec == g))
    w <- w_fun(n, surv_left(t))
    oe <- oe + w * (d1 - dd * frac)
    if (n > 1) {
      scale <- w^2 * dd * (n - dd) / (n - 1)
      vv <- vv + scale * (diag(frac) - outer(frac, frac))
    }
  }
  list(oe = oe, vv = vv, labels = labels)
}

report_manual <- function(tag, group_vec, w_fun) {
  m <- weighted_manual(group_vec, w_fun)
  k <- length(m$labels)
  dd <- m$oe[-k]
  chi <- sum(solve(m$vv[-k, -k], dd) * dd)
  emit(paste0(tag, "_CHISQ"), chi)
  emit(paste0(tag, "_DF"), k - 1)
  emit(paste0(tag, "_P"), pchisq(chi, df = k - 1, lower.tail = FALSE))
  emit(paste0(tag, "_OBS"), paste(sprintf("%.15g", m$oe + 0), collapse = ","))
}

for (rho in c(0, 1)) {
  sd <- survdiff(surv_obj ~ group, data = data, rho = rho)
  tag <- if (rho == 0) "LOGRANK" else "PETO"
  emit(paste0(tag, "_CHISQ"), unname(sd$chisq))
  emit(paste0(tag, "_DF"), length(sd$n) - 1)
  emit(paste0(tag, "_P"), pchisq(sd$chisq, df = length(sd$n) - 1, lower.tail = FALSE))
  emit(paste0(tag, "_OBS"), paste(sprintf("%.15g", sd$obs), collapse = ","))
  emit(paste0(tag, "_EXP"), paste(sprintf("%.15g", sd$exp), collapse = ","))
}

report_manual("GEHAN", data$group, function(n, s) n)
report_manual("TARONE", data$group, function(n, s) sqrt(n))

# Three-group log-rank on stage, to exercise the k > 2 quadratic form.
sd3 <- survdiff(surv_obj ~ stage, data = data, rho = 0)
emit("LOGRANK3_CHISQ", unname(sd3$chisq))
emit("LOGRANK3_DF", length(sd3$n) - 1)
emit("LOGRANK3_P", pchisq(sd3$chisq, df = length(sd3$n) - 1, lower.tail = FALSE))
report_manual("GEHAN3", data$stage, function(n, s) n)
report_manual("TARONE3", data$stage, function(n, s) sqrt(n))
sd3p <- survdiff(surv_obj ~ stage, data = data, rho = 1)
emit("PETO3_CHISQ", unname(sd3p$chisq))
emit("PETO3_DF", length(sd3p$n) - 1)

# -- Cox proportional hazards ---------------------------------------------
cox_report <- function(formula, tag) {
  fitc <- coxph(formula, data = data, ties = "breslow")
  s <- summary(fitc)
  co <- s$coefficients
  emit(paste0("COX_", tag, "_LOGLIK"), fitc$loglik[2])
  emit(paste0("COX_", tag, "_LOGLIK_NULL"), fitc$loglik[1])
  emit(paste0("COX_", tag, "_LRT"), unname(s$logtest["test"]))
  emit(paste0("COX_", tag, "_LRT_DF"), unname(s$logtest["df"]))
  emit(paste0("COX_", tag, "_LRT_P"), unname(s$logtest["pvalue"]))
  emit(paste0("COX_", tag, "_CONCORDANCE"), unname(s$concordance["C"]))
  for (r in rownames(co)) {
    key <- paste0("COX_", tag, "_", gsub("[^A-Za-z0-9]", "_", r))
    emit(paste0(key, "_BETA"), co[r, "coef"])
    emit(paste0(key, "_SE"), co[r, "se(coef)"])
    emit(paste0(key, "_Z"), co[r, "z"])
    emit(paste0(key, "_P"), co[r, "Pr(>|z|)"])
    emit(paste0(key, "_HR"), co[r, "exp(coef)"])
  }
}

cox_report(surv_obj ~ age, "AGE")
cox_report(surv_obj ~ stage, "STAGE")
cox_report(surv_obj ~ age + stage, "MULTI")

# -- RMST ------------------------------------------------------------------
# Integrate the KM step function reported by survfit; S is right-continuous.
rmst_one <- function(times, surv, tau) {
  step_t <- c(0, times)
  step_s <- c(1, surv)
  grid <- sort(unique(c(0, times[times < tau], tau)))
  total <- 0
  for (i in seq_along(grid)[-length(grid)]) {
    left <- grid[i]
    right <- grid[i + 1]
    value <- step_s[max(which(step_t <= left))]
    total <- total + value * (right - left)
  }
  total
}

# Analytic Greenwood-type variance of RMST, the same quantity the Python
# implementation reports; included so the two can be compared field by field.
rmst_variance <- function(times, surv, n.risk, n.event, tau) {
  step_t <- c(0, times)
  step_s <- c(1, surv)
  variance <- 0
  for (i in seq_along(times)) {
    if (times[i] > tau) break
    if (n.risk[i] - n.event[i] <= 0) next
    # Area still ahead of this event time.
    grid <- sort(unique(c(times[i], times[times > times[i] & times < tau], tau)))
    remaining <- 0
    for (j in seq_along(grid)[-length(grid)]) {
      left <- grid[j]
      right <- grid[j + 1]
      remaining <- remaining + step_s[max(which(step_t <= left))] * (right - left)
    }
    variance <- variance + remaining^2 * n.event[i] / (n.risk[i] * (n.risk[i] - n.event[i]))
  }
  variance
}

tau <- 24
fits <- list()
for (tag in labels) {
  fits[[tag]] <- survfit(Surv(data$time[data$group == tag], data$event[data$group == tag]) ~ 1,
                         conf.type = "log-log")
  emit(paste0("RMST_", tag, "_TAU", tau),
       rmst_one(fits[[tag]]$time, fits[[tag]]$surv, tau))
  emit(paste0("RMST_", tag, "_SE_ANALYTIC"), sqrt(rmst_variance(fits[[tag]]$time,
                                                               fits[[tag]]$surv,
                                                               fits[[tag]]$n.risk,
                                                               fits[[tag]]$n.event,
                                                               tau)))
}
ra <- rmst_one(fits[[labels[1]]]$time, fits[[labels[1]]]$surv, tau)
rb <- rmst_one(fits[[labels[2]]]$time, fits[[labels[2]]]$surv, tau)
emit("RMST_DIFF", ra - rb)

# Fixed-seed bootstrap SE for the difference, as an independent scale check.
set.seed(20260401)
boot <- replicate(400, {
  pick <- sample(nrow(data), replace = TRUE)
  boot_data <- data[pick, ]
  value <- 0
  for (j in seq_along(labels)) {
    sel <- boot_data$group == labels[j]
    bf <- survfit(Surv(boot_data$time[sel], boot_data$event[sel]) ~ 1)
    area <- rmst_one(bf$time, bf$surv, tau)
    value <- value + if (j == 1) area else -area
  }
  value
})
emit("RMST_DIFF_BOOT_SE", sd(boot))

# survfit's own restricted mean (rmean) at an explicit horizon uses the same
# Greenwood-type variance as the library, so it is the strongest available
# check on the RMST implementation: a pre-specified tau keeps the comparison
# inside the follow-up of every arm.
for (tau_check in c(24, 36)) {
  rt <- summary(fit, rmean = tau_check)$table
  for (i in seq_along(labels)) {
    tag <- labels[i]
    emit(paste0("RMST_", tag, "_T", tau_check, "_RMEAN"), unname(rt[i, "rmean"]))
    emit(paste0("RMST_", tag, "_T", tau_check, "_RMEAN_SE"), unname(rt[i, "se(rmean)"]))
  }
}

emit("R_VERSION", paste(R.version$major, R.version$minor, sep = "."))
emit("SURVIVAL_VERSION", as.character(packageVersion("survival")))
cat("DONE\n")
