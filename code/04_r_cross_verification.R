#!/usr/bin/env Rscript
# Step 4 — Independent R 4.5 Cross-Verification of Holford-Carstensen APC & Wooldridge Poisson ETWFE
# Uses base splines + stats::glm + sandwich::vcovCL + lmtest::coeftest and logs r_session_info.txt.

suppressPackageStartupMessages({
  library(data.table)
  library(sandwich)
  library(lmtest)
  library(splines)
  library(jsonlite)
})

base_dir <- "."
res_dir  <- file.path(base_dir, "_WORK/03_results")
ver_dir  <- file.path(base_dir, "_WORK/06_verification")

# Log R session info
sink(file.path(ver_dir, "r_session_info.txt"))
cat("=== R Session Information for Article 09 (B08) ===\n")
print(sessionInfo())
sink()

# 1. Cross-verify Global Mortality Early (20-49) vs Late (50-79) Country-FE Quasi-Poisson Drifts
mort <- fread(file.path(res_dir, "who_mortality_panel_77countries.csv.gz"))
pol  <- fread(file.path(res_dir, "screening_policy_table_77countries.csv"))
c50  <- mort[site == "C50"]

age_bands <- c("20_24","25_29","30_34","35_39","40_44","45_49","50_54","55_59","60_64","65_69","70_74","75_79")
p_starts  <- seq(1975, 2020, by = 5)

# Build exact 5-yr Lexis table matching Python 02_apc_and_macro_mediation.py
lex_list <- list()
idx <- 1L
for (ps in p_starts) {
  sub <- c50[Year >= ps & Year <= ps + 4]
  cnt_yrs <- sub[, .(ny = .N), by = iso3][ny >= 3]$iso3
  sub <- sub[iso3 %in% cnt_yrs]
  if (nrow(sub) == 0) next
  for (ai in seq_along(age_bands)) {
    b <- age_bands[ai]
    agg <- sub[, .(y = sum(get(paste0("d_", b))), py = sum(get(paste0("p_", b)))), by = iso3]
    agg <- agg[py > 0]
    agg[, `:=`(age_band = b, ai = ai, period = ps + 2.5)]
    lex_list[[idx]] <- agg
    idx <- idx + 1L
  }
}
lex <- rbindlist(lex_list)

fit_r_stratum <- function(dt_sub) {
  dt_sub <- copy(dt_sub)
  dt_sub[, t_c := period - mean(period)]
  fit <- glm(y ~ factor(age_band) + t_c + factor(iso3), offset = log(py),
             family = quasipoisson(link = "log"), data = dt_sub)
  cf <- summary(fit)$coefficients["t_c", ]
  b <- unname(cf[1]); se <- unname(cf[2])
  list(drift_pct = 100 * (exp(b) - 1), ci_lo = 100 * (exp(b - 1.96 * se) - 1),
       ci_hi = 100 * (exp(b + 1.96 * se) - 1), p_value = unname(cf[4]))
}

r_early <- fit_r_stratum(lex[ai <= 6])
r_late  <- fit_r_stratum(lex[ai >= 7])
cat(sprintf("R Quasi-Poisson Global CFE Mortality Drift: Early(20-49) = %+.3f%% (%.3f, %.3f) | Late(50-79) = %+.3f%% (%.3f, %.3f)\n",
            r_early$drift_pct, r_early$ci_lo, r_early$ci_hi,
            r_late$drift_pct, r_late$ci_lo, r_late$ci_hi))

# 2. Cross-verify Wooldridge (2023) Poisson ETWFE in Tier 1 (N=71) and Tier 3b (N=21 Western/Pacific) with sandwich::vcovCL
c50m <- merge(c50, pol[, .(iso3, screening_regime, screening_start_year, region)], by = "iso3", all.x = TRUE)

fit_r_etwfe <- function(dt_in, allowed_bins = c("w5_9","w10_14","w15_20")) {
  d <- copy(dt_in)[pop_50_69 > 0]
  d[, g := ifelse(screening_regime == "organized_50_69", as.integer(screening_start_year), 0L)]
  d[, e := ifelse(g > 0, Year - g, -999L)]
  d[, ebin := fifelse(g == 0 | e < 0, "",
               fifelse(e <= 4, "w0_4",
               fifelse(e <= 9, "w5_9",
               fifelse(e <= 14, "w10_14",
               fifelse(e <= 20, "w15_20", "w21p")))))]
  d[, ge := ifelse(ebin != "", paste0("tau_", g, "_", ebin), "ref")]
  cells <- sort(setdiff(unique(d$ge), "ref"))
  for (cn in cells) d[, (cn) := as.numeric(ge == cn)]

  fml <- as.formula(paste("deaths_50_69 ~ factor(iso3) + factor(Year) +", paste(cells, collapse = " + ")))
  fit <- glm(fml, offset = log(pop_50_69), family = poisson(link = "log"), data = d)
  vc  <- sandwich::vcovCL(fit, cluster = ~ iso3, type = "HC1")
  # Sample-share weights over allowed_bins
  sub_tab <- table(d[ebin %in% allowed_bins]$ge)
  wts <- sapply(cells, function(cn) ifelse(cn %in% names(sub_tab), as.numeric(sub_tab[[cn]]), 0))
  wts <- wts / sum(wts)
  b_vec <- coef(fit)[cells]
  V_sub <- vc[cells, cells, drop = FALSE]
  est <- sum(wts * b_vec)
  se  <- sqrt(as.numeric(t(wts) %*% V_sub %*% wts))
  list(att_log = est, se = se, irr = exp(est),
       pct_change = 100 * (exp(est) - 1),
       ci_lo = 100 * (exp(est - 1.96 * se) - 1),
       ci_hi = 100 * (exp(est + 1.96 * se) - 1),
       p_value = 2 * (1 - pnorm(abs(est / se))))
}

t1_r <- fit_r_etwfe(c50m[screening_regime %in% c("organized_50_69", "no_organized_program")],
                    allowed_bins = c("w5_9","w10_14","w15_20"))
t3b_isos <- pol[screening_regime == "organized_50_69" &
                (region %in% c("Western & Northern Europe", "North America & Oceania") | iso3 %in% c("ISR", "SGP"))]$iso3
t3b_r <- fit_r_etwfe(c50m[iso3 %in% t3b_isos], allowed_bins = c("w5_9","w10_14"))

cat(sprintf("R Poisson ETWFE Tier 1 (N=71, 5-20y): %+.2f%% (%.2f, %.2f), IRR=%.4f, P=%.4g\n",
            t1_r$pct_change, t1_r$ci_lo, t1_r$ci_hi, t1_r$irr, t1_r$p_value))
cat(sprintf("R Poisson ETWFE Tier 3b (N=21, 5-14y): %+.2f%% (%.2f, %.2f), IRR=%.4f, P=%.4g\n",
            t3b_r$pct_change, t3b_r$ci_lo, t3b_r$ci_hi, t3b_r$irr, t3b_r$p_value))

out <- list(
  r_version = R.version.string,
  global_cfe_mort_early_20_49 = r_early,
  global_cfe_mort_late_50_79 = r_late,
  etwfe_tier1_5_20y = t1_r,
  etwfe_tier3b_western_5_14y = t3b_r
)
write_json(out, file.path(res_dir, "step4_r_cross_verification.json"), auto_unbox = TRUE, pretty = TRUE)
cat("DONE -> step4_r_cross_verification.json & r_session_info.txt saved.\n")
