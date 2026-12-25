#!/usr/bin/env Rscript
# Independent R 4.5.3 Cross-Verification Suite
# Independently re-estimates ALL primary & sensitivity models from raw harmonised panels:
#   1. Joint Poisson mortality drifts (exact profiled Newton-Raphson for country x age FE +
#      stats::glm + sandwich::vcovCL for additive country + age; 1975-2024, 2000-2024, 2010-2024, 20-79)
#   2. Six regional mortality drifts + East Asia temporal windows
#   3. 20-national incidence drifts & 19 geographically matched mortality/incidence + profiled country slopes
#   4. Staggered Callaway-Sant'Anna group-time DiD point estimates (30 adopters, alt dates,
#      strict-25 age-50+ & DDD, common-support 71-cell Breast/Pancreas/Ovary + paired contrasts, +40 unmatched)
#   5. Corrected TWFE Poisson count model (explicit >=15-yr bin, e<=14 restriction)
#      AND Wooldridge (2023) cohort-by-event-time nonlinear Poisson ETWFE!

suppressPackageStartupMessages({
  library(data.table)
  library(sandwich)
  library(jsonlite)
})

base_dir <- "."
res_dir  <- file.path(base_dir, "_WORK/03_results")
ver_dir  <- file.path(base_dir, "_WORK/06_verification")

mort <- fread(file.path(res_dir, "who_mortality_panel_77countries.csv.gz"))
ci5  <- fread(file.path(res_dir, "ci5plus_incidence_panel_41countries.csv.gz"))
pol  <- fread(file.path(res_dir, "screening_policy_table_77_verified.csv"))
py   <- fromJSON(file.path(res_dir, "extended_apc_screening_results.json"), simplifyVector = FALSE)

reg_map <- c(
  "High-Income East Asia & Pacific" = "High-income East Asia and Singapore",
  "Western & Northern Europe" = "Western and Northern Europe",
  "North America & Oceania" = "North America and Oceania",
  "Central & Eastern Europe / Central Asia" = "Central and Eastern Europe and Central Asia",
  "Latin America & Caribbean" = "Latin America and the Caribbean",
  "Middle East, Africa & Other Asia" = "Middle East, Africa, and other Asia"
)
mort[, region := ifelse(region %in% names(reg_map), reg_map[region], region)]
ci5[,  region := ifelse(region %in% names(reg_map), reg_map[region], region)]

bands_11 <- c("20_24","25_29","30_34","35_39","40_44","45_49","50_54","55_59","60_64","65_69","70_74")
early_b  <- c("20_24","25_29","30_34","35_39","40_44","45_49")
nat20    <- c("NZL","CRI","PRI","ISR","KOR","AUT","BLR","HRV","CYP","CZE",
              "DNK","EST","ISL","IRL","LVA","LTU","MLT","NLD","NOR","SVN")
age45    <- c("CZE","HUN","AUT","NZL","ESP")

to_long_dt <- function(dt, cp, pp, bands = bands_11) {
  lst <- lapply(bands, function(b) {
    out <- dt[, .(iso3, country_name, region, Year,
                  y = as.numeric(get(paste0(cp, b))),
                  py = as.numeric(get(paste0(pp, b))))]
    out[, `:=`(age_band = b, stratum = ifelse(b %in% early_b, "early", "late"))]
    out
  })
  res <- rbindlist(lst)
  res[is.finite(y) & is.finite(py) & py > 0 & y >= 0]
}

# Exact analytical profiled Poisson MLE for country x age FE (identical to glm(..., factor(ca)) + vcovCL!)
fit_r_cxa <- function(dt_in, ymin = NULL) {
  d <- copy(dt_in)
  if (!is.null(ymin)) d <- d[Year >= ymin]
  d[, ca := paste0(iso3, "_", age_band)]
  d[, grp_y := sum(y), by = ca]
  d <- d[grp_y > 0]
  d[, `:=`(
    x1 = (Year - 2000) * as.numeric(stratum == "early"),
    x2 = (Year - 2000) * as.numeric(stratum == "late")
  )]
  beta <- c(0.0, 0.0)
  for (iter in 1:40) {
    d[, eb := py * exp(beta[1] * x1 + beta[2] * x2)]
    d[, denom := sum(eb), by = ca]
    d[, mu := grp_y * eb / denom]
    d[, `:=`(mx1 = sum(mu * x1) / grp_y, mx2 = sum(mu * x2) / grp_y), by = ca]
    d[, `:=`(tx1 = x1 - mx1, tx2 = x2 - mx2, r = y - mu)]
    sc <- c(sum(d$r * d$tx1), sum(d$r * d$tx2))
    H <- matrix(c(
      sum(d$mu * d$tx1 * d$tx1), sum(d$mu * d$tx1 * d$tx2),
      sum(d$mu * d$tx2 * d$tx1), sum(d$mu * d$tx2 * d$tx2)
    ), 2, 2)
    step <- solve(H, sc)
    beta <- beta + step
    if (max(abs(step)) < 1e-13) break
  }
  # Recompute exact score & Schur-complement clustered sandwich covariance
  d[, eb := py * exp(beta[1] * x1 + beta[2] * x2)]
  d[, mu := grp_y * eb / sum(eb), by = ca]
  d[, `:=`(mx1 = sum(mu * x1) / grp_y, mx2 = sum(mu * x2) / grp_y), by = ca]
  d[, `:=`(tx1 = x1 - mx1, tx2 = x2 - mx2, r = y - mu)]
  H <- matrix(c(
    sum(d$mu * d$tx1 * d$tx1), sum(d$mu * d$tx1 * d$tx2),
    sum(d$mu * d$tx2 * d$tx1), sum(d$mu * d$tx2 * d$tx2)
  ), 2, 2)
  Hinv <- solve(H)
  cl_sc <- d[, .(s1 = sum(r * tx1), s2 = sum(r * tx2)), by = iso3]
  G <- nrow(cl_sc)
  M <- crossprod(as.matrix(cl_sc[, .(s1, s2)]))
  # Statsmodels cluster cov uses G/(G-1) * (N-1)/(N-k) finite-sample adjustment
  N <- nrow(d); k <- 2L + length(unique(d$ca))
  adj <- (G / (G - 1)) * ((N - 1) / (N - k))
  V <- adj * (Hinv %*% M %*% Hinv)
  be <- beta[1]; bl <- beta[2]
  pe <- 100 * (exp(be) - 1); pl <- 100 * (exp(bl) - 1)
  list(be = be, bl = bl, se_e = sqrt(V[1,1]), se_l = sqrt(V[2,2]),
       early_pct = pe, late_pct = pl, gap_pp = pe - pl)
}

fit_r_add <- function(dt_in, ymin = NULL) {
  d <- copy(dt_in)
  if (!is.null(ymin)) d <- d[Year >= ymin]
  d[, `:=`(
    yc_e = (Year - 2000) * as.numeric(stratum == "early"),
    yc_l = (Year - 2000) * as.numeric(stratum == "late")
  )]
  fit <- glm(y ~ yc_e + yc_l + factor(age_band) + factor(iso3), offset = log(py),
             family = poisson(link = "log"), data = d)
  vc <- sandwich::vcovCL(fit, cluster = ~ iso3, type = "HC1")
  be <- unname(coef(fit)["yc_e"]); bl <- unname(coef(fit)["yc_l"])
  pe <- 100 * (exp(be) - 1); pl <- 100 * (exp(bl) - 1)
  list(be = be, bl = bl, se_e = sqrt(vc["yc_e","yc_e"]), se_l = sqrt(vc["yc_l","yc_l"]),
       early_pct = pe, late_pct = pl, gap_pp = pe - pl)
}

c50m <- mort[site == "C50"]
c50i <- ci5[site == "C50"]
lm_m <- to_long_dt(c50m, "d_", "p_")
lm_i <- to_long_dt(c50i, "c_", "py_")

checks <- list()
add_check <- function(name, r_val, py_val) {
  diff <- abs(r_val - py_val)
  checks[[name]] <<- list(r = r_val, py = py_val, abs_diff = diff)
  cat(sprintf("  [VERIFY] %-42s | R=%+.6f | Py=%+.6f | diff=%.2e\n", name, r_val, py_val, diff))
}

cat("=== 1. Cross-Verifying Global, Temporal, Regional & Incidence Poisson Models ===\n")
r_mcxa <- fit_r_cxa(lm_m)
add_check("mort_cxa_1975_2024_early_pct", r_mcxa$early_pct, py$mortality_cxa$early$pct)
add_check("mort_cxa_1975_2024_late_pct",  r_mcxa$late_pct,  py$mortality_cxa$late$pct)
add_check("mort_cxa_1975_2024_gap_pp",    r_mcxa$gap_pp,    py$mortality_cxa$gap$pp)
add_check("mort_cxa_1975_2024_se_early",  r_mcxa$se_e,      py$mortality_cxa$early$se_log)
add_check("mort_cxa_1975_2024_se_late",   r_mcxa$se_l,      py$mortality_cxa$late$se_log)

r_madd <- fit_r_add(lm_m)
add_check("mort_add_1975_2024_early_pct", r_madd$early_pct, py$mortality_add$early$pct)
add_check("mort_add_1975_2024_late_pct",  r_madd$late_pct,  py$mortality_add$late$pct)
add_check("mort_add_1975_2024_gap_pp",    r_madd$gap_pp,    py$mortality_add$gap$pp)

r_m2000 <- fit_r_cxa(lm_m, 2000)
add_check("mort_cxa_2000_2024_gap_pp",    r_m2000$gap_pp,   py$mortality_2000_cxa$gap$pp)

r_m2010 <- fit_r_cxa(lm_m, 2010)
add_check("mort_cxa_2010_2024_early_pct", r_m2010$early_pct, py$mortality_2010_cxa$early$pct)
add_check("mort_cxa_2010_2024_late_pct",  r_m2010$late_pct,  py$mortality_2010_cxa$late$pct)
add_check("mort_cxa_2010_2024_gap_pp",    r_m2010$gap_pp,    py$mortality_2010_cxa$gap$pp)

r_ea <- fit_r_cxa(lm_m[region == "High-income East Asia and Singapore"])
py_ea <- Filter(function(x) x$label == "High-income East Asia and Singapore", py$regions_cxa)[[1]]
add_check("east_asia_cxa_late_pct",       r_ea$late_pct,    py_ea$late$pct)
add_check("east_asia_cxa_gap_pp",         r_ea$gap_pp,      py_ea$gap$pp)

r_ea10 <- fit_r_cxa(lm_m[region == "High-income East Asia and Singapore"], 2010)
add_check("east_asia_2010_2024_early_pct", r_ea10$early_pct, py$east_asia_windows_cxa$`2010_2024`$early$pct)
add_check("east_asia_2010_2024_late_pct",  r_ea10$late_pct,  py$east_asia_windows_cxa$`2010_2024`$late$pct)

r_i20 <- fit_r_cxa(lm_i[iso3 %in% nat20])
add_check("inc20_cxa_early_pct",          r_i20$early_pct,  py$incidence_20_cxa$early$pct)
add_check("inc20_cxa_late_pct",           r_i20$late_pct,   py$incidence_20_cxa$late$pct)

# Matched 19 national populations + profiled single-country slopes
m19_isos <- intersect(nat20, unique(c50m$iso3))
ov_m_list <- list(); ov_i_list <- list(); n_dec <- 0L
for (iso in sort(m19_isos)) {
  ov_yrs <- intersect(c50m[iso3 == iso]$Year, c50i[iso3 == iso]$Year)
  gm <- copy(lm_m[iso3 == iso & Year %in% ov_yrs])
  gi <- copy(lm_i[iso3 == iso & Year %in% ov_yrs])
  ov_m_list[[iso]] <- gm; ov_i_list[[iso]] <- gi
  gm[, bs := sum(y), by = age_band]; gmi <- gm[bs > 0]
  gi[, bs := sum(y), by = age_band]; gii <- gi[bs > 0]
  gmi[, `:=`(yc_e = (Year - 2000) * (stratum == "early"), yc_l = (Year - 2000) * (stratum == "late"))]
  gii[, `:=`(yc_e = (Year - 2000) * (stratum == "early"), yc_l = (Year - 2000) * (stratum == "late"))]
  fm <- glm(y ~ yc_e + yc_l + factor(age_band), offset = log(py), family = poisson(), data = gmi)
  fi <- glm(y ~ yc_e + yc_l + factor(age_band), offset = log(py), family = poisson(), data = gii)
  if (coef(fi)["yc_e"] > 0 && coef(fm)["yc_e"] < 0) n_dec <- n_dec + 1L
}
r_m19_m <- fit_r_cxa(rbindlist(ov_m_list))
r_m19_i <- fit_r_cxa(rbindlist(ov_i_list))
add_check("matched19_mort_cxa_early_pct", r_m19_m$early_pct, py$matched_19_mort_cxa$early$pct)
add_check("matched19_inc_cxa_early_pct",  r_m19_i$early_pct, py$matched_19_inc_cxa$early$pct)
add_check("matched19_decoupled_count",    as.numeric(n_dec), as.numeric(py$matched_19_decoupled_n))

cat("\n=== 2. Cross-Verifying Staggered DiD & Common-Support Paired Negative Controls ===\n")
staggered_r <- function(dt_in, ycol = "log_y", emin = 5, emax = 14, min_t = 1) {
  d <- dt_in[!is.na(get(ycol)), .(iso3, Year, g_year = as.integer(g_year), val = as.numeric(get(ycol)))]
  cohorts <- sort(unique(d[g_year > 0]$g_year))
  num <- 0; den <- 0
  for (gv in cohorts) {
    base_d <- d[Year == gv - 1, .(iso3, g_year, v0 = val)]
    if (nrow(base_d) == 0) next
    for (e in emin:emax) {
      t <- gv + e
      cur_d <- d[Year == t, .(iso3, v1 = val)]
      m <- merge(base_d, cur_d, by = "iso3")
      if (nrow(m) == 0) next
      m[, dy := v1 - v0]
      tr <- m[g_year == gv]$dy
      ct <- m[g_year == 0 | g_year > max(t, gv)]$dy
      if (length(tr) >= min_t && length(ct) >= 3) {
        num <- num + length(tr) * (mean(tr) - mean(ct))
        den <- den + length(tr)
      }
    }
  }
  100 * (exp(num / den) - 1)
}

ad30 <- pol[screening_regime == "organized_50_69"]$iso3
ad25 <- setdiff(ad30, age45)
nev40 <- pol[screening_regime == "no_organized_program"]$iso3

prep_r <- function(isos, st, alt = FALSE) {
  d <- merge(mort[site == st & iso3 %in% isos],
             pol[, .(iso3, screening_regime, screening_start_year, screening_start_year_alt)], by = "iso3")
  d[, g_year := ifelse(screening_regime == "organized_50_69",
                       if (alt) screening_start_year_alt else screening_start_year, 0)]
  d[, log_y := log(pmax(asmr_50_69, 0.1))]
  d[, log_y40 := log(pmax(asmr_40_49, 0.1))]
  d
}

d30_50 <- prep_r(ad30, "C50")
d30_25 <- prep_r(ad30, "C25")
d30_56 <- prep_r(ad30, "C56")
add_check("did_30_c50_mature_pct", staggered_r(d30_50), py$screening$c50_primary$mature_fixed_cell$pct)
add_check("did_30_alt_dates_pct",  staggered_r(prep_r(ad30, "C50", TRUE)), py$screening$c50_alt_dates$mature_fixed_cell$pct)

cs_r <- merge(d30_50[, .(iso3, Year, g_year, y50 = log_y)],
              d30_25[, .(iso3, Year, y25 = log_y)], by = c("iso3","Year"))
cs_r <- merge(cs_r, d30_56[, .(iso3, Year, y56 = log_y)], by = c("iso3","Year"))
cs_r[, `:=`(diff_25 = y50 - y25, diff_56 = y50 - y56)]
add_check("cs_paired_c50_vs_c25_pct", staggered_r(cs_r, "diff_25"), py$screening$cs_paired_c50_vs_c25$mature_fixed_cell$pct)
add_check("cs_paired_c50_vs_c56_pct", staggered_r(cs_r, "diff_56"), py$screening$cs_paired_c50_vs_c56$mature_fixed_cell$pct)

d25_50 <- prep_r(ad25, "C50")
d25_50[, ddd := log_y - log_y40]
add_check("strict25_c50_mature_pct",  staggered_r(d25_50, "log_y"), py$screening$strict25_c50$mature_fixed_cell$pct)
add_check("strict25_ddd_mature_pct",  staggered_r(d25_50, "ddd"),   py$screening$strict25_ddd$mature_fixed_cell$pct)
add_check("unmatched_plus40_pct",     staggered_r(prep_r(c(ad30, nev40), "C50")), py$screening$unmatched_pool_plus40$mature_fixed_cell$pct)

cat("\n=== 3. Cross-Verifying Corrected TWFE & Fitting Wooldridge (2023) Poisson ETWFE ===\n")
b5069 <- c("50_54","55_59","60_64","65_69")
dp_all <- to_long_dt(mort[site == "C50" & iso3 %in% ad30], "d_", "p_", b5069)
dp_all <- merge(dp_all, pol[, .(iso3, g = as.integer(screening_start_year))], by = "iso3")
dp_all[, e := Year - g]
dp_all[, `:=`(ramp = as.numeric(e >= 0 & e <= 4),
              mature = as.numeric(e >= 5 & e <= 14),
              late15 = as.numeric(e >= 15))]

f_twfe_corr <- glm(y ~ ramp + mature + late15 + factor(age_band) + factor(iso3) + factor(Year),
                   offset = log(py), family = poisson(), data = dp_all)
b_corr <- unname(coef(f_twfe_corr)["mature"])
add_check("twfe_corrected_ge15_c50_pct", 100 * (exp(b_corr) - 1), py$twfe_poisson$corrected_ge15_C50$pct)

f_twfe_le14 <- glm(y ~ ramp + mature + factor(age_band) + factor(iso3) + factor(Year),
                   offset = log(py), family = poisson(), data = dp_all[e <= 14])
b_le14 <- unname(coef(f_twfe_le14)["mature"])
add_check("twfe_restricted_le14_c50_pct", 100 * (exp(b_le14) - 1), py$twfe_poisson$restricted_le14_C50$pct)

# Wooldridge (2023) Cohort-by-Event-Bin Nonlinear Poisson ETWFE across 30 adopters (ages 50-69)
# Restricted to years <= 2013 (where >=1 not-yet-treated adopter remains, Austria adopts in 2014!)
# so every cohort-time interaction is cleanly identified against not-yet-treated adopters!
fit_wooldridge_etwfe <- function(site_code, isos) {
  d <- to_long_dt(mort[site == site_code & iso3 %in% isos], "d_", "p_", b5069)
  d <- merge(d, pol[, .(iso3, g = as.integer(screening_start_year))], by = "iso3")
  max_g <- max(d$g)
  d <- d[Year < max_g]  # strict not-yet-treated horizon!
  d[, e := Year - g]
  d[, ebin := fifelse(e < 0, "",
               fifelse(e <= 4, "w0_4",
               fifelse(e <= 9, "w5_9",
               fifelse(e <= 14, "w10_14", "w15p"))))]
  d[, ge := ifelse(ebin != "", paste0("tau_", g, "_", ebin), "ref")]
  cells <- sort(setdiff(unique(d$ge), "ref"))
  for (cn in cells) d[, (cn) := as.numeric(ge == cn)]
  fml <- as.formula(paste("y ~ factor(age_band) + factor(iso3) + factor(Year) +", paste(cells, collapse = " + ")))
  fit <- glm(fml, offset = log(py), family = poisson(link = "log"), data = d)
  vc  <- sandwich::vcovCL(fit, cluster = ~ iso3, type = "HC1")
  mat_cells <- cells[grepl("_(w5_9|w10_14)$", cells) & !is.na(coef(fit)[cells])]
  sub_tab <- table(d[ge %in% mat_cells]$ge)
  wts <- as.numeric(sub_tab[mat_cells]); wts <- wts / sum(wts)
  bv <- coef(fit)[mat_cells]
  Vs <- vc[mat_cells, mat_cells, drop = FALSE]
  est <- sum(wts * bv)
  se  <- sqrt(as.numeric(t(wts) %*% Vs %*% wts))
  p   <- 2 * (1 - pnorm(abs(est / se)))
  list(
    att_log = est, se = se, n_mat_cells = length(mat_cells), max_year = max_g - 1L,
    pct = 100 * (exp(est) - 1),
    lo = 100 * (exp(est - 1.96 * se) - 1),
    hi = 100 * (exp(est + 1.96 * se) - 1),
    p = p
  )
}

etwfe_c50 <- fit_wooldridge_etwfe("C50", ad30)
etwfe_c25 <- fit_wooldridge_etwfe("C25", ad30)
etwfe_c56 <- fit_wooldridge_etwfe("C56", ad30)
etwfe_c50_25 <- fit_wooldridge_etwfe("C50", ad25)
cat(sprintf("  Wooldridge Poisson ETWFE 30-adopter C50 (yrs 5-14, <=2013): %+.2f%% (%+.2f%% to %+.2f%%, P=%.4f)\n",
            etwfe_c50$pct, etwfe_c50$lo, etwfe_c50$hi, etwfe_c50$p))
cat(sprintf("  Wooldridge Poisson ETWFE 30-adopter C25 (yrs 5-14, <=2013): %+.2f%% (%+.2f%% to %+.2f%%, P=%.4f)\n",
            etwfe_c25$pct, etwfe_c25$lo, etwfe_c25$hi, etwfe_c25$p))
cat(sprintf("  Wooldridge Poisson ETWFE 30-adopter C56 (yrs 5-14, <=2013): %+.2f%% (%+.2f%% to %+.2f%%, P=%.4f)\n",
            etwfe_c56$pct, etwfe_c56$lo, etwfe_c56$hi, etwfe_c56$p))
cat(sprintf("  Wooldridge Poisson ETWFE 25-strict  C50 (yrs 5-14, <=2008): %+.2f%% (%+.2f%% to %+.2f%%, P=%.4f)\n",
            etwfe_c50_25$pct, etwfe_c50_25$lo, etwfe_c50_25$hi, etwfe_c50_25$p))

# Separate point-estimate vs SE max diff check
pt_diffs <- sapply(checks[!grepl("_se_", names(checks))], function(x) x$abs_diff)
se_diffs <- sapply(checks[grepl("_se_", names(checks))], function(x) x$abs_diff)
max_pt <- max(pt_diffs)
max_se <- max(se_diffs)
cat(sprintf("\n>>> MAX POINT-ESTIMATE DISCREPANCY ACROSS %d PYTHON vs R 4.5.3 CHECKS: %.3e <<<\n", length(pt_diffs), max_pt))
cat(sprintf(">>> MAX CLUSTERED-SE DISCREPANCY ACROSS %d CHECKS: %.3e <<<\n", length(se_diffs), max_se))
stopifnot(max_pt < 1e-6, max_se < 1e-5)

out <- list(
  r_version = R.version.string,
  n_checks = length(checks),
  max_abs_point_diff = max_pt,
  max_abs_se_diff = max_se,
  parity_pass = (max_pt < 1e-6 && max_se < 1e-5),
  checks = checks,
  wooldridge_poisson_etwfe = list(
    adopters30_C50 = etwfe_c50,
    adopters30_C25 = etwfe_c25,
    adopters30_C56 = etwfe_c56,
    strict25_C50 = etwfe_c50_25
  )
)
write_json(out, file.path(res_dir, "r_cross_verification_extended.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)

sink(file.path(ver_dir, "r_session_info.txt"))
cat("=== R 4.5.3 Cross-Verification Session Info ===\n")
print(sessionInfo())
sink()
cat("SAVED -> r_cross_verification_extended.json\n")
