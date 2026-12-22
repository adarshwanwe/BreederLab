# Independent reference calculations in R for the BreederLab golden tests.
#
# Uses base R lm()/anova() (QR via LINPACK/LAPACK, R's own factor coding),
# emmeans (least-squares means and SEs), lme4 (REML), and the classical
# hand-calculation formulas of Federer (1956). Shares no code with BreederLab.
#
# Run from the repository root:   Rscript tests/r_reference/reference.R
suppressPackageStartupMessages({
  library(jsonlite); library(emmeans); library(lme4)
})
emm_options(lmer.df = "asymptotic")
# Optional argument: output directory (default: the committed fixtures). The test suite
# passes a temporary directory so it never rewrites committed reference data (audit D13).
args <- commandArgs(trailingOnly = TRUE)
DATA <- "tests/golden/data"; OUT <- if (length(args) >= 1) args[1] else "tests/golden/expected"
dir.create(OUT, showWarnings = FALSE)

anova_list <- function(a) {
  lapply(seq_len(nrow(a)), function(i) list(
    source = rownames(a)[i], df = a$Df[i], ss = a$`Sum Sq`[i],
    ms = a$`Mean Sq`[i], f = if (is.na(a$`F value`[i])) NULL else a$`F value`[i]))
}

pair_se <- function(fit, term) {
  em <- emmeans(fit, term)
  pr <- as.data.frame(pairs(em, adjust = "none"))
  labs <- do.call(rbind, strsplit(as.character(pr$contrast), " - "))
  list(emm = as.data.frame(em), pairs = data.frame(a = labs[, 1], b = labs[, 2], se = pr$SE))
}

# ------------------------------------------------------------------- CRD
for (nm in c("crd_balanced", "crd_unequal", "crd_lowvar")) {
  d <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  f <- lm(yield ~ genotype, data = d); a <- anova(f)
  mse <- a["Residuals", "Mean Sq"]; dfe <- a["Residuals", "Df"]
  ps <- pair_se(f, "genotype")
  ri <- as.vector(table(d$genotype)); N <- nrow(d)
  k <- (N - sum(ri^2) / N) / (length(ri) - 1)
  rs <- rstandard(f); ok <- hatvalues(f) < 1 - 1e-8
  sw <- shapiro.test(rs[ok])
  big <- d$genotype %in% names(which(table(d$genotype) >= 3))
  bf <- car::leveneTest(residuals(f)[big] ~ factor(d$genotype[big]), center = median)
  out <- list(
    anova = anova_list(a), p = a["genotype", "Pr(>F)"], mse = mse, df_error = dfe,
    ls_means = data.frame(genotype = as.character(ps$emm$genotype), ls_mean = ps$emm$emmean, se = ps$emm$SE),
    pairs = ps$pairs, grand_mean = mean(d$yield), cv = 100 * sqrt(mse) / mean(d$yield),
    t05 = qt(0.975, dfe), k = k, sigma2_g_anova = (a["genotype", "Mean Sq"] - mse) / k,
    studentized = unname(rs), shapiro_w = unname(sw$statistic), shapiro_p = sw$p.value,
    bf_f = bf$`F value`[1], bf_p = bf$`Pr(>F)`[1])
  if (length(unique(ri)) == 1) {
    m <- lmer(yield ~ 1 + (1 | genotype), data = d, REML = TRUE)
    vc <- as.data.frame(VarCorr(m))
    out$sigma2_g_reml <- vc$vcov[vc$grp == "genotype"]
    out$sigma2_e_reml <- vc$vcov[vc$grp == "Residual"]
  }
  write_json(out, file.path(OUT, paste0(nm, ".json")), auto_unbox = TRUE, digits = NA)
}

# ------------------------------------------------------------------ RCBD
for (nm in c("rcbd_balanced", "rcbd_missing", "rcbd_lowvar")) {
  d <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  f1 <- lm(yield ~ block + genotype, data = d)
  f2 <- lm(yield ~ genotype + block, data = d)
  a1 <- anova(f1); a2 <- anova(f2)
  mse <- a1["Residuals", "Mean Sq"]; dfe <- a1["Residuals", "Df"]
  ps <- pair_se(f1, "genotype")
  r <- nlevels(d$block)
  out <- list(
    anova_block_first = anova_list(a1), anova_genotype_first = anova_list(a2),
    ls_means = data.frame(genotype = as.character(ps$emm$genotype),
                          ls_mean = ps$emm$emmean, se = ps$emm$SE),
    pairs = ps$pairs, mse = mse, df_error = dfe,
    grand_mean = mean(d$yield), cv = 100 * sqrt(mse) / mean(d$yield))
  if (nrow(d) == nlevels(d$genotype) * r) {
    sed <- sqrt(2 * mse / r)
    out$sed <- sed; out$cd05 <- qt(0.975, dfe) * sed
    # textbook ANOVA estimator of sigma2_g for balanced data
    out$sigma2_g_anova <- (a1["genotype", "Mean Sq"] - mse) / r
    # REML (lme4): equals the ANOVA estimator when balanced and estimate > 0
    m <- lmer(yield ~ block + (1 | genotype), data = d, REML = TRUE)
    vc <- as.data.frame(VarCorr(m))
    out$sigma2_g_reml <- vc$vcov[vc$grp == "genotype"]
    out$sigma2_e_reml <- vc$vcov[vc$grp == "Residual"]
  }
  write_json(out, file.path(OUT, paste0(nm, ".json")), auto_unbox = TRUE, digits = NA)
}

# ------------------------------------------------------------ Augmented RCBD
for (nm in c("aug_standard", "aug_large", "aug_missing_check")) {
  d <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  d$chk <- d$type == "check"
  d$grp <- factor(ifelse(d$chk, as.character(d$entry), "TEST"))
  d$tst <- factor(ifelse(d$chk, "CHECK", as.character(d$entry)))
  b <- nlevels(d$block); cc <- length(unique(d$entry[d$chk]))
  tt <- length(unique(d$entry[!d$chk]))

  aT <- anova(lm(yield ~ block + entry, data = d))   # treatments adjusted
  aB <- anova(lm(yield ~ entry + block, data = d))   # blocks adjusted
  aS <- anova(lm(yield ~ block + grp + tst, data = d))  # block, (check+TvC), test adj.
  mse <- aT["Residuals", "Mean Sq"]; dfe <- aT["Residuals", "Df"]

  # check SS with zero-on-test sum contrasts (R arithmetic), works with missing checks
  Xc <- matrix(0, nrow(d), cc - 1)
  Xc[d$chk, ] <- model.matrix(~ droplevels(entry), data = d[d$chk, ],
                              contrasts.arg = list(`droplevels(entry)` = "contr.sum"))[, -1]
  aC <- anova(lm(yield ~ block + Xc, data = d))
  ss_check_elim <- aC["Xc", "Sum Sq"]

  # Table II partitions ignoring blocks: classical formulas
  ych <- d$yield[d$chk]; yte <- d$yield[!d$chk]
  ss_check_ign <- sum(tapply(ych, droplevels(d$entry[d$chk]), function(v) sum(v)^2 / length(v))) -
    sum(ych)^2 / length(ych)
  ss_test_ign <- sum((yte - mean(yte))^2)  # tests are unreplicated
  ss_trt_ign <- aB["entry", "Sum Sq"]

  ps <- pair_se(lm(yield ~ block + entry, data = d), "entry")
  ent_block <- tapply(as.character(d$block), d$entry, `[`, 1)
  is_chk_lab <- tapply(d$chk, d$entry, `[`, 1)
  pp <- ps$pairs
  pp$type <- unname(with(pp, ifelse(is_chk_lab[a] & is_chk_lab[b], "two checks",
               ifelse(!is_chk_lab[a] & !is_chk_lab[b],
                 ifelse(ent_block[a] == ent_block[b], "two tests, same block",
                        "two tests, different blocks"), "test vs check"))))
  pp$type <- as.vector(pp$type)
  se_by_type <- aggregate(se ~ type, data = pp, FUN = mean)

  out <- list(
    anova_treat_adjusted = anova_list(aT), anova_block_adjusted = anova_list(aB),
    anova_split = anova_list(aS),
    ss_check_elim_blocks = ss_check_elim,
    ss_check_ign_blocks = ss_check_ign, ss_test_ign_blocks = ss_test_ign,
    ss_tvc_ign_blocks = ss_trt_ign - ss_check_ign - ss_test_ign,
    mse = mse, df_error = dfe, b = b, c = cc, t = tt,
    ls_means = data.frame(entry = as.character(ps$emm$entry), ls_mean = ps$emm$emmean, se = ps$emm$SE),
    se_by_type = se_by_type)

  if (nm != "aug_missing_check") {
    # Federer (1956) hand formulas, standard layout only
    chk <- d[d$chk, ]
    out$ss_error_check_interaction <- anova(lm(yield ~ entry + block, data = droplevels(chk)))["Residuals", "Sum Sq"]
    rj <- tapply(chk$yield, chk$block, mean) - mean(chk$yield)
    te <- d[!d$chk, ]
    out$federer_adj_test <- data.frame(entry = as.character(te$entry),
                                       adj = as.numeric(te$yield - rj[as.character(te$block)]))
    out$federer_check_means <- as.list(tapply(chk$yield, droplevels(chk$entry), mean))
    out$federer_se <- list(
      `two checks` = sqrt(2 * mse / b),
      `two tests, same block` = sqrt(2 * mse),
      `two tests, different blocks` = sqrt(2 * mse * (1 + 1 / cc)),
      `test vs check` = sqrt(mse * (1 + 1 / b + 1 / cc - 1 / (b * cc))))
  }
  write_json(out, file.path(OUT, paste0(nm, ".json")), auto_unbox = TRUE, digits = NA)
}
# ------------------------------------------------------------ Augmented designs of any shape
hat0 <- function(X) { q <- qr(X); Q <- qr.Q(q)[, seq_len(q$rank), drop = FALSE]; Q %*% t(Q) }
for (nm in c("augflex_uneven", "augflex_linked", "augflex_single", "augflex_noblocks")) {
  d <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  hb <- "block" %in% names(d)
  chk <- d$type == "check"
  d$grp <- factor(ifelse(chk, as.character(d$entry), "TEST"))
  full <- if (hb) lm(yield ~ block + entry, data = d) else lm(yield ~ entry, data = d)
  red <- if (hb) lm(yield ~ block + grp, data = d) else lm(yield ~ grp, data = d)
  cmp <- anova(red, full)                      # tests after blocks, checks, test vs check
  X1 <- model.matrix(red); X2 <- model.matrix(full)
  Z <- model.matrix(~ 0 + entry, d)[, levels(d$entry) %in% unique(as.character(d$entry[!chk]))]
  k <- sum(diag(t(Z) %*% (hat0(X2) - hat0(X1)) %*% Z)) / cmp$Df[2]
  a <- anova(full); mse <- a["Residuals", "Mean Sq"]
  ps <- pair_se(full, "entry"); pp <- ps$pairs
  is_c <- tapply(chk, d$entry, `[`, 1)
  bl <- if (hb) tapply(as.character(d$block), d$entry, `[`, 1) else NULL
  pp$type <- ifelse(is_c[pp$a] & is_c[pp$b], "two checks",
             ifelse(is_c[pp$a] | is_c[pp$b], "test vs check",
             if (hb) ifelse(bl[pp$a] == bl[pp$b], "two tests, same block", "two tests, different blocks")
             else "two tests"))
  st <- do.call(rbind, lapply(split(pp$se, as.vector(pp$type)), function(x)
    data.frame(mean = mean(x), min = min(x), max = max(x), n = length(x))))
  st$type <- rownames(st)
  out <- list(df_error = a["Residuals", "Df"], mse = mse,
              ss_entry_adj = a["entry", "Sum Sq"], df_entry = a["entry", "Df"],
              ss_test = cmp$`Sum of Sq`[2], df_test = cmp$Df[2], k = k,
              sigma2_g = (cmp$`Sum of Sq`[2] / cmp$Df[2] - mse) / k,
              ls_means = data.frame(entry = as.character(ps$emm$entry), ls_mean = ps$emm$emmean, se = ps$emm$SE),
              se_d = st)
  if (hb) out$ss_block_elim <- anova(lm(yield ~ entry + block, data = d))["block", "Sum Sq"]
  if (hb) {
    f <- full; d$q <- (fitted(f) - mean(fitted(f)))^2
    out$tukey_f <- anova(lm(yield ~ block + entry + q, data = d))["q", "F value"]
  }
  write_json(out, file.path(OUT, paste0(nm, ".json")), auto_unbox = TRUE, digits = NA)
}
cat("R reference values written to", OUT, "\n")
cat(R.version.string, "| emmeans", as.character(packageVersion("emmeans")),
    "| lme4", as.character(packageVersion("lme4")), "\n")

# ------------------------------------------------------------ Diagnostics
diag_ref <- function(d, f, grp) {
  d$q <- (fitted(f) - mean(fitted(f)))^2
  a <- anova(update(f, . ~ . + q, data = d))
  rs <- rstandard(f); h <- hatvalues(f); ok <- h < 1 - 1e-8
  sw <- shapiro.test(rs[ok])
  bf <- car::leveneTest(residuals(f)[ok] ~ factor(d[[grp]][ok]), center = median)
  list(tukey_f = a["q", "F value"], tukey_p = a["q", "Pr(>F)"], tukey_df2 = a["Residuals", "Df"],
       shapiro_w = unname(sw$statistic), shapiro_p = sw$p.value,
       bf_f = bf$`F value`[1], bf_p = bf$`Pr(>F)`[1], studentized = unname(rs))
}
for (nm in c("rcbd_balanced", "rcbd_missing")) {
  d <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  write_json(diag_ref(d, lm(yield ~ block + genotype, data = d), "block"),
             file.path(OUT, paste0("diag_", nm, ".json")), auto_unbox = TRUE, digits = NA)
}
d <- read.csv(file.path(DATA, "aug_standard.csv"), stringsAsFactors = TRUE)
write_json(diag_ref(d, lm(yield ~ block + entry, data = d), "block"),
           file.path(OUT, "diag_aug_standard.json"), auto_unbox = TRUE, digits = NA)

# ------------------------------------------------------------ Alpha lattice
emm_options(lmer.df = "asymptotic")
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-12, maxfun = 1e5))
for (nm in c("alpha_complete", "alpha_missing")) {
  d0 <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  d <- droplevels(d0[!is.na(d0$yield), ])  # a genotype with no data is not part of the analysis
  d$rb <- interaction(d$rep, d$block, drop = TRUE)
  a1 <- anova(lm(yield ~ rep + rb + genotype, data = d))
  a2 <- anova(lm(yield ~ rep + genotype + rb, data = d))
  a3 <- anova(lm(yield ~ rep + genotype, data = d))
  intra <- lm(yield ~ rep + rep:block + genotype, data = d)
  ei <- as.data.frame(emmeans(intra, "genotype", nesting = "block %in% rep"))
  mr <- lmer(yield ~ rep + (1 | rb) + (1 | genotype), data = d, REML = TRUE, control = ctrl)
  mf <- lmer(yield ~ rep + genotype + (1 | rb), data = d, REML = TRUE, control = ctrl)
  vr <- as.data.frame(VarCorr(mr)); vf <- as.data.frame(VarCorr(mf))
  ef <- emmeans(mf, "genotype")
  efd <- as.data.frame(ef)
  pf <- as.data.frame(pairs(ef, adjust = "none"))
  vbar_blue <- mean(pf$SE^2)
  # BLUP prediction error variances by Henderson's mixed model equations (independent of the V-based code)
  X <- model.matrix(~ rep, d); Zb <- model.matrix(~ 0 + rb, d); Zg <- model.matrix(~ 0 + genotype, d)
  s2g <- vr$vcov[vr$grp == "genotype"]; s2b <- vr$vcov[vr$grp == "rb"]; s2e <- vr$vcov[vr$grp == "Residual"]
  Z <- cbind(Zb, Zg)
  Ginv <- diag(c(rep(s2e / s2b, ncol(Zb)), rep(s2e / s2g, ncol(Zg))))
  C <- rbind(cbind(crossprod(X), crossprod(X, Z)), cbind(crossprod(Z, X), crossprod(Z) + Ginv))
  Ci <- solve(C)
  idx <- (ncol(X) + ncol(Zb) + 1):ncol(C)
  PEV <- s2e * Ci[idx, idx]
  dd <- diag(PEV); m <- length(dd)
  vbar_blup <- ((m - 1) * sum(dd) - (sum(PEV) - sum(dd))) / (m * (m - 1) / 2)
  blup <- ranef(mr)$genotype
  out <- list(
    anova_rep_block_geno = anova_list(a1), anova_rep_geno_block = anova_list(a2),
    mse_rcbd = a3["Residuals", "Mean Sq"], n_reps = nlevels(d$rep),
    intra_means = data.frame(genotype = as.character(ei$genotype), mean = ei$emmean, se = ei$SE),
    reml_random = list(genotype = s2g, block = s2b, residual = s2e),
    reml_fixed = list(block = vf$vcov[vf$grp == "rb"], residual = vf$vcov[vf$grp == "Residual"]),
    blue = data.frame(genotype = as.character(efd$genotype), mean = efd$emmean, se = efd$SE),
    vbar_blue = vbar_blue, vbar_blup = vbar_blup,
    blup = data.frame(genotype = rownames(blup), blup = blup[, 1]),
    h2_cullis = 1 - vbar_blup / (2 * s2g), h2_pm = s2g / (s2g + vbar_blue / 2))
  write_json(out, file.path(OUT, paste0(nm, ".json")), auto_unbox = TRUE, digits = NA)
}

# ------------------------------------------------------- Association and multivariate
hat <- function(X) { q <- qr(X); Q <- qr.Q(q)[, seq_len(q$rank), drop = FALSE]; Q %*% t(Q) }
multi_sets <- list(
  crd_multitrait  = list(traits = c("DFF", "PH", "PPP", "SYP"), design = "crd"),
  rcbd_multitrait = list(traits = c("DFF", "PH", "PPP", "SYP"), design = "rcbd"),
  aug_multitrait  = list(traits = c("DFF", "DTM", "PH_cm", "PPP", "HSW_g", "SYP_g"), design = "aug"))
for (nm in names(multi_sets)) {
  s <- multi_sets[[nm]]; tr <- s$traits
  d <- read.csv(file.path(DATA, paste0(nm, ".csv")), stringsAsFactors = TRUE)
  Y <- as.matrix(d[, tr])
  if (s$design == "crd") {
    fit <- manova(Y ~ genotype, data = d); term <- "genotype"
    X1 <- model.matrix(~ 1, d); X2 <- model.matrix(~ genotype, d)
    Z <- model.matrix(~ 0 + genotype, d)
    fitm <- function(t) lm(as.formula(paste(t, "~ genotype")), data = d)
    ent <- "genotype"; keep <- function(x) rep(TRUE, length(x))
  } else if (s$design == "rcbd") {
    fit <- manova(Y ~ block + genotype, data = d); term <- "genotype"
    X1 <- model.matrix(~ block, d); X2 <- model.matrix(~ block + genotype, d)
    Z <- model.matrix(~ 0 + genotype, d)
    fitm <- function(t) lm(as.formula(paste(t, "~ block + genotype")), data = d)
    ent <- "genotype"; keep <- function(x) rep(TRUE, length(x))
  } else {
    d$chk <- d$Type == "check"
    d$grp <- factor(ifelse(d$chk, as.character(d$Entry), "TEST"))
    d$tst <- factor(ifelse(d$chk, "CHECK", as.character(d$Entry)))
    fit <- manova(Y ~ Block + grp + tst, data = d); term <- "tst"
    X1 <- model.matrix(~ Block + grp, d); X2 <- model.matrix(~ Block + grp + tst, d)
    Z <- model.matrix(~ 0 + Entry, d)[, levels(d$Entry) %in% unique(as.character(d$Entry[!d$chk]))]
    fitm <- function(t) lm(as.formula(paste(t, "~ Block + Entry")), data = d)
    ent <- "Entry"; keep <- function(x) grepl("^M-", x)
  }
  SS <- summary(fit)$SS
  dfs <- summary(fit)$stats[, "Df"]
  MG <- SS[[term]] / dfs[term]; ME <- SS$Residuals / dfs["Residuals"]
  P <- hat(X2) - hat(X1)
  k <- sum(diag(t(Z) %*% P %*% Z)) / (qr(X2)$rank - qr(X1)$rank)
  Sg <- (MG - ME) / k; Sp <- Sg + ME
  rg <- cov2cor(Sg); rp <- cov2cor(Sp); re <- cov2cor(ME)
  y <- tail(tr, 1); x <- head(tr, -1)
  path_g <- solve(rg[x, x], rg[x, y]); path_p <- solve(rp[x, x], rp[x, y])
  M <- sapply(tr, function(t) { e <- as.data.frame(emmeans(fitm(t), ent)); setNames(e$emmean, as.character(e[[ent]])) })
  M <- M[keep(rownames(M)), , drop = FALSE]
  cm <- cor(M); ct <- cor.test(M[, x[1]], M[, y])
  pc <- prcomp(M, scale. = TRUE)
  D2 <- t(sapply(seq_len(nrow(M)), function(i) mahalanobis(M, M[i, ], ME)))
  hw <- hclust(dist(scale(M)), method = "ward.D2")
  hd <- hclust(as.dist(sqrt(D2)), method = "ward.D2")
  out <- list(traits = tr, k = k, df_g = unname(dfs[term]), df_e = unname(dfs["Residuals"]),
              MG = MG, ME = ME, Sg = Sg, rg = rg, rp = rp, re = re,
              path_g = as.list(path_g), path_p = as.list(path_p),
              resid_g = sqrt(1 - sum(path_g * rg[x, y])), resid_p = sqrt(1 - sum(path_p * rp[x, y])),
              means = data.frame(genotype = rownames(M), M, check.names = FALSE),
              cor_means = cm, cor_test = list(r = unname(ct$estimate), p = ct$p.value),
              pca_ev = pc$sdev^2, pca_abs_rot = abs(pc$rotation),
              d2 = D2, genotypes = rownames(M),
              ward_std5 = cutree(hw, 5), ward_d2_5 = cutree(hd, 5))
  write_json(out, file.path(OUT, paste0("multi_", nm, ".json")), auto_unbox = TRUE, digits = NA)
}
