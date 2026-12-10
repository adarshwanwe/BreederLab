# Run Adarsh's validated AdarshAlphaLattice package (as published on GitHub) on
# alpha-lattice datasets and save its results for comparison with BreederLab.
# Usage: Rscript tests/r_reference/adarsh_reference.R OUT_DIR
suppressPackageStartupMessages({ library(AdarshAlphaLattice); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
OUT <- if (length(args) >= 1) args[1] else "adarsh_out"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
DATA <- "tests/golden/data"
sets <- list(
  adarsh_alpha_trial = list(file = "adarsh_alpha_trial.csv", rep = "Rep", block = "Block", genotype = "Genotype",
                            traits = c("DaysToFlowering", "PlantHeight_cm", "PodsPerPlant", "SeedYield_g")),
  alpha_complete = list(file = "alpha_complete.csv", rep = "rep", block = "block", genotype = "genotype", traits = "yield"),
  alpha_missing  = list(file = "alpha_missing.csv",  rep = "rep", block = "block", genotype = "genotype", traits = "yield"))
for (nm in names(sets)) {
  s <- sets[[nm]]
  d <- read.csv(file.path(DATA, s$file), stringsAsFactors = FALSE)
  res <- alpha_lattice(d, rep = s$rep, block = s$block, genotype = s$genotype, traits = s$traits,
                       word_tables = FALSE, verbose = FALSE)
  per <- list()
  for (tr in res$traits) {
    m <- res$models[[tr]]
    pa <- m$pbib$ANOVA
    vc <- as.data.frame(lme4::VarCorr(m$random))
    per[[tr]] <- list(
      pbib_anova = data.frame(source = trimws(rownames(pa)), df = pa$Df, ss = pa$`Sum Sq`, ms = pa$`Mean Sq`,
                              f = pa$`F value`, p = pa$`Pr(>F)`),
      aov = { sa <- summary(m$aov)[[1]]; data.frame(source = trimws(rownames(sa)), df = sa$Df,
                                                     ss = sa$`Sum Sq`, ms = sa$`Mean Sq`) },
      statistics = as.list(m$pbib$statistics),
      means = data.frame(genotype = rownames(m$pbib$means), mean = m$pbib$means[, 1],
                         adjusted = m$pbib$means$y.adj, se = m$pbib$means$SE, r = m$pbib$means$r),
      comparison_stderr = m$pbib$comparison$stderr,
      vc_random = data.frame(grp = vc$grp, vcov = vc$vcov),
      blues = res$blues[[tr]], blups = res$blups[[tr]])
  }
  write_json(list(summary = res$summary, genetic_parameters = res$genetic_parameters, anova = res$anova,
                  block_size = res$block_size, traits = per),
             file.path(OUT, paste0(nm, ".json")), auto_unbox = TRUE, digits = NA, na = "null")
  cat("done", nm, "\n")
}
cat(R.version.string, "| AdarshAlphaLattice", as.character(packageVersion("AdarshAlphaLattice")),
    "| agricolae", as.character(packageVersion("agricolae")), "\n")
