# Write the seven published data sets used in the paper as CSV files, from the agridat package.
# Run from the validation/ folder:  Rscript get_data.R
if (!requireNamespace("agridat", quietly = TRUE)) install.packages("agridat")
dir.create("data", showWarnings = FALSE)
for (n in c("cochran.crd", "gomez.seedrate", "australia.soybean", "kling.augmented",
            "belamkar.augmented", "john.alpha", "burgueno.alpha")) {
  e <- new.env()
  data(list = n, package = "agridat", envir = e)
  write.csv(get(n, envir = e), file.path("data", paste0(n, ".csv")), row.names = FALSE)
}
cat("Agridat version", as.character(packageVersion("agridat")), "- data written to data/\n")
