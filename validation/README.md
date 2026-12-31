# Validation of BreederLab against R on published trials

This folder reproduces the comparison and the simulation reported in the BreederLab paper
(BreederLab 0.8.0, commit 717195b).

Place it at `validation/` in the BreederLab repository, then run from inside it:

```bash
Rscript get_data.R              # writes data/ from the agridat package
Rscript reference_values.R      # R reference values  -> r_values.csv, r_ward.csv, dau_means.csv
python breederlab_values.py     # BreederLab values   -> breederlab_values.csv, bl_ward.csv
python compare.py               # value-by-value comparison -> comparison_all_values.csv
python simulation.py            # 20,000 simulated augmented trials -> simulation_summary.csv
```

`reference_values.R` uses only base R, `emmeans`, `lme4`, `nlme` and `agricolae`. It shares no code with BreederLab.

Versions used in the paper: R 4.5.3, emmeans 2.0.5, lme4 2.0.6, nlme 3.1-170, agricolae 1.3-7;
Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5.

| File in data/ | Design | Original source |
|---|---|---|
| cochran.crd | CRD | Cochran and Cox 1957 |
| gomez.seedrate | RCBD | Gomez and Gomez 1984, p. 26 |
| australia.soybean | RCBD (environments used as blocks) | Basford and Tukey 1999 |
| kling.augmented | Augmented RCBD | Kling, Introduction to Augmented Experimental Design |
| belamkar.augmented | Augmented RCBD, seven single-replicate locations | Belamkar et al. 2018 (CC BY 4.0) |
| john.alpha | Alpha lattice | John and Williams 1995, p. 146 |
| burgueno.alpha | Alpha lattice | Burgueno et al. 2000 |

`timing.csv` holds the run times reported in the paper (two cores of an Intel Xeon at 2.1 GHz).
