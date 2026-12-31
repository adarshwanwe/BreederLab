"""Compare breederlab_values.csv with r_values.csv and print the summary used in the paper."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["dataset", "trait", "group", "quantity", "label"]
ITERATIVE = ["blue_reml", "blue_se", "blup", "mean_pbib", "s2g_reml", "s2e_reml", "s2b_reml", "vbar_blue",
             "vbar_blup", "h2_cullis", "h2_piepho_mohring", "gcv", "pcv", "ecv", "h2", "ga", "gam"]


def main():
    bl = pd.read_csv(HERE / "breederlab_values.csv", keep_default_na=False, dtype={"label": str})
    r = pd.read_csv(HERE / "r_values.csv", keep_default_na=False, dtype={"label": str})
    c = bl.merge(r, on=KEY, how="outer", indicator=True)
    unmatched = c[c["_merge"] != "both"]
    assert unmatched.empty, unmatched
    a, b = c["breederlab"].astype(float), c["r_value"].astype(float)
    big = np.maximum(a.abs(), b.abs())
    c["abs_diff"] = (a - b).abs()
    c["rel_diff"] = np.where(big > 0, c["abs_diff"] / big.where(big > 0, 1), 0.0)
    alpha = c["design"] == "alpha"
    c["reml"] = ((alpha & c["quantity"].isin(ITERATIVE)) | (c["group"] == "PBIB.test")
                 | (alpha & c["label"].str.contains("PBIB|REML BLUEs"))
                 | ((c["design"] == "rcbd") & (c["quantity"] == "s2g")))
    c.drop(columns="_merge").to_csv(HERE / "comparison_all_values.csv", index=False)
    print(len(c), "values compared")
    print(c.groupby("reml")["rel_diff"].agg(["size", "median", "max"]))
    print(c.groupby(["design", "reml"])["rel_diff"].agg(["size", "median", "max"]))
    w = pd.read_csv(HERE / "bl_ward.csv").merge(pd.read_csv(HERE / "r_ward.csv"), on="genotype")
    same = w.groupby("cluster_x")["cluster_y"].nunique().eq(1).all() and w["cluster_x"].nunique() == w["cluster_y"].nunique()
    print("Ward partitions identical:", bool(same))


if __name__ == "__main__":
    main()
