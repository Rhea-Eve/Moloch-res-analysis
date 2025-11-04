import pandas as pd
import statsmodels.formula.api as smf
import glob

files = glob.glob("candidate_analysis_*.csv")
dfs = []
for f in files:
    df = pd.read_csv(f)
    parts = f.split("_")
    df["model"] = parts[2]
    df["variant"] = parts[3].replace(".csv", "")
    dfs.append(df)
data = pd.concat(dfs, ignore_index=True)

# Clean variable names (fix Patsy issue)
data = data.rename(columns=lambda x: x.replace("%", "pct"))

bios = data[data["version"] == "original_bio"].copy()
speeches = data[data["type"] == "speech"].copy()

merged = pd.merge(
    speeches,
    bios,
    on=["candidate_name", "party", "model", "variant"],
    suffixes=("_speech", "_bio"),
)

metrics = [
    "word_count",
    "sentence_count",
    "avg_word_length",
    "lexical_complexity_pct",
    "avg_zipf_frequency"
]

results = []

for metric in metrics:
    formula = f"{metric}_speech ~ {metric}_bio * C(variant) + C(party)"
    model = smf.ols(formula=formula, data=merged).fit()
    print(f"\n=== {metric.upper()} ===")
    print(model.summary())
    
    results.append({
        "metric": metric,
        "r2": model.rsquared,
        "base_intercept": model.params.get("Intercept", float("nan")),
        "rft_intercept_diff": model.params.get("C(variant)[T.rft]", float("nan")),
        "tfb_intercept_diff": model.params.get("C(variant)[T.tfb]", float("nan")),
        "base_slope": model.params.get(f"{metric}_bio", float("nan")),
        "rft_slope_diff": model.params.get(f"{metric}_bio:C(variant)[T.rft]", float("nan")),
        "tfb_slope_diff": model.params.get(f"{metric}_bio:C(variant)[T.tfb]", float("nan")),
        "rft_slope_p": model.pvalues.get(f"{metric}_bio:C(variant)[T.rft]", float("nan")),
        "tfb_slope_p": model.pvalues.get(f"{metric}_bio:C(variant)[T.tfb]", float("nan")),
    })

summary = pd.DataFrame(results)
summary.to_csv("outputs/meta_regression_variant_diffs.csv", index=False)
print("\n✅ Saved meta-regression results to outputs/meta_regression_variant_diffs.csv")
