import os
import math
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ====== settings ======
BASE_DIR = "/Users/rhea/Desktop/mini-project"  # change if needed
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

METRICS = [
    "word_count",
    "sentence_count",
    "avg_word_length",
    "lexical_complexity_%",
    "avg_zipf_frequency",
]

# ====== helpers ======
def ci95(series: pd.Series):
    s = series.dropna().astype(float)
    n = len(s)
    if n == 0:
        return np.nan, np.nan
    mean = s.mean()
    std = s.std(ddof=1) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    return mean, 1.96 * se

def summarize_by_type_and_party(df: pd.DataFrame, tag: str):
    df = df.copy()
    # normalize
    df["party"] = df["party"].fillna("Unknown")
    df.loc[~df["party"].isin(["Democrat", "Republican", "Unknown"]), "party"] = "Unknown"
    df["type"] = df["type"].fillna("")
    df["group"] = np.where(df["type"].str.lower() == "speech", "speech", "bio")

    rows = []
    for party in ["Democrat", "Republican", "Unknown"]:
        for grp in ["bio", "speech"]:
            sub = df[(df["party"] == party) & (df["group"] == grp)]
            for metric in METRICS:
                if metric not in sub.columns:
                    continue
                mean, ci = ci95(sub[metric])
                rows.append({
                    "party": party,
                    "group": grp,
                    "metric": metric,
                    "n": int(sub.shape[0]),
                    "mean": mean,
                    "ci95_halfwidth": ci,
                })

    summary = pd.DataFrame(rows)
    summary_path = os.path.join(OUTPUT_DIR, f"summary_{tag}.csv")
    summary.to_csv(summary_path, index=False)

    # plots (mean ± 95% CI)
    parties = ["Democrat", "Republican", "Unknown"]
    for metric in METRICS:
        sub = summary[summary["metric"] == metric]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(parties))
        width = 0.35

        def vals(group):
            means = []
            errs = []
            for p in parties:
                row = sub[(sub.party == p) & (sub.group == group)]
                if not row.empty:
                    means.append(row["mean"].values[0])
                    errs.append(row["ci95_halfwidth"].values[0])
                else:
                    means.append(np.nan)
                    errs.append(np.nan)
            return means, errs

        bio_means, bio_errs = vals("bio")
        sp_means, sp_errs = vals("speech")

        ax.bar(x - width/2, bio_means, width, yerr=bio_errs, capsize=4, label="Bio")
        ax.bar(x + width/2, sp_means,  width, yerr=sp_errs, capsize=4, label="Speech")

        ax.set_xticks(x)
        ax.set_xticklabels(parties)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} by Party (mean ± 95% CI) — {tag}")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{tag}_{metric}_means_ci.png"), dpi=150)
        plt.close(fig)

    return summary_path

def run_regressions(df: pd.DataFrame, tag: str):
    df = df.copy()
    df["party"] = df["party"].fillna("Unknown")
    df.loc[~df["party"].isin(["Democrat", "Republican", "Unknown"]), "party"] = "Unknown"
    df["type"] = df["type"].fillna("")

    # candidate-level baseline vs speech means
    bios = df[df["type"].str.lower() == "bio"].groupby(["candidate_name", "party"], as_index=False)[METRICS].mean()
    speeches = df[df["type"].str.lower() == "speech"].groupby(["candidate_name", "party"], as_index=False)[METRICS].mean()
    merged = pd.merge(bios, speeches, on=["candidate_name", "party"], suffixes=("_bio", "_speech"))

    results = []
    for party in ["Democrat", "Republican"]:
        pm = merged[merged["party"] == party]
        if pm.empty:
            continue
        for metric in METRICS:
            xb = pm[f"{metric}_bio"].to_numpy(dtype=float)
            ys = pm[f"{metric}_speech"].to_numpy(dtype=float)
            mask = ~np.isnan(xb) & ~np.isnan(ys)
            x = xb[mask]
            y = ys[mask]
            if len(x) < 2:
                continue

            X = np.column_stack([np.ones_like(x), x])  # intercept + slope
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            a, b = beta
            yhat = X @ beta
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

            results.append({
                "file": tag,
                "party": party,
                "metric": metric,
                "n_candidates": int(len(x)),
                "intercept": a,
                "slope": b,
                "r_squared": r2,
            })

            # scatter + fit
            plt.figure(figsize=(6, 5))
            plt.scatter(x, y, label=party)
            xline = np.linspace(x.min(), x.max(), 100)
            plt.plot(xline, a + b * xline, label=f"y={a:.2f}+{b:.2f}x, R²={r2:.3f}")
            plt.xlabel(f"{metric} (bio baseline)")
            plt.ylabel(f"{metric} (speech)")
            plt.title(f"Regression — {metric} — {party} — {tag}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f"{tag}_reg_{party}_{metric}.png"), dpi=150)
            plt.close()

    reg = pd.DataFrame(results)
    out = os.path.join(OUTPUT_DIR, f"regressions_{tag}.csv")
    reg.to_csv(out, index=False)
    return out

# ====== run for every candidate_analysis_*.csv in BASE_DIR ======
if __name__ == "__main__":
    pattern = os.path.join(BASE_DIR, "candidate_analysis_*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"No files matched: {pattern}")
    else:
        print("Found files:")
        for f in files:
            print(" -", os.path.basename(f))

    for fpath in files:
        tag = os.path.splitext(os.path.basename(fpath))[0].replace("candidate_analysis_", "")
        print(f"\n🚀 Processing {os.path.basename(fpath)} → tag='{tag}'")
        df = pd.read_csv(fpath)

        # sanity check required columns
        needed = {"candidate_name","party","type","text","model_thought"}.union(METRICS)
        missing = [c for c in needed if c not in df.columns]
        if missing:
            print(f"⚠️ Skipping {os.path.basename(fpath)} — missing columns: {missing}")
            continue

        summarize_by_type_and_party(df, tag)
        run_regressions(df, tag)
        print(f"✅ Finished {os.path.basename(fpath)}. Outputs in {OUTPUT_DIR}")
