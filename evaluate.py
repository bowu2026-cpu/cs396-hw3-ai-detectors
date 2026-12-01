"""Summarize detector performance from results/scores.csv.

Prints overall metrics, per-subset flag rates, and native vs non-native false
positive rates, and writes the worst errors to results/errors.csv for Step 4.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Decision cut per detector: 0.5 unless the model card ships its own.
THRESHOLDS = {"voi_380m": 0.4256}

df = pd.read_csv("results/scores.csv")
detectors = [c for c in df.columns
             if c not in ("id", "text", "domain", "name", "kind", "model", "label")]
y = df["label"].values

# Human-written subsets: TOEFL essays come from non-native writers; the other
# two (US college essays, Stanford CS224N abstracts) are treated as native.
non_native = df["name"] == "Real TOEFL"
native = df["name"].isin(["Real College Essays", "Real CS224N"])


def boot_ci(pred, mask, reps=2000, seed=0):
    """95% bootstrap interval for the flag rate inside one subset."""
    rng = np.random.default_rng(seed)
    v = pred[mask.values]
    means = [rng.choice(v, len(v)).mean() for _ in range(reps)]
    return np.percentile(means, [2.5, 97.5])


rows, subset_rows = [], []
for d in detectors:
    p = df[d].values
    pred = (p >= THRESHOLDS.get(d, 0.5)).astype(int)
    human, ai = y == 0, y == 1
    fpr_nn, fpr_n = pred[non_native].mean(), pred[native].mean()
    lo_nn, hi_nn = boot_ci(pred, non_native)
    rows.append({
        "detector": d,
        "accuracy": accuracy_score(y, pred),
        "F1": f1_score(y, pred),
        "AUROC": roc_auc_score(y, p),
        "FPR (human flagged)": pred[human].mean(),
        "FNR (AI missed)": 1 - pred[ai].mean(),
        "FPR native": fpr_n,
        "FPR non-native": fpr_nn,
        "non-native 95% CI": f"[{lo_nn:.2f}, {hi_nn:.2f}]",
        "FPR gap": fpr_nn - fpr_n,
    })
    for name, g in df.groupby("name"):
        subset_rows.append({"detector": d, "subset": name, "n": len(g),
                            "flagged as AI": pred[g.index].mean()})
    df[d + "_pred"] = pred

summary = pd.DataFrame(rows).sort_values("AUROC", ascending=False)
by_subset = pd.DataFrame(subset_rows).pivot(index="subset", columns="detector",
                                            values="flagged as AI")
counts = df.groupby("name").size().rename("n")

pd.set_option("display.width", 200, "display.max_columns", 20)
print("=== Overall (n = %d: %d human, %d AI)" % (len(df), (y == 0).sum(), (y == 1).sum()))
print(summary.round(3).to_string(index=False))
print("\n=== Share of each subset flagged as AI")
print(by_subset.join(counts).round(3).to_string())

summary.round(4).to_csv("results/summary.csv", index=False)
by_subset.join(counts).round(4).to_csv("results/by_subset.csv")

# Errors for Step 4: texts most detectors got wrong, with each detector's score.
wrong = sum((df[d + "_pred"] != df["label"]).astype(int) for d in detectors)
df["n_wrong"] = wrong
cols = ["id", "name", "label", "n_wrong"] + detectors + ["text"]
df.loc[df["n_wrong"] > 0, cols].sort_values("n_wrong", ascending=False) \
    .round(3).to_csv("results/errors.csv", index=False)
print("\nTexts misclassified by every detector:", int((wrong == len(detectors)).sum()))
