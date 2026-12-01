"""Step 4: try to flip detector decisions by deleting at most two words.

For each chosen example and detector, a greedy search deletes the single word
that moves the score furthest toward the opposite class, then repeats once.
Writes results/step4_flips.csv and results/step4_examples.txt (texts to paste
into pangram.com).
"""
import re

import pandas as pd

from run_detectors import DETECTORS, score

THRESHOLDS = {"voi_380m": 0.4256}
EXAMPLES = [341, 328, 453]  # two human TOEFL essays, one prompt-engineered GPT-3 abstract
TARGETS = ["desklib", "voi_380m", "hello_simpleai", "openai_roberta"]
MAX_EDITS = 2

df = pd.read_csv("results/scores.csv").set_index("id")


def run(texts, det):
    hub_id, max_len, kind = DETECTORS[det]
    return score(texts, hub_id, max_len, kind)


rows = []
for det in TARGETS:
    cut = THRESHOLDS.get(det, 0.5)
    for ex in EXAMPLES:
        words = df.loc[ex, "text"].split()
        p0 = df.loc[ex, det]
        start_ai = p0 >= cut
        current, removed, p = words, [], p0
        for _ in range(MAX_EDITS):
            cands = [current[:i] + current[i + 1:] for i in range(len(current))]
            scores = run([" ".join(c) for c in cands], det)
            # Push toward the opposite side of the cut from where we started.
            best = min(range(len(cands)), key=lambda i: scores[i] if start_ai else -scores[i])
            removed.append(current[best])
            current, p = cands[best], scores[best]
            if (p >= cut) != start_ai:
                break
        rows.append({
            "detector": det, "id": ex, "subset": df.loc[ex, "name"],
            "true": "AI" if df.loc[ex, "label"] else "human",
            "before": "AI" if start_ai else "human", "p_before": round(p0, 3),
            "after": "AI" if p >= cut else "human", "p_after": round(p, 3),
            "flipped": (p >= cut) != start_ai, "words_removed": " | ".join(removed),
        })
        print(rows[-1], flush=True)

out = pd.DataFrame(rows)
out.to_csv("results/step4_flips.csv", index=False)
print(out.drop(columns="subset").to_string(index=False))

with open("results/step4_examples.txt", "w", encoding="utf-8") as f:
    for ex in EXAMPLES:
        r = df.loc[ex]
        scores = ", ".join(f"{d}={r[d]:.2f}" for d in DETECTORS)
        f.write(f"### id {ex} | {r['name']} | truth: "
                f"{'AI' if r['label'] else 'human'}\n# {scores}\n\n{r['text']}\n\n")
