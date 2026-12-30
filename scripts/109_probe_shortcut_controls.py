#!/usr/bin/env python3
"""Script 109: shortcut controls on the cross-protein-negative probe (v3a and v3b).

Input:  data/benchmarks/{v3a,v3b}_cross_neg/cross_neg_probe/test.tsv (script 53)
Output: results/probe_controls/probe_controls.json
Scores that use no binding information: the in-sample positive rate of the protein (upper bound for any protein-only score), RNA length,
the in-sample label rate of the RNA, and for selex_rbns whether the RNA length equals the most frequent length of the positives of the protein.
AUROC 0.5 means no shortcut, values above 0.5 are the amount that a model could reach without looking at the interaction.
"""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def controls(d):
    y = d.binding_label.values
    g = d.groupby
    out = {
        "rows": int(len(d)), "proteins": int(d.protein_name.nunique()),
        "protein_rate_oracle": auc(y, g("protein_name").binding_label.transform("mean")),
        "rna_length": auc(y, d.rna_sequence.str.len()),
        "rna_rate_oracle": auc(y, g("rna_sequence").binding_label.transform("mean")),
    }
    return out


def main():
    res = {}
    for tag in ("v3a", "v3b"):
        d = pd.read_csv(ROOT / f"data/benchmarks/{tag}_cross_neg/cross_neg_probe/test.tsv", sep="\t",
                        usecols=["protein_name", "rna_sequence", "binding_label", "dataset_source"])
        r = {"all": controls(d), "by_source": {s: controls(x) for s, x in d.groupby("dataset_source")}}
        s = d[d.dataset_source == "selex_rbns"].copy()
        s["L"] = s.rna_sequence.str.len()
        mode = s[s.binding_label == 1].groupby("protein_name").L.agg(lambda x: x.mode().iloc[0])
        s["match"] = (s.L == s.protein_name.map(mode)).astype(int)
        r["selex_rbns_length_match"] = {
            "auroc": auc(s.binding_label.values, s.match),
            "share_positives_with_other_length": float(1 - s[s.binding_label == 1].match.mean()),
            "share_negatives_with_other_length": float(1 - s[s.binding_label == 0].match.mean()),
            "lengths": {int(k): int(v) for k, v in s.L.value_counts().items()},
        }
        res[tag] = r
    out = ROOT / "results/probe_controls"
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_controls.json").write_text(json.dumps(res, indent=1))
    for tag, r in res.items():
        print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["all"].items()},
              "selex_rbns length match", round(r["selex_rbns_length_match"]["auroc"], 4))


if __name__ == "__main__":
    main()
