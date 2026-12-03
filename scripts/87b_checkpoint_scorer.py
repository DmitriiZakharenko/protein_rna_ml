#!/usr/bin/env python3
"""Script 87b: scorer wrapper of a V2 or V4 checkpoint for scripts 87 and 92.

`make()` returns score(protein_sequence, [rna, ...]) -> array of logits, built from the loader of script 51 and the batching of script 61.
The checkpoint is read from environment variables so that the file can be passed to `--scorer scripts/87b_checkpoint_scorer.py:make`.

  SCORER_KIND   v2 or v4 (argument `kind` of `load_model` in script 51)
  SCORER_CKPT   path of best_model.pt (relative to the project root or absolute)
  RNA_MAX       default 60
  PROT_MAX      default 700

Not run against a checkpoint on this machine (checkpoints are on the GPU VM only), the import and the selftest use a stub.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make():
    import torch
    kind, ckpt = os.environ["SCORER_KIND"], Path(os.environ["SCORER_CKPT"])
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    rna_max, prot_max = int(os.environ.get("RNA_MAX", 60)), int(os.environ.get("PROT_MAX", 700))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sf = _load("suite51", "51_eclip_eval_suite.py")
    model, fwd = sf.load_model(kind, ckpt, device)

    @torch.no_grad()
    def score(prot: str, rnas: list, batch: int = 2048) -> np.ndarray:
        p = torch.from_numpy(sf.one_hot([prot], prot_max, sf.AA_LUT, 20)).to(device)
        out = np.zeros(len(rnas), dtype=np.float32)
        for i in range(0, len(rnas), batch):
            r = torch.from_numpy(sf.one_hot([x.upper().replace("T", "U") for x in rnas[i:i + batch]], rna_max, sf.RNA_LUT, 4)).to(device)
            out[i:i + batch] = fwd(model, r, p.expand(len(r), -1, -1)).float().cpu().numpy().reshape(-1)
        return out
    return score


if __name__ == "__main__":
    print(__doc__)
