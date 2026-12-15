#!/usr/bin/env python3
"""Predict IE, EA, lambda, Delta_Li and Score with a deposited RGCN model, using MC dropout.

The model directory is ncgl-data/3_models/final_model or ncgl-data/3_models/cycles/cycle_K
(model_NN.pt and data/train.csv). Targets are rescaled with the min/max of that model's own
train.csv; the node encoder is ncgl-data/3_models/final_model/encoder.pkl for every cycle.
Dropout is active at prediction time (MC dropout), so every pass differs; the output gives the
mean over passes and the standard deviation of the Score.

Usage: python predict.py --model <model dir> --smiles <csv with a smiles column> [--passes 10] [--out pred.csv]
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data.convert import row2data              # noqa: E402
from data.encode import get_feature_len        # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

DATA = os.path.join(HERE, "..", "..", "ncgl-data", "3_models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--encoder", default=os.path.join(DATA, "final_model", "encoder.pkl"))
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="pred.csv")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
    T, O, D = cfg["target_prop"], cfg["optim_prop"], cfg["optim_dir"]
    ref = pd.read_csv(os.path.join(HERE, "score_norm_ref.csv"))
    mu = [np.mean(ref[p]) for p in O]
    sd = [np.std(ref[p]) for p in O]

    enc = pickle.load(open(a.encoder, "rb"))
    fl = get_feature_len(enc)
    tr = pd.read_csv(os.path.join(a.model, "data", "train.csv"))
    mx = np.array([tr[p].max() for p in T])
    mn = np.array([tr[p].min() for p in T])
    pt = sorted(glob.glob(os.path.join(a.model, "model_*.pt")))[0]
    model = torch.load(pt, map_location=dev, weights_only=False)
    model.eval()

    df = pd.read_csv(a.smiles)
    for p in T:
        if p not in df.columns:
            df[p] = 0.0                              # row2data expects the target columns
    ds = [row2data(r, T, False, fl, enc) for _, r in df.iterrows()]

    passes = []
    for _ in range(a.passes):
        out = []
        for b in DataLoader(ds, batch_size=a.batch, shuffle=False):
            b = b.to(dev)
            with torch.no_grad():
                out.append(model(b.x, b.edge_index, b.edge_feat, b.batch).cpu().numpy())
        P = np.concatenate(out) * (mx - mn) + mn
        S = sum((P[:, T.index(p)] - mu[i]) / sd[i] * D[i] for i, p in enumerate(O))
        passes.append(np.column_stack([P, S]))
    A = np.stack(passes)

    res = pd.DataFrame({"smiles": df["smiles"]})
    for j, p in enumerate(T):
        res[f"Pred {p}"] = A[:, :, j].mean(0)
    res["Pred Score"] = A[:, :, -1].mean(0)
    res["Score uncertainty"] = A[:, :, -1].std(0)
    res.to_csv(a.out, index=False)
    print(f"{len(res)} molecules, {a.passes} passes, model {os.path.basename(pt)} -> {a.out}")


if __name__ == "__main__":
    main()
