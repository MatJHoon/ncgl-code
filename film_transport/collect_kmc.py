#!/usr/bin/env python3
"""Collect kMC mobilities from <tree>/<cell>/runsZ/e_sq300/{Out.KMC, options.xml} -> kmc_mu.csv.

The field is E = 9e6 V/m (e_sq300: sqrt(E) = 300 sqrt(V/cm)).
upper_bound marks the cells whose mu_zz is reported as an upper bound (see SI).
"""
import argparse, csv, glob, os, re
import xml.etree.ElementTree as ET

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ncgl-data")
UPPER_BOUND = {"EA2-3-AA3", "EA3-4-AA3", "EA3-5-AA3"}
ap = argparse.ArgumentParser()
ap.add_argument("--tree", default=os.path.join(DATA, "7_film_transport", "kmc", "raw"))
ap.add_argument("--out", default="kmc_mu.csv")
args = ap.parse_args()

rows = []
for run in sorted(glob.glob(f"{args.tree}/*/runsZ/e_sq300")):
    cell = os.path.basename(os.path.dirname(os.path.dirname(run)))
    m = re.search(r"mu_zz\s*=\s*(\S+)", open(f"{run}/Out.KMC").read())
    fld = ET.parse(f"{run}/options.xml").getroot().findtext(".//fieldZ")
    rows.append(dict(cell=cell, field=f"{float(fld):.6e}", mu_zz=f"{float(m.group(1)):.6e}",
                     upper_bound=cell in UPPER_BOUND))

with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, ["cell", "field", "mu_zz", "upper_bound"], lineterminator="\n")
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} cells -> {args.out}")
