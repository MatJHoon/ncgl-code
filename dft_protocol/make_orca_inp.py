#!/usr/bin/env python3

import argparse
import sys

def read_coords_from_xyz(xyz_path: str) -> str:
    with open(xyz_path) as fh:
        lines = fh.readlines()
    if len(lines) < 3:
        sys.exit(f"ERROR: {xyz_path} has fewer than 3 lines – not a valid XYZ file.")
    return "".join(lines[2:]).rstrip("\n")

def build_keyword_line(task: str, basis: str, grid: str | None,
                       extra_kw: list[str], cpcm: bool) -> str:
    tokens = []
    if cpcm:
        tokens.append("CPCM")
    tokens.append(task.upper())
    tokens.append("DFT")
    tokens.append("B3LYP")
    tokens.append(basis)
    if grid:
        tokens.append(grid)
    tokens.extend(extra_kw)
    return "! " + " ".join(tokens)

def build_inp(charge: int, mult: int, coords: str,
              keyword_line: str, nprocs: int,
              cpcm: bool, epsilon: float,
              polar: bool) -> str:
    lines = []

    lines.append(f"* xyz {charge} {mult}")
    lines.append(coords)
    lines.append("*")
    lines.append("")

    lines.append("%pal")
    lines.append(f"  nprocs {nprocs}")
    lines.append("end")
    lines.append("")

    if cpcm:
        lines.append("%cpcm")
        lines.append(f"  epsilon {epsilon}")
        lines.append("end")
        lines.append("")

    if polar:
        lines.append("%elprop")
        lines.append("  Polar 1")
        lines.append("end")
        lines.append("")

    lines.append(keyword_line)
    lines.append("")

    return "\n".join(lines)

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate an ORCA input file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument("--out",      required=True,  help="Output .inp filename")

    geo = p.add_mutually_exclusive_group(required=True)
    geo.add_argument("--xyz",   help="XYZ file to read coordinates from")
    geo.add_argument("--atoms", help="Inline atom block string")

    p.add_argument("--charge",    type=int,   default=0,        help="Charge (default 0)")
    p.add_argument("--mult",      type=int,   default=1,        help="Multiplicity (default 1)")

    p.add_argument("--task",      default="SP", choices=["OPT", "SP", "opt", "sp"],
                   help="OPT or SP (default SP)")
    p.add_argument("--basis",     default="6-311g**", help="Basis set (default 6-311g**)")
    p.add_argument("--grid",      default=None,       help="Grid keyword (e.g. defgrid1)")
    p.add_argument("--extra-kw",  nargs="*", default=[], metavar="KW",
                   help="Extra keyword tokens (e.g. CHELPG)")

    p.add_argument("--cpcm",      action="store_true", help="Add CPCM solvent block")
    p.add_argument("--epsilon",   type=float, default=3.0, help="CPCM dielectric (default 3)")

    p.add_argument("--polar",     action="store_true", help="Add %%elprop Polar 1 block")

    p.add_argument("--nprocs",    type=int,   default=1,  help="Number of processes (default 1)")

    return p.parse_args()

def main():
    args = parse_args()

    if args.xyz:
        coords = read_coords_from_xyz(args.xyz)
    else:
        coords = args.atoms

    keyword_line = build_keyword_line(
        task=args.task,
        basis=args.basis,
        grid=args.grid,
        extra_kw=args.extra_kw,
        cpcm=args.cpcm,
    )

    inp_text = build_inp(
        charge=args.charge,
        mult=args.mult,
        coords=coords,
        keyword_line=keyword_line,
        nprocs=args.nprocs,
        cpcm=args.cpcm,
        epsilon=args.epsilon,
        polar=args.polar,
    )

    with open(args.out, "w") as fh:
        fh.write(inp_text)

    print(f"[make_orca_inp] Written: {args.out}")

if __name__ == "__main__":
    main()
