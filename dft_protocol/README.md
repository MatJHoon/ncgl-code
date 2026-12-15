# DFT protocol

All molecular properties are computed with ORCA 6.1 at the B3LYP/6-31G* level with CPCM (RIJCOSX with def2/J, the ORCA
default for hybrid functionals); geometry optimisations use `defgrid1` and single-point energies the default grid (`DefGrid2`);
the dielectric constant of each molecule follows from its gas-phase polarizability α and CPCM cavity
volume V by the Clausius–Mossotti relation ε = (1 + 2x)/(1 − x), x = 4πα/(3V).
Every property is a total-energy difference (1 Hartree = 27.2114 eV).

| Property | Definition |
|---|---|
| IE (adiabatic) | E(cation) − E(neutral), each at its own optimised geometry |
| EA (adiabatic) | E(neutral) − E(anion) |
| λ (electron, four-point) | [E(anion @ neutral geom.) − E(anion)] + [E(neutral @ anion geom.) − E(neutral)] |
| Li gap-state level | −EA + [E(Li complex, cation) − E(Li complex, neutral)] |

**Li placement.** Phenanthroline sites are detected by SMARTS; one Li is placed on the bisector of the two
N lone pairs of one site (`add_li_single.py`, `li_site` file gives the site index). Each site is computed
separately and the largest Li gap-state level over sites is used.

**Score.** Score = −(z_λ + z_Li-gap), z_λ = (λ − 0.3254)/0.0798, z_Li-gap = (Li_gap − 1.1899)/0.1858.
The constants are the mean and standard deviation of the initial 4,000-molecule training set
(`../rgcn/score_norm_ref.csv`) and are fixed for all cycles.

**Workflow** (`batch_prod.sh`, one molecule per job, restartable):
SMILES → 3D (RDKit) → gas-phase optimisation → CHELPG single point and polarizability → CPCM cavity volume
→ CPCM neutral optimisation → anion (vertical, optimised, neutral at anion geometry) → cation optimisation
→ Li complex neutral and cation optimisations → results.

**Run.** One directory per molecule containing `smiles` (one SMILES) and `li_site` (index of the N,N pocket
for the Li complex), then
`export CODEDIR=<abs. path>/ncgl-code/dft_protocol CONDA_ENV=<env> ORCA_DIR=<orca dir> MPI_DIR=<mpi dir>` and
`sbatch --export=ALL $CODEDIR/batch_prod.sh` from that directory. For hosts with several pockets, one directory per pocket; the largest Li gap is kept.

Helpers called through `CODEDIR`: `smiles_to_xyz.py` (RDKit embedding), `make_orca_inp.py` (ORCA input writer), `CHELPG.py` (most negative CHELPG charge), `add_li_single.py` (Li placement).
