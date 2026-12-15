# ncgl-code

Code for *Molecule-to-Film Discovery of Hosts for n-Type Charge-Generation Layers in Tandem OLEDs*.
Data: **ncgl-data**. Scripts that read deposited data assume `ncgl-code/` and `ncgl-data/` sit side by side.

| Folder | Content |
|---|---|
| `pool_generation/` | Rule-based enumeration of the phenanthroline-derived pool (`molecule_expander.py`), k-means sampling of the initial 5,000 (`kmeans_sampler.py`) and its hyperparameter search (`kmeans_optuna_hpo.py`) |
| `dft_protocol/` | ORCA workflow for IE, EA, λ and the Li gap-state level (`batch_prod.sh`, `add_li_single.py`); see its README |
| `rgcn/` | Relational graph convolutional network: featurisation (`data/`), model (`model/`), training (`run_model.py`, `run/`), prediction with the deposited models (`predict.py`), molecule generation for augmentation (`take_step.py`, `step/`), Score normalisation constants (`score_norm_ref.csv`) |
| `active_learning/al_query/` | Query selection of AL cycles 1–4 (`select_query.py`) |
| `active_learning/active_augmentation/` | Augmentation rounds: `aa1_binned_ea1.5-1.9/` (EA 1.5–1.9 eV windows of AA1), `aa1_ea1.9/` (EA ≥ 1.9 eV window of AA1), `aa2_aa3/` (AA2 and AA3); `build_seed_pool.py` builds the AA3 seed pool |
| `screening/` | Screening pool from final-model predictions (`prepare_pool.py`), pool → 400 (`stage1_select_400.py`), 400 → 40 after DFT (`stage2_select_40.py`), 40 → 10 by kMC mobility (`stage3_select_10.py`) |
| `deposition/` | LAMMPS input generation for vapour deposition (`gen_opls_depo_input.py cfg.json > input.in`, run in the film directory; per-candidate sizes in `candidate_dep_plan_400K.json`), bulk-window extraction (`carve_window.py`), check that molecules are whole after unwrapping along bonds (`unwrap_by_bonds.py`; the longest bond confirms intact molecules) |
| `film_transport/` | Hopping network from the VOTCA state database (`netlib.py`), percolation (`critical.py`), G_c table (`gc_table.py`), kMC collection (`collect_kmc.py`), σ_e and ⟨J²r²⟩ (`film_metrics.py`), Fig. 4 and SI mobility figures (`figures/`) |
| `li_doping/1_cell_build/` | OPLS-AA host cells: loose cubic packing (`build_mfirst_loose.py`) and 800 K melt (`melt.in`, `lmp -var seed N -var seed2 M -in melt.in`); the host cells were prepared by slightly different routes, and the deposited start cells are `ncgl-data/8_li_doping/mqa_cells/<host>/data.lmp`. Li insertion and the SevenNet-Nano + D3 melt–quench–anneal, identical for all cells (`insert_li_nano_mqa.py`, `mqa.in`) |
| `li_doping/2_complex_extraction/` | Host–Li complexes from the final cells (`sample_complexes_mqa.py`, cell list `cells.py`) |
| `li_doping/3_complex_dft/` | ORCA single points: complexes up to 700 atoms (`gen_jobs.py`), larger complexes split into Li clusters (`fragment_overcap.py`), whole-cell partition used for EA5-14-AA3 (`partition_cell.py`), host monomer (`monomer_job.tmpl`); gap-state collection (`collect_gap_states.py`); CPCM ε per host (`cpcm_epsilon.csv`) |
| `li_doping/4_li_binding/` | Li binding energies with SevenNet-Nano + D3 (`run_cell.py`, `driver.sh`) and the output table (`make_dat.py`) |

## Reproducing deposited tables from deposited data
```
python film_transport/gc_table.py            # -> gc_table.csv     (= ncgl-data/7_film_transport/network/gc_table.csv)
python film_transport/collect_kmc.py         # -> kmc_mu.csv       (= ncgl-data/7_film_transport/kmc/kmc_mu.csv)
python film_transport/film_metrics.py        # -> σ_e and <J²r²> per candidate
python li_doping/2_complex_extraction/sample_complexes_mqa.py <bulk_final.lmp> <out_dir> <label> <atoms per molecule>
```

## RGCN predictions
```
python rgcn/predict.py --model ../ncgl-data/3_models/final_model --smiles mols.csv --passes 10 --out pred_final.csv
python rgcn/predict.py --model ../ncgl-data/3_models/cycles/cycle_K --smiles mols.csv --passes 10 --out pred_cycleK.csv
```
`mols.csv` needs a `smiles` column (e.g. `ncgl-data/3_models/aa_pools/pool_1728968.csv`). Dropout stays active at
prediction time (MC dropout), so values differ slightly between runs; the output holds the mean over passes and the
standard deviation of the Score. Training uses `rgcn/run_model.py` with `rgcn/config.yaml` (`cycle: K`) in a working
directory holding `active_learning/cycle_K/data/{train,valid,test}.csv` and `encoder.pkl`.

## Screening
```
python screening/prepare_pool.py --pred pred_final.csv --out pool_screening.csv   # final model, final pool
python screening/stage1_select_400.py --pool pool_screening.csv                  # -> stage1_400.csv
python screening/stage2_select_40.py                                              # -> stage2_40.csv
python screening/stage3_select_10.py                                              # -> stage3_40_to_10.csv
```
DFT properties of the 400 (`ncgl-data/4_candidates/dft_validation/candidates_400_dft.csv`) follow `dft_protocol/`.

## Active learning and augmentation
`pred_cycleK.csv` denotes the predictions of the cycle-*K* model (`ncgl-data/3_models/cycles/cycle_K`)
over the pool generations listed, written by `rgcn/run_model.py`; `P` is
`ncgl-data/3_models/aa_pools/pool_1728968.csv` and `C` is `ncgl-data/3_models/cycles`.
```
# queries 1-4 (pool: initial | initial + AA1_EA1.9 | initial + AA1 + AA2 | final pool)
python active_learning/al_query/select_query.py --pred pred_cycle0.csv --labelled C/cycle_0/data --out query1_selection.csv
python active_learning/al_query/select_query.py --pred pred_cycle1.csv --pool P --generations initial AA1_EA1.9 \
       --labelled C/cycle_1/data --out query2_selection.csv
python active_learning/al_query/select_query.py --pred pred_cycle2.csv --pool P \
       --generations initial AA1_EA1.5-1.9 AA1_EA1.9 AA2 --labelled C/cycle_2/data --out query3_selection.csv
python active_learning/al_query/select_query.py --pred pred_cycle3.csv --labelled C/cycle_3/data --out query4_selection.csv

# AA1, EA 1.5-1.9 eV windows (cycle-0 model; uses its own config.yaml and reads the cycle predictions and
# valid_mc_result.pkl written by rgcn/run_model.py under ./active_learning/cycle_N/{result,others,log})
cd active_learning/active_augmentation/aa1_binned_ea1.5-1.9 && PYTHONPATH=../../../rgcn python take_step.py && cd -
# AA1, EA >= 1.9 eV (cycle-0 predictions of the initial pool; AA1_EA1.5-1.9 = rows of P with that generation)
python active_learning/active_augmentation/aa1_ea1.9/run_augmentation.py --pred pred_cycle0.csv --known AA1_EA1.5-1.9.csv --out-dir aa1_ea1.9
# AA2 (cycle-1 predictions of initial + AA1)
python active_learning/active_augmentation/aa2_aa3/run_augmentation.py --scored pred_cycle1.csv --exclude-labelled C/cycle_1/data --out-dir aa2
# AA3
python active_learning/active_augmentation/build_seed_pool.py --pred pred_cycle2.csv --pool P \
       --generations initial AA1_EA1.5-1.9 AA1_EA1.9 AA2 --out seed_pool.csv
python active_learning/active_augmentation/aa2_aa3/run_augmentation.py --scored seed_pool.csv --exclude-labelled C/cycle_3/data --out-dir aa3
```

## Li gap states
```
# per host <label> with ε from li_doping/3_complex_dft/cpcm_epsilon.csv; <cell> = ncgl-data/8_li_doping/mqa_cells/<label>/bulk_final.lmp
python li_doping/2_complex_extraction/sample_complexes_mqa.py <cell> cplx/<label> <label> <atoms per molecule>
python li_doping/3_complex_dft/gen_jobs.py cplx/<label> jobs/<label>/complexes --eps <ε>
python li_doping/3_complex_dft/fragment_overcap.py <cell> <label> <ε> --out-dir jobs/<label>/overcap     # EA3-3-AA3, EA4-1-AA3
python li_doping/3_complex_dft/partition_cell.py <cell> EA5-14-AA3 <ε> --out-dir jobs/EA5-14-AA3/partition
# host monomer: monomer_job.tmpl -> jobs/<label>/monomer; run ORCA in every job directory, then
python li_doping/3_complex_dft/collect_gap_states.py jobs          # -> gap_states.json
```

## External software (not included)
ORCA 6.1.1, LAMMPS (2 Aug 2023), VOTCA-XTP, Packmol, SevenNet with D3 (SevenNet-Nano checkpoint
`checkpoint_7net_nano_5.0.pth`; `nano_5.0.pt` is the same model deployed for LAMMPS), and Optuna, cuML and CuPy
for the k-means sampling in `pool_generation/`. Python packages of the other steps: `environment.yml`.
Paths to executables are given as placeholders (`orca`, `lmp`, `packmol`, `${ORCA_DIR}`, `${MPI_DIR}`).

## License
MIT (`LICENSE`). Citation information: `CITATION.cff`.
