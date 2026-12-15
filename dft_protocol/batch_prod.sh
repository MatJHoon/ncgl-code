#!/bin/bash
# Required environment: CONDA_ENV (conda env with RDKit), CODEDIR (absolute path of this folder),
# ORCA_DIR and MPI_DIR (ORCA and its MPI). Submit from the molecule directory with sbatch.

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:?set CONDA_ENV to an environment with RDKit}"
python -c 'import rdkit' 2>/dev/null || { echo "FATAL: rdkit unavailable in $CONDA_ENV" >&2; exit 1; }

export PATH=${MPI_DIR}/bin:$PATH
export LD_LIBRARY_PATH=${MPI_DIR}/lib:${ORCA_DIR}:$LD_LIBRARY_PATH

nprocs=$SLURM_NTASKS
ORCA=orca
CODEDIR="${CODEDIR:?set CODEDIR to the absolute path of dft_protocol}"
MKINP="python ${CODEDIR}/make_orca_inp.py"

ROOT=$SLURM_SUBMIT_DIR
RESULT=$ROOT/result.txt
CHECKPOINT=$ROOT/checkpoint.txt
STATEFILE=$ROOT/state.env

basis="6-31g*"

SCRATCH_ROOT="${TMPDIR:-/tmp}/orca_${SLURM_JOB_ID:-$$}"
mkdir -p "$SCRATCH_ROOT"
export TMPDIR="$SCRATCH_ROOT"
trap 'rm -rf "$SCRATCH_ROOT"' EXIT
echo "[scratch] using $SCRATCH_ROOT  (df: $(df -h "$SCRATCH_ROOT" | tail -1))"

is_done() { grep -qx "DONE $1" "$CHECKPOINT" 2>/dev/null; }

mark_done() { echo "DONE $1" >> "$CHECKPOINT"; }

save_state() {
    local key="$1" val="$2"
    if grep -q "^${key}=" "$STATEFILE" 2>/dev/null; then
        sed -i "s|^${key}=.*|${key}=${val}|" "$STATEFILE"
    else
        echo "${key}=${val}" >> "$STATEFILE"
    fi
}

[[ -f "$STATEFILE" ]] && source "$STATEFILE"

read_energy() { grep 'FINAL SINGLE' "$1" | tail -1 | cut -c 30- | xargs; }
orca_finished() { grep -q 'ORCA TERMINATED NORMALLY' "$1" 2>/dev/null; }

assert_not_empty() {
    if [[ -z "$2" ]]; then
        echo "FATAL: $1 is empty. Check the ORCA output in $(pwd)" >&2
        exit 1
    fi
}

prepare_opt_restart() {
    local dir="$1"
    local initial_xyz="$2"
    HAS_GBW=0

    if [[ -f $dir/system_opt.xyz ]]; then
        local natom=$(head -1 $dir/system_opt.xyz | xargs)
        local frame_lines=$((natom + 2))
        tail -n $frame_lines $dir/system_opt.xyz > $dir/_restart.xyz
        mv $dir/_restart.xyz $dir/system_opt.xyz
        echo "  [RESTART] Using last geometry from partial run ($(grep -c 'GEOMETRY OPTIMIZATION CYCLE' $dir/system_opt.out 2>/dev/null || echo '?') cycles completed)"
    else
        cp "$initial_xyz" $dir/system_opt.xyz
    fi

    if [[ -f $dir/system_opt.gbw ]]; then
        HAS_GBW=1
        echo "  [RESTART] Will reuse .gbw for initial orbital guess"
    fi
}

inject_moread() {
    local inp="$1" gbw="$2"
    sed -i '1s/^! /! MORead /' "$inp"
    sed -i "/^\* *xyz/i %moinp \"${gbw}\"" "$inp"
}

run_orca() {
    local inp="$1" out="$2"
    local workdir="$PWD"
    local scr
    scr=$(mktemp -d "$SCRATCH_ROOT/step.XXXXXX")

    find "$workdir" -maxdepth 1 -type f -exec cp -p {} "$scr"/ \;

    cd "$scr" || { echo "FATAL: cannot cd to scratch $scr" >&2; return 1; }
    "$ORCA" "$(basename "$inp")" >& "$(basename "$out")"
    local rc=$?

    shopt -s nullglob
    cp -p "$(basename "$out")" "$workdir"/ 2>/dev/null
    for f in *.xyz *.gbw *.property.txt *.engrad *.hess *.opt *_trj.xyz; do
        cp -p "$f" "$workdir"/
    done
    shopt -u nullglob

    cd "$workdir" || return 1
    rm -rf "$scr"
    return $rc
}

if ! is_done "STEP0_smiles_to_xyz"; then
    python $CODEDIR/smiles_to_xyz.py
    if [[ ! -s start.xyz ]]; then
        echo "FATAL: STEP0 produced no start.xyz (RDKit embed failed?)" >&2
        exit 1
    fi
    mark_done "STEP0_smiles_to_xyz"
fi

if ! is_done "STEP1_GS_opt"; then
    mkdir -p $ROOT/GS_opt
    cd $ROOT/GS_opt

    [[ -f $ROOT/start.xyz ]] && cp $ROOT/start.xyz . && rm $ROOT/start.xyz

    if [[ -f system_opt.xyz ]]; then
        prepare_opt_restart $ROOT/GS_opt $ROOT/GS_opt/start.xyz
        XYZ_FOR_STEP1=system_opt.xyz
    else
        XYZ_FOR_STEP1=start.xyz
    fi

    $MKINP --out system_opt.inp --xyz $XYZ_FOR_STEP1 \
           --task OPT --basis $basis --grid defgrid1 \
           --nprocs $nprocs

    [[ $HAS_GBW -eq 1 ]] && inject_moread system_opt.inp system_opt.gbw

    run_orca system_opt.inp system_opt.out

    if ! orca_finished system_opt.out; then
        echo "FATAL: STEP1 – ORCA did not terminate normally. Check GS_opt/system_opt.out" >&2
        exit 1
    fi
    if [[ ! -f system_opt.xyz ]]; then
        echo "FATAL: STEP1 – system_opt.xyz not produced. Check GS_opt/system_opt.out" >&2
        exit 1
    fi
    mark_done "STEP1_GS_opt"
fi

if ! is_done "STEP2_GS_chelpg"; then
    mkdir -p $ROOT/GS_chelpg
    cd $ROOT/GS_chelpg
    cp $ROOT/GS_opt/system_opt.xyz .

    $MKINP --out system_oneshot.inp --xyz system_opt.xyz \
           --basis $basis --extra-kw CHELPG \
           --polar \
           --nprocs $nprocs

    run_orca system_oneshot.inp system_oneshot.out

    if ! orca_finished system_oneshot.out; then
        echo "FATAL: STEP2 – ORCA did not terminate normally. Check GS_chelpg/system_oneshot.out" >&2
        exit 1
    fi

    polarizability=$(grep 'Isotropic ' system_oneshot.out | cut -c 27- | xargs)
    assert_not_empty "polarizability" "$polarizability"
    echo "Polarizability,$polarizability" >> $RESULT
    save_state "polarizability" "$polarizability"

    python $CODEDIR/CHELPG.py
    mark_done "STEP2_GS_chelpg"
fi

if ! is_done "STEP3a_GS_pcm_volume"; then
    mkdir -p $ROOT/GS_pcm
    cd $ROOT/GS_pcm
    cp $ROOT/GS_opt/system_opt.xyz .
    cp $ROOT/smiles . 2>/dev/null || true

    $MKINP --out system_volume.inp --xyz system_opt.xyz \
           --basis $basis \
           --cpcm --epsilon 3 \
           --nprocs $nprocs

    run_orca system_volume.inp system_volume.out

    if ! orca_finished system_volume.out; then
        echo "FATAL: STEP3a – ORCA did not terminate normally. Check GS_pcm/system_volume.out" >&2
        exit 1
    fi

    volume=$(grep -E 'Cavity Volume|GEPOL Volume|Total Volume' system_volume.out \
             | head -1 | awk '{print $NF}')
    assert_not_empty "volume" "$volume"
    echo "Molecular volume,$volume" >> $RESULT
    save_state "volume" "$volume"

    pi=3.14159265359
    eps=$(echo "(1 + (8*$pi*$polarizability) / (3*$volume)) / \
                (1 - (4*$pi*$polarizability) / (3*$volume))" | bc -l)
    assert_not_empty "eps (dielectric constant)" "$eps"
    echo "Dielectric constant,$eps" >> $RESULT
    save_state "eps" "$eps"

    mark_done "STEP3a_GS_pcm_volume"
fi

if ! is_done "STEP3b_GS_pcm_opt"; then
    cd $ROOT/GS_pcm

    prepare_opt_restart $ROOT/GS_pcm $ROOT/GS_opt/system_opt.xyz

    $MKINP --out system_opt.inp --xyz system_opt.xyz \
           --task OPT --basis $basis --grid defgrid1 \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    [[ $HAS_GBW -eq 1 ]] && inject_moread system_opt.inp system_opt.gbw

    run_orca system_opt.inp system_opt.out

    if ! orca_finished system_opt.out; then
        echo "FATAL: STEP3b – ORCA did not terminate normally. Check GS_pcm/system_opt.out" >&2
        exit 1
    fi

    dipole_pcm=$(grep 'Magnitude (Debye)' system_opt.out | tail -1 | awk '{print $NF}')
    assert_not_empty "dipole_pcm" "$dipole_pcm"
    echo "Dipole moment(PCM),$dipole_pcm" >> $RESULT
    save_state "dipole_pcm" "$dipole_pcm"

    neutral_energy=$(read_energy system_opt.out)
    assert_not_empty "neutral_energy" "$neutral_energy"
    save_state "neutral_energy" "$neutral_energy"

    python $CODEDIR/add_li_single.py
    mv li.xyz $ROOT/
    mark_done "STEP3b_GS_pcm_opt"
fi

if ! is_done "STEP4a_electron_vertical"; then
    mkdir -p $ROOT/electron_pcm
    cd $ROOT/electron_pcm
    cp $ROOT/GS_pcm/system_opt.xyz .

    $MKINP --out system_oneshot_1.inp --xyz system_opt.xyz \
           --charge -1 --mult 2 \
           --basis $basis \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    run_orca system_oneshot_1.inp system_oneshot_1.out

    if ! orca_finished system_oneshot_1.out; then
        echo "FATAL: STEP4a – ORCA did not terminate normally. Check electron_pcm/system_oneshot_1.out" >&2
        exit 1
    fi

    start_energy=$(read_energy system_oneshot_1.out)
    assert_not_empty "start_energy (vertical anion)" "$start_energy"
    save_state "start_energy" "$start_energy"
    mark_done "STEP4a_electron_vertical"
fi

if ! is_done "STEP4b_electron_opt"; then
    cd $ROOT/electron_pcm

    prepare_opt_restart $ROOT/electron_pcm $ROOT/GS_pcm/system_opt.xyz

    $MKINP --out system_opt.inp --xyz system_opt.xyz \
           --charge -1 --mult 2 \
           --task OPT --basis $basis --grid defgrid1 \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    [[ $HAS_GBW -eq 1 ]] && inject_moread system_opt.inp system_opt.gbw

    run_orca system_opt.inp system_opt.out

    if ! orca_finished system_opt.out; then
        echo "FATAL: STEP4b – ORCA did not terminate normally. Check electron_pcm/system_opt.out" >&2
        exit 1
    fi

    anion_energy=$(read_energy system_opt.out)
    assert_not_empty "anion_energy" "$anion_energy"
    save_state "anion_energy" "$anion_energy"
    mark_done "STEP4b_electron_opt"
fi

if ! is_done "STEP4c_neutral_at_anion_geom"; then
    mkdir -p $ROOT/electron_pcm/neutral_oneshot
    cd $ROOT/electron_pcm/neutral_oneshot
    cp $ROOT/electron_pcm/system_opt.xyz .

    $MKINP --out system_oneshot.inp --xyz system_opt.xyz \
           --basis $basis \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    run_orca system_oneshot.inp system_oneshot.out

    if ! orca_finished system_oneshot.out; then
        echo "FATAL: STEP4c – ORCA did not terminate normally. Check electron_pcm/neutral_oneshot/system_oneshot.out" >&2
        exit 1
    fi

    oneshot_energy=$(read_energy system_oneshot.out)
    assert_not_empty "oneshot_energy (neutral@anion geom)" "$oneshot_energy"
    save_state "oneshot_energy" "$oneshot_energy"

    reorg1=$(echo "27.2114 * ($start_energy - $anion_energy)" | bc -l)
    reorg2=$(echo "27.2114 * ($oneshot_energy - $neutral_energy)" | bc -l)
    reorg=$(echo "$reorg1 + $reorg2" | bc -l)
    echo "Reorganization energy,$reorg" >> $RESULT
    save_state "reorg" "$reorg"
    mark_done "STEP4c_neutral_at_anion_geom"
fi

if ! is_done "STEP5_hole_opt"; then
    mkdir -p $ROOT/hole_pcm
    cd $ROOT/hole_pcm

    prepare_opt_restart $ROOT/hole_pcm $ROOT/GS_pcm/system_opt.xyz

    $MKINP --out system_opt.inp --xyz system_opt.xyz \
           --charge 1 --mult 2 \
           --task OPT --basis $basis --grid defgrid1 \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    [[ $HAS_GBW -eq 1 ]] && inject_moread system_opt.inp system_opt.gbw

    run_orca system_opt.inp system_opt.out

    if ! orca_finished system_opt.out; then
        echo "FATAL: STEP5 – ORCA did not terminate normally. Check hole_pcm/system_opt.out" >&2
        exit 1
    fi

    cation_energy=$(read_energy system_opt.out)
    assert_not_empty "cation_energy" "$cation_energy"
    save_state "cation_energy" "$cation_energy"

    IE=$(echo "27.2114 * ($cation_energy - $neutral_energy)" | bc -l)
    EA=$(echo "27.2114 * ($neutral_energy - $anion_energy)"  | bc -l)
    echo "IE,$IE" >> $RESULT
    echo "EA,$EA" >> $RESULT
    save_state "IE" "$IE"
    save_state "EA" "$EA"
    mark_done "STEP5_hole_opt"
fi

if ! is_done "STEP6_li_atom"; then
    mkdir -p $ROOT/li_atom
    cd $ROOT/li_atom

    $MKINP --out system_oneshot.inp \
           --atoms "  Li 0 0 0" \
           --charge 0 --mult 2 \
           --basis $basis \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    run_orca system_oneshot.inp system_oneshot.out

    if ! orca_finished system_oneshot.out; then
        echo "FATAL: STEP6 – ORCA did not terminate normally. Check li_atom/system_oneshot.out" >&2
        exit 1
    fi

    li_atom_energy=$(read_energy system_oneshot.out)
    assert_not_empty "li_atom_energy" "$li_atom_energy"
    save_state "li_atom_energy" "$li_atom_energy"

    li_number=$(awk '/^[[:space:]]*Li[[:space:]]/ {n++} END {print n+0}' $ROOT/li.xyz)
    assert_not_empty "li_number" "$li_number"
    save_state "li_number" "$li_number"

    mark_done "STEP6_li_atom"
fi

if [ "$li_number" -eq 1 ]; then
    LI_MULT=2
    HOLE_CHARGE=1
    HOLE_MULT=1
else
    LI_MULT=1
    HOLE_CHARGE=1
    HOLE_MULT=2
fi

if ! is_done "STEP7a_li_pcm_opt"; then
    mkdir -p $ROOT/li_pcm_opt
    cd $ROOT/li_pcm_opt
    [[ -f $ROOT/li.xyz ]] && mv $ROOT/li.xyz .

    if [[ -f system_opt.xyz ]]; then
        prepare_opt_restart $ROOT/li_pcm_opt $ROOT/li_pcm_opt/li.xyz
        OPT_XYZ=system_opt.xyz
    else
        cp li.xyz system_opt.xyz
        OPT_XYZ=system_opt.xyz
    fi

    $MKINP --out system_opt.inp --xyz $OPT_XYZ \
           --charge 0 --mult $LI_MULT \
           --task OPT --basis $basis --grid defgrid1 \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    [[ $HAS_GBW -eq 1 ]] && inject_moread system_opt.inp system_opt.gbw

    run_orca system_opt.inp system_opt.out

    if ! orca_finished system_opt.out; then
        echo "FATAL: STEP7a – ORCA did not terminate normally. Check li_pcm_opt/system_opt.out" >&2
        exit 1
    fi

    li_energy=$(read_energy system_opt.out)
    assert_not_empty "li_energy" "$li_energy"
    save_state "li_energy" "$li_energy"

    binding_energy=$(echo "27.2114 * ($li_energy - $neutral_energy - $li_number * $li_atom_energy)" | bc -l)
    echo "Li binding energy,$binding_energy" >> $RESULT
    save_state "binding_energy" "$binding_energy"
    mark_done "STEP7a_li_pcm_opt"
fi

if ! is_done "STEP7b_li_hole_pcm"; then
    mkdir -p $ROOT/li_hole_pcm
    cd $ROOT/li_hole_pcm

    prepare_opt_restart $ROOT/li_hole_pcm $ROOT/li_pcm_opt/system_opt.xyz

    $MKINP --out system_opt.inp --xyz system_opt.xyz \
           --charge $HOLE_CHARGE --mult $HOLE_MULT \
           --task OPT --basis $basis --grid defgrid1 \
           --cpcm --epsilon $eps \
           --nprocs $nprocs

    [[ $HAS_GBW -eq 1 ]] && inject_moread system_opt.inp system_opt.gbw

    run_orca system_opt.inp system_opt.out

    if ! orca_finished system_opt.out; then
        echo "FATAL: STEP7b – ORCA did not terminate normally. Check li_hole_pcm/system_opt.out" >&2
        exit 1
    fi

    li_cation_energy=$(read_energy system_opt.out)
    assert_not_empty "li_cation_energy" "$li_cation_energy"
    save_state "li_cation_energy" "$li_cation_energy"

    li_state_energy=$(echo "-$EA + (27.2114 * ($li_cation_energy - $li_energy))" | bc -l)
    echo "Li gap state energy level,$li_state_energy" >> $RESULT
    save_state "li_state_energy" "$li_state_energy"
    mark_done "STEP7b_li_hole_pcm"
fi

if ! is_done "STEP8_organise"; then
    cd $ROOT

    cp $RESULT $ROOT/result.csv

    mkdir -p $ROOT/Vac $ROOT/PCM $ROOT/Result

    mv $ROOT/GS_opt      $ROOT/Vac/
    mv $ROOT/GS_chelpg   $ROOT/Vac/

    mv $ROOT/GS_pcm       $ROOT/PCM/GS_opt
    mv $ROOT/electron_pcm $ROOT/PCM/electron_opt
    mv $ROOT/hole_pcm     $ROOT/PCM/hole_opt
    mv $ROOT/li_pcm_opt   $ROOT/PCM/li_opt
    mv $ROOT/li_hole_pcm  $ROOT/PCM/li_hole_opt
    mv $ROOT/li_atom      $ROOT/PCM/li_atom

    mv $ROOT/result.txt $ROOT/result.csv $ROOT/Result/
    mark_done "STEP8_organise"
fi

echo "══════════════════════════════════════════"
echo "  Workflow complete.  All steps finished."
echo "══════════════════════════════════════════"
