#!/usr/bin/env python
import json
import math
import sys

cfg = json.loads(open(sys.argv[1]).read())
W = []
a = W.append

SP = cfg["species"]
C60T = cfg["c60_type"]
K = cfg["burst"]
ANNEAL = cfg["anneal_ps"]
DT = cfg.get("timestep_fs", 1.0)
NB = cfg["n_bursts"]
NEAR = cfg.get("near_A", 10.0)
CLR = cfg.get("clearance_A", 11.0)
VZ = cfg.get("vz_A_per_ps", 2.0)
L = cfg["mol_length_A"]
T = cfg.get("temp_K", 300.0)
ex = cfg["read_data_extra"]
sd = cfg.get("seed", 51000)
anneal_steps = int(round(ANNEAL * 1000.0 / DT))
ELEMS = " ".join(cfg["elements"])
FL_STEPS = int(cfg.get("flight_steps", round(CLR / VZ * 1000.0 / DT * 1.02)))
FL_EVERY = int(round(cfg.get("flight_dump_ps", 0.5) * 1000.0 / DT))
LAND_EVERY = int(round(cfg.get("landing_dump_ps", 5.0) * 1000.0 / DT))
SWEEP_PS = cfg.get("sweep_ps", 25.0)
LANDING_PS = cfg.get("landing_movie_ps", 50.0)
NVE_DEPO = bool(cfg.get("nve_deposition", False))
TRAP_Z0 = cfg.get("trap_z0", 150.0)

THERM_MARGIN = cfg.get("therm_margin_A", CLR + L - 4.0)
assert THERM_MARGIN >= L + 3.0, (
    f"thermostat margin {THERM_MARGIN} A cannot cover a landed {L} A molecule")
assert THERM_MARGIN < CLR + L, (
    f"thermostat margin {THERM_MARGIN} A reaches into the insertion slab at {CLR+L} A")
_ann = anneal_steps - FL_STEPS
chunk_steps = int(round(SWEEP_PS * 1000.0 / DT))
land_steps = int(round(LANDING_PS * 1000.0 / DT))
_ann -= land_steps
if cfg.get("anneal_sweeps") == 0:
    N_SWEEP = 0
    anneal_rem = _ann
else:
    N_SWEEP = max(1, _ann // chunk_steps)
    anneal_rem = _ann - N_SWEEP * chunk_steps
sweep_ps = SWEEP_PS

RESUME = cfg.get("resume_from")

_CUT = cfg.get("cutoff_A", 10.0)
_ACC = 1.0e-4 * 332.06371
GEWALD = cfg.get("gewald") or round((1.35 - 0.15 * math.log(_ACC)) / _CUT, 5)
GEWALD_AUTO = not cfg.get("gewald")
a("units           real")
a("atom_style      full")
a("boundary        p p f")
a("")
if not RESUME:
    if cfg.get("use_pppm", False):
        a(f"pair_style      lj/cut/coul/long {cfg.get('cutoff_A', 10.0)}")
    else:
        a(f"pair_style      lj/cut/coul/cut {cfg.get('cutoff_A', 10.0)}")
    if not RESUME:
        a("pair_modify     mix geometric")
        a("bond_style      harmonic")
        a("angle_style     harmonic")
        a("dihedral_style  opls")
        a("improper_style  cvff")
        a("special_bonds   lj/coul 0.0 0.0 0.5")
    if cfg.get("use_pppm", False):
        a("kspace_style    pppm 1.0e-4")
        a("kspace_modify   slab 3.0")
        if True:
            if GEWALD_AUTO:
                pass
            a(f"kspace_modify   gewald {GEWALD}")
        if cfg.get("kspace_collective", False):
            a("kspace_modify   collective yes")
        if cfg.get("kspace_mesh"):
            a(f"kspace_modify   mesh {cfg['kspace_mesh']}")
    a("neighbor        2.0 bin")
    a("neigh_modify    every 1 delay 0 check yes")
    a("")
    pg = cfg.get("proc_grid")
    if pg:
        a(f"processors      {pg}")
    else:
        a("processors      * * 1")

if RESUME:
    _pg = cfg.get("proc_grid"); _rk = cfg.get("ranks")
    _ok = bool(_pg) and _rk is not None and \
        int(_pg.split()[0]) * int(_pg.split()[1]) * int(_pg.split()[2]) == int(_rk)
    if _ok:
        a(f"processors      {_pg}")
    else:
        if _pg and _rk is not None:
            pass
        a("processors      * * 1")
    a(f"read_restart    {RESUME}")
    if cfg.get("use_pppm", False):
        a("kspace_style    pppm 1.0e-4")
        a("kspace_modify   slab 3.0")
        a(f"kspace_modify   gewald {GEWALD}")
        if cfg.get("kspace_collective", False):
            a("kspace_modify   collective yes")
        if cfg.get("kspace_mesh"):
            a(f"kspace_modify   mesh {cfg['kspace_mesh']}")
    a("pair_modify     mix geometric")
    a("special_bonds   lj/coul 0.0 0.0 0.5")
else:
    a(f"read_data       {cfg['substrate']} {ex}")
a(f"timestep        {DT}")
a("")
FRZ = cfg.get("frozen_id_max")
if FRZ:
    a(f"group           substrate id <= {FRZ}")
    a(f"variable        ismob atom \"id > {FRZ}\"")
else:
    a(f"group           substrate type {C60T}")
    a(f"variable        ismob atom \"type != {C60T}\"")
a("group           depo dynamic all var ismob every 1")
a("velocity        substrate set 0.0 0.0 0.0")
a("fix             frz substrate setforce 0.0 0.0 0.0")
a("fix             intg all nve")
a("")
a("")
if cfg.get("frozen_id_max"):
    pass
else:
    pass
a(f"compute         cc all cluster/atom {cfg.get('cluster_cutoff_A', 4.0)}")
a("variable        zconn atom \"(c_cc==1)*z\"")
a("compute         ztopc all reduce max v_zconn")
a("compute         ztopraw all reduce max z")
a("variable        isfloat atom \"c_cc>1\"")
a("")
a("run             0")
if NVE_DEPO:
    a(f"variable        inflm atom \"(c_cc==1) && (type!={C60T})\"")
else:
    a(f"variable        ztherm equal c_ztopc+{THERM_MARGIN:.2f}")
    a("region          rtherm block EDGE EDGE EDGE EDGE EDGE v_ztherm units box")
if NVE_DEPO:
    a(f"group           film dynamic all var inflm every {cfg.get('group_every', 10)}")
else:
    a(f"group           film dynamic all var ismob region rtherm every {cfg.get('group_every', 10)}")
    a(f"fix             therm film temp/csvr {T} {T} {cfg.get('tdamp_fs', 100.0):.0f} {sd + 7}")
a("")
a("")
a(f"region          rtrap block EDGE EDGE EDGE EDGE {TRAP_Z0} EDGE units box")
a(f"group           trapped dynamic all var ismob region rtrap every {cfg.get('group_every', 10)}")
a(f"fix             trap trapped viscous {cfg.get('trap_gamma', 30.0)}")
a("")
a("compute         tmob film temp")
a("compute_modify  tmob dynamic/dof yes")
a("")
_mf = cfg.get("mol_files") or [cfg["mol_file"]]
a(f"molecule        moltmpl {' '.join(_mf)}")
if len(_mf) > 1:
    pass
a("thermo          1000")
a("thermo_style    custom step c_tmob c_ztopc c_ztopraw atoms pe")
a("thermo_modify   flush yes")
a("dump            d1 all custom %d dump.lammpstrj id mol element x y z" % anneal_steps)
a(f"dump_modify     d1 sort id append yes element {ELEMS}")
a("restart         200000 restart_a restart_b")
a("")
a("run             0")
a("")
if RESUME:
    a(f"variable        b loop {cfg['resume_burst'] + 1} {NB}")
else:
    a(f"variable        b loop {NB}")
a("label           burst")
a("  run 1")
a(f"  variable zins equal c_ztopc+{CLR}+{L/2.0:.2f}")
a("  region  rins block EDGE EDGE EDGE EDGE ${zins} $(v_zins+3.0) units box")
a(f"  variable sd equal {sd}+v_b*97")
a(f"  fix     dep all deposit {K} 0 1 ${{sd}} region rins near {NEAR} mol moltmpl "
  f"vz -{VZ/1000.0:.5f} -{VZ/1000.0:.5f} attempt {cfg.get('attempt', 200)} units box")
a(f"  dump    dfl all custom {FL_EVERY} dump_flight.lammpstrj id mol element x y z")
a(f"  dump_modify dfl sort id first yes append yes element {ELEMS}")
a(f"  run     {FL_STEPS}")
a(f"  dump_modify dfl every {LAND_EVERY}")
a(f"  run     {land_steps}")
a(f"  dump_modify dfl every {FL_EVERY}")
a("  undump  dfl")
if NVE_DEPO:
    a(f"  fix     therm film temp/csvr {T} {T} {cfg.get('tdamp_fs', 100.0):.0f} {sd + 7}")
if N_SWEEP:
    a(f"  variable  c loop {N_SWEEP}")
    a("  label     annchunk")
    a(f"    run     {chunk_steps}")
    a("    run 1")
    a("    group   floaters variable isfloat")
    a("    delete_atoms group floaters mol yes compress no")
    a("    group   floaters delete")
    a("  next      c")
    a("  jump SELF annchunk")
else:
    pass
a(f"  run     {anneal_rem}")
if NVE_DEPO:
    a("  unfix   therm")
a("  unfix   dep")
a("  region  rins delete")
a("  run 1")
a("  group   floaters variable isfloat")
a("  delete_atoms group floaters mol yes compress no")
a("  group   floaters delete")
a("  run 0")
a("  print   \"BURST ${b} atoms $(count(all)) ztop_conn $(c_ztopc) "
  "ztop_raw $(c_ztopraw)\"")
a("  write_restart resume.rst")
a("  print \"${b}\" file resume_burst.txt")
a("next b")
a("jump SELF burst")
a("")
a("write_data      final.lmp")
a("print           \"DONE_OPLS_DEP atoms $(count(all)) ztop $(c_ztopc)\"")

sys.stdout.write("\n".join(W) + "\n")
