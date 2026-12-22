# -----------------------------------------------------------------------------
# Test of Solver.CLM.RSTDumpInterval
#
# The key writes the CLM restart files every n CLM steps, named with the step
# (istep, the simulation hour here): washita.rst.<istep>.<rank>
#
# Runs on the 5x5 CLM box used by clm_restart.py:
#   hourly   : reference, DailyRST=False writes a restart file every hour
#   interval : RSTDumpInterval=3 with WriteLastRST=True and DailyRST=True,
#              which the new key must override
#   reuse    : RSTDumpInterval=3, half hour time step with ReuseCount=2
#   warm     : reuse restarted from its hour 3 files
#
# Checks:
#   1. Only the files for hours 3, 6 and 9 are written.
#   2. They are identical to the hourly files for the same hours.
#   3. With ReuseCount=2 the files hold the state at the END of the hour in the
#      file name, and a restart from them reproduces the continuous run.
# -----------------------------------------------------------------------------

import glob
import os
import struct
import sys

from parflow import Run
from parflow.tools.fs import cp, get_absolute_path, mkdir, rm
from parflow.tools.compare import pf_test_file

NX = NY = 5
NLEVSOI = 10

FORCING_FILE = "snow_forcing_restart.1hr.txt"
NUM_FORCING_HOURS = 12
START_HOUR = 6  # shr in drv_clmin.dat


def stage_inputs(run_name):
    dir_name = get_absolute_path(f"test_output/{run_name}")
    # Start clean, the test checks which restart files exist
    rm(dir_name)
    mkdir(dir_name)
    cp("$PF_SRC/test/tcl/clm/drv_clmin.dat", dir_name)
    cp("$PF_SRC/test/tcl/clm/drv_vegm.dat", dir_name)
    cp("$PF_SRC/test/tcl/clm/drv_vegp.dat", dir_name)

    # Tile the 6-hour snow forcing to cover the run
    src = get_absolute_path("$PF_SRC/test/tcl/clm/snow_forcing.1hr.txt")
    with open(src) as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
    with open(f"{dir_name}/{FORCING_FILE}", "w") as f:
        for i in range(NUM_FORCING_HOURS):
            f.write(lines[i % len(lines)] + "\n")
    return dir_name


def set_restart_startcode(dir_name):
    """Flip drv_clmin.dat to restart mode (startcode=1, clm_ic=1)."""
    path = f"{dir_name}/drv_clmin.dat"
    with open(path) as f:
        text = f.read()
    text = text.replace("startcode      2", "startcode      1")
    text = text.replace("clm_ic         2", "clm_ic         1")
    assert "startcode      1" in text and "clm_ic         1" in text
    with open(path, "w") as f:
        f.write(text)


def rst_name(hour):
    return f"washita.rst.{hour:05d}.0"


def check_files(dir_name, hours):
    """The run must have written the restart files for these hours, no others."""
    found = sorted(os.path.basename(p) for p in glob.glob(f"{dir_name}/washita.rst.*"))
    expected = [rst_name(hour) for hour in hours]
    if found != expected:
        print(f"FAILED: {dir_name} has restart files {found}, expected {expected}")
        return False
    return True


def check_clock(dir_name, hour):
    """The CLM clock in the file must be at the end of the hour in its name."""
    with open(f"{dir_name}/{rst_name(hour)}", "rb") as f:
        f.read(4)  # Fortran record marker
        yr, mo, da, hr, mn, ss = struct.unpack("=6i", f.read(24))
    if (hr, mn, ss) != (START_HOUR + hour, 0, 0):
        print(f"FAILED: {rst_name(hour)} was written at {hr:02d}:{mn:02d}:{ss:02d}")
        return False
    return True


def build_run(run_name):
    run = Run(run_name, __file__)

    run.FileVersion = 4

    run.Process.Topology.P = 1
    run.Process.Topology.Q = 1
    run.Process.Topology.R = 1

    run.ComputationalGrid.Lower.X = 0.0
    run.ComputationalGrid.Lower.Y = 0.0
    run.ComputationalGrid.Lower.Z = 0.0

    run.ComputationalGrid.DX = 1000.0
    run.ComputationalGrid.DY = 1000.0
    run.ComputationalGrid.DZ = 0.5

    run.ComputationalGrid.NX = NX
    run.ComputationalGrid.NY = NY
    run.ComputationalGrid.NZ = 10

    run.GeomInput.Names = "domain_input"
    run.GeomInput.domain_input.InputType = "Box"
    run.GeomInput.domain_input.GeomName = "domain"

    run.Geom.domain.Lower.X = 0.0
    run.Geom.domain.Lower.Y = 0.0
    run.Geom.domain.Lower.Z = 0.0
    run.Geom.domain.Upper.X = 5000.0
    run.Geom.domain.Upper.Y = 5000.0
    run.Geom.domain.Upper.Z = 5.0
    run.Geom.domain.Patches = "x_lower x_upper y_lower y_upper z_lower z_upper"

    run.Geom.Perm.Names = "domain"
    run.Geom.domain.Perm.Type = "Constant"
    run.Geom.domain.Perm.Value = 0.2

    run.Perm.TensorType = "TensorByGeom"
    run.Geom.Perm.TensorByGeom.Names = "domain"
    run.Geom.domain.Perm.TensorValX = 1.0
    run.Geom.domain.Perm.TensorValY = 1.0
    run.Geom.domain.Perm.TensorValZ = 1.0

    run.SpecificStorage.Type = "Constant"
    run.SpecificStorage.GeomNames = "domain"
    run.Geom.domain.SpecificStorage.Value = 1.0e-6

    run.Phase.Names = "water"
    run.Phase.water.Density.Type = "Constant"
    run.Phase.water.Density.Value = 1.0
    run.Phase.water.Viscosity.Type = "Constant"
    run.Phase.water.Viscosity.Value = 1.0

    run.Contaminants.Names = ""
    run.Gravity = 1.0

    run.TimingInfo.BaseUnit = 1.0
    run.TimingInfo.StartCount = 0
    run.TimingInfo.StartTime = 0.0
    run.TimingInfo.StopTime = 5
    run.TimingInfo.DumpInterval = -1
    run.TimeStep.Type = "Constant"
    run.TimeStep.Value = 1.0

    run.Geom.Porosity.GeomNames = "domain"
    run.Geom.domain.Porosity.Type = "Constant"
    run.Geom.domain.Porosity.Value = 0.390

    run.Domain.GeomName = "domain"

    run.Phase.water.Mobility.Type = "Constant"
    run.Phase.water.Mobility.Value = 1.0

    run.Phase.RelPerm.Type = "VanGenuchten"
    run.Phase.RelPerm.GeomNames = "domain"
    run.Geom.domain.RelPerm.Alpha = 3.5
    run.Geom.domain.RelPerm.N = 2.0

    run.Phase.Saturation.Type = "VanGenuchten"
    run.Phase.Saturation.GeomNames = "domain"
    run.Geom.domain.Saturation.Alpha = 3.5
    run.Geom.domain.Saturation.N = 2.0
    run.Geom.domain.Saturation.SRes = 0.01
    run.Geom.domain.Saturation.SSat = 1.0

    run.Wells.Names = ""

    run.Cycle.Names = "constant"
    run.Cycle.constant.Names = "alltime"
    run.Cycle.constant.alltime.Length = 1
    run.Cycle.constant.Repeat = -1

    run.BCPressure.PatchNames = "x_lower x_upper y_lower y_upper z_lower z_upper"

    run.Patch.x_lower.BCPressure.Type = "FluxConst"
    run.Patch.x_lower.BCPressure.Cycle = "constant"
    run.Patch.x_lower.BCPressure.alltime.Value = 0.0

    run.Patch.y_lower.BCPressure.Type = "FluxConst"
    run.Patch.y_lower.BCPressure.Cycle = "constant"
    run.Patch.y_lower.BCPressure.alltime.Value = 0.0

    run.Patch.z_lower.BCPressure.Type = "FluxConst"
    run.Patch.z_lower.BCPressure.Cycle = "constant"
    run.Patch.z_lower.BCPressure.alltime.Value = 0.0

    run.Patch.x_upper.BCPressure.Type = "FluxConst"
    run.Patch.x_upper.BCPressure.Cycle = "constant"
    run.Patch.x_upper.BCPressure.alltime.Value = 0.0

    run.Patch.y_upper.BCPressure.Type = "FluxConst"
    run.Patch.y_upper.BCPressure.Cycle = "constant"
    run.Patch.y_upper.BCPressure.alltime.Value = 0.0

    run.Patch.z_upper.BCPressure.Type = "OverlandFlow"
    run.Patch.z_upper.BCPressure.Cycle = "constant"
    run.Patch.z_upper.BCPressure.alltime.Value = 0.0

    run.TopoSlopesX.Type = "Constant"
    run.TopoSlopesX.GeomNames = "domain"
    run.TopoSlopesX.Geom.domain.Value = -0.001

    run.TopoSlopesY.Type = "Constant"
    run.TopoSlopesY.GeomNames = "domain"
    run.TopoSlopesY.Geom.domain.Value = 0.001

    run.Mannings.Type = "Constant"
    run.Mannings.GeomNames = "domain"
    run.Mannings.Geom.domain.Value = 5.52e-6

    run.PhaseSources.water.Type = "Constant"
    run.PhaseSources.water.GeomNames = "domain"
    run.PhaseSources.water.Geom.domain.Value = 0.0

    run.KnownSolution = "NoKnownSolution"

    run.Solver = "Richards"
    run.Solver.MaxIter = 500

    run.Solver.Nonlinear.MaxIter = 15
    run.Solver.Nonlinear.ResidualTol = 1e-9
    run.Solver.Nonlinear.EtaChoice = "EtaConstant"
    run.Solver.Nonlinear.EtaValue = 0.01
    run.Solver.Nonlinear.UseJacobian = True
    run.Solver.Nonlinear.StepTol = 1e-20
    run.Solver.Nonlinear.Globalization = "LineSearch"
    run.Solver.Linear.KrylovDimension = 15
    run.Solver.Linear.MaxRestart = 2

    run.Solver.Linear.Preconditioner = "PFMG"
    run.Solver.PrintSubsurf = False
    run.Solver.Drop = 1e-20
    run.Solver.AbsTol = 1e-9

    run.Solver.LSM = "CLM"
    run.Solver.CLM.MetForcing = "1D"
    run.Solver.CLM.MetFileName = FORCING_FILE
    run.Solver.CLM.MetFilePath = "."
    run.Solver.CLM.RootZoneNZ = NLEVSOI

    run.Solver.WriteSiloCLM = False
    run.Solver.WriteSiloEvapTrans = False
    run.Solver.WriteSiloOverlandBCFlux = False
    run.Solver.PrintCLM = True

    run.Solver.CLM.Print1dOut = False
    run.Solver.BinaryOutDir = False
    run.Solver.WriteCLMBinary = False
    run.Solver.CLM.CLMDumpInterval = 1
    run.Solver.CLM.WriteLogs = False
    run.Solver.CLM.SingleFile = True

    run.Solver.CLM.IstepStart = 1

    run.ICPressure.Type = "HydroStaticPatch"
    run.ICPressure.GeomNames = "domain"
    run.Geom.domain.ICPressure.Value = -2.0
    run.Geom.domain.ICPressure.RefGeom = "domain"
    run.Geom.domain.ICPressure.RefPatch = "z_upper"

    return run


passed = True

# -----------------------------------------------------------------------------
# One ParFlow step per CLM step
# -----------------------------------------------------------------------------

hourly_dir = stage_inputs("clm_rst_dump_hourly")
hourly = build_run("clm_rst_dump_hourly")
hourly.TimingInfo.StopTime = 10
hourly.Solver.CLM.WriteLastRST = False
hourly.Solver.CLM.DailyRST = False
hourly.run(working_directory=hourly_dir)

# Default RSTDumpInterval=0 leaves the existing behavior alone
if not check_files(hourly_dir, range(1, 11)):
    passed = False

interval_dir = stage_inputs("clm_rst_dump_interval")
interval = build_run("clm_rst_dump_interval")
interval.TimingInfo.StopTime = 10
interval.Solver.CLM.RSTDumpInterval = 3
interval.Solver.CLM.WriteLastRST = True
interval.Solver.CLM.DailyRST = True
interval.run(working_directory=interval_dir)

if check_files(interval_dir, (3, 6, 9)):
    for hour in (3, 6, 9):
        if not check_clock(interval_dir, hour):
            passed = False
        with open(f"{interval_dir}/{rst_name(hour)}", "rb") as f1:
            with open(f"{hourly_dir}/{rst_name(hour)}", "rb") as f2:
                if f1.read() != f2.read():
                    print(f"FAILED: {rst_name(hour)} differs from the hourly run")
                    passed = False
else:
    passed = False

# -----------------------------------------------------------------------------
# Two ParFlow steps per CLM step
# -----------------------------------------------------------------------------


def build_reuse_run(run_name):
    run = build_run(run_name)
    run.TimeStep.Value = 0.5
    run.TimingInfo.DumpInterval = 1.0
    run.TimingInfo.StopTime = 6
    run.Solver.CLM.ReuseCount = 2
    run.Solver.CLM.RSTDumpInterval = 3
    return run


reuse_dir = stage_inputs("clm_rst_dump_reuse")
reuse = build_reuse_run("clm_rst_dump_reuse")
reuse.run(working_directory=reuse_dir)

warm_dir = stage_inputs("clm_rst_dump_warm")

if check_files(reuse_dir, (3, 6)):
    for hour in (3, 6):
        if not check_clock(reuse_dir, hour):
            passed = False

    set_restart_startcode(warm_dir)
    press_ic = "clm_rst_dump_reuse.out.press.00003.pfb"
    cp(f"{reuse_dir}/{rst_name(3)}", warm_dir)
    cp(f"{reuse_dir}/{press_ic}", warm_dir)

    warm = build_reuse_run("clm_rst_dump_warm")
    warm.TimingInfo.StartCount = 3
    warm.TimingInfo.StartTime = 3.0
    warm.Solver.CLM.IstepStart = 4
    warm.ICPressure.Type = "PFBFile"
    warm.Geom.domain.ICPressure.FileName = press_ic
    warm.dist(f"{warm_dir}/{press_ic}")
    warm.run(working_directory=warm_dir)

    for hour in range(4, 7):
        for field in ("press", "satur"):
            if not pf_test_file(
                f"{warm_dir}/clm_rst_dump_warm.out.{field}.{hour:05d}.pfb",
                f"{reuse_dir}/clm_rst_dump_reuse.out.{field}.{hour:05d}.pfb",
                f"Max difference in warm vs continuous {field}, hour {hour}",
            ):
                passed = False
else:
    passed = False

# -----------------------------------------------------------------------------

if passed:
    for dir_name in (hourly_dir, interval_dir, reuse_dir, warm_dir):
        rm(dir_name)
    print("clm_rst_dump_interval : PASSED")
else:
    print("clm_rst_dump_interval : FAILED")
    sys.exit(1)
