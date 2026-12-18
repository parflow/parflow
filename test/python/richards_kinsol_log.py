# -----------------------------------------------------------------------------
# Solver statistics in the KINSOL log when the initial guess is a solution
#
# A 20-cell column starts in hydrostatic equilibrium with the water table 0.5
# above the bottom and drains toward the bottom boundary, where the water
# table is at 0. After about 100 time steps the pressure of the previous step
# already satisfies the nonlinear residual tolerance, and KINSOL returns
# KINSOL_INITIAL_GUESS_OK without a Newton iteration or a linear solve.
#
# For every solve in <run_name>.out.kinsol.log the test checks that
# - a solve without Newton iterations reports no linear iterations,
#   preconditioner setups, preconditioner solves or linear convergence
#   failures, and one function evaluation (the check of the initial guess);
# - each value in the "Total" column is the previous total plus the value in
#   the "Iteration" column;
# - if the log has status lines ("---KINSOL_..."), every solve has one.
# It also compares the pressure with the reference output.
# -----------------------------------------------------------------------------

import sys
from parflow import Run
from parflow.tools.fs import mkdir, get_absolute_path
from parflow.tools.compare import pf_test_file

run_name = "richards_kinsol_log"
col = Run(run_name, __file__)

col.FileVersion = 4

col.Process.Topology.P = 1
col.Process.Topology.Q = 1
col.Process.Topology.R = 1

# -----------------------------------------------------------------------------
# Computational grid and geometry
# -----------------------------------------------------------------------------

col.ComputationalGrid.Lower.X = 0.0
col.ComputationalGrid.Lower.Y = 0.0
col.ComputationalGrid.Lower.Z = 0.0

col.ComputationalGrid.DX = 1.0
col.ComputationalGrid.DY = 1.0
col.ComputationalGrid.DZ = 0.1

col.ComputationalGrid.NX = 1
col.ComputationalGrid.NY = 1
col.ComputationalGrid.NZ = 20

col.GeomInput.Names = "domain_input"
col.GeomInput.domain_input.InputType = "Box"
col.GeomInput.domain_input.GeomName = "domain"

col.Geom.domain.Lower.X = 0.0
col.Geom.domain.Lower.Y = 0.0
col.Geom.domain.Lower.Z = 0.0

col.Geom.domain.Upper.X = 1.0
col.Geom.domain.Upper.Y = 1.0
col.Geom.domain.Upper.Z = 2.0

col.Geom.domain.Patches = "left right front back bottom top"

# -----------------------------------------------------------------------------
# Subsurface properties
# -----------------------------------------------------------------------------

col.Geom.Perm.Names = "domain"
col.Geom.domain.Perm.Type = "Constant"
col.Geom.domain.Perm.Value = 1.0

col.Perm.TensorType = "TensorByGeom"
col.Geom.Perm.TensorByGeom.Names = "domain"
col.Geom.domain.Perm.TensorValX = 1.0
col.Geom.domain.Perm.TensorValY = 1.0
col.Geom.domain.Perm.TensorValZ = 1.0

col.SpecificStorage.Type = "Constant"
col.SpecificStorage.GeomNames = "domain"
col.Geom.domain.SpecificStorage.Value = 1.0e-5

col.Geom.Porosity.GeomNames = "domain"
col.Geom.domain.Porosity.Type = "Constant"
col.Geom.domain.Porosity.Value = 0.4

col.Domain.GeomName = "domain"

col.Phase.RelPerm.Type = "VanGenuchten"
col.Phase.RelPerm.GeomNames = "domain"
col.Geom.domain.RelPerm.Alpha = 2.0
col.Geom.domain.RelPerm.N = 2.0

col.Phase.Saturation.Type = "VanGenuchten"
col.Phase.Saturation.GeomNames = "domain"
col.Geom.domain.Saturation.Alpha = 2.0
col.Geom.domain.Saturation.N = 2.0
col.Geom.domain.Saturation.SRes = 0.1
col.Geom.domain.Saturation.SSat = 1.0

# -----------------------------------------------------------------------------
# Phases, contaminants, gravity
# -----------------------------------------------------------------------------

col.Phase.Names = "water"
col.Phase.water.Density.Type = "Constant"
col.Phase.water.Density.Value = 1.0
col.Phase.water.Viscosity.Type = "Constant"
col.Phase.water.Viscosity.Value = 1.0

col.Contaminants.Names = ""
col.Geom.Retardation.GeomNames = ""

col.Gravity = 1.0

col.PhaseSources.water.Type = "Constant"
col.PhaseSources.water.GeomNames = "domain"
col.PhaseSources.water.Geom.domain.Value = 0.0

col.KnownSolution = "NoKnownSolution"

col.Wells.Names = ""

# -----------------------------------------------------------------------------
# Timing: 200 steps of 1.0, pressure written every 100 steps
# -----------------------------------------------------------------------------

col.TimingInfo.BaseUnit = 1.0
col.TimingInfo.StartCount = 0
col.TimingInfo.StartTime = 0.0
col.TimingInfo.StopTime = 200.0
col.TimingInfo.DumpInterval = 100.0

col.TimeStep.Type = "Constant"
col.TimeStep.Value = 1.0

col.Cycle.Names = "constant"
col.Cycle.constant.Names = "alltime"
col.Cycle.constant.alltime.Length = 1
col.Cycle.constant.Repeat = -1

# -----------------------------------------------------------------------------
# Boundary and initial conditions: no flow except at the bottom, where the
# water table is held at the bottom; initial water table 0.5 above the bottom
# -----------------------------------------------------------------------------

col.BCPressure.PatchNames = "left right front back bottom top"

col.Patch.left.BCPressure.Type = "FluxConst"
col.Patch.left.BCPressure.Cycle = "constant"
col.Patch.left.BCPressure.alltime.Value = 0.0

col.Patch.right.BCPressure.Type = "FluxConst"
col.Patch.right.BCPressure.Cycle = "constant"
col.Patch.right.BCPressure.alltime.Value = 0.0

col.Patch.front.BCPressure.Type = "FluxConst"
col.Patch.front.BCPressure.Cycle = "constant"
col.Patch.front.BCPressure.alltime.Value = 0.0

col.Patch.back.BCPressure.Type = "FluxConst"
col.Patch.back.BCPressure.Cycle = "constant"
col.Patch.back.BCPressure.alltime.Value = 0.0

col.Patch.top.BCPressure.Type = "FluxConst"
col.Patch.top.BCPressure.Cycle = "constant"
col.Patch.top.BCPressure.alltime.Value = 0.0

col.Patch.bottom.BCPressure.Type = "DirEquilRefPatch"
col.Patch.bottom.BCPressure.Cycle = "constant"
col.Patch.bottom.BCPressure.RefGeom = "domain"
col.Patch.bottom.BCPressure.RefPatch = "bottom"
col.Patch.bottom.BCPressure.alltime.Value = 0.0

col.ICPressure.Type = "HydroStaticPatch"
col.ICPressure.GeomNames = "domain"
col.Geom.domain.ICPressure.Value = 0.5
col.Geom.domain.ICPressure.RefGeom = "domain"
col.Geom.domain.ICPressure.RefPatch = "bottom"

col.TopoSlopesX.Type = "Constant"
col.TopoSlopesX.GeomNames = "domain"
col.TopoSlopesX.Geom.domain.Value = 0.0

col.TopoSlopesY.Type = "Constant"
col.TopoSlopesY.GeomNames = "domain"
col.TopoSlopesY.Geom.domain.Value = 0.0

col.Mannings.Type = "Constant"
col.Mannings.GeomNames = "domain"
col.Mannings.Geom.domain.Value = 0.0

# -----------------------------------------------------------------------------
# Solver
# -----------------------------------------------------------------------------

col.Solver = "Richards"
col.Solver.MaxIter = 100000

col.Solver.Nonlinear.MaxIter = 20
col.Solver.Nonlinear.ResidualTol = 1e-5
col.Solver.Nonlinear.EtaChoice = "EtaConstant"
col.Solver.Nonlinear.EtaValue = 1e-3
col.Solver.Nonlinear.UseJacobian = True

col.Solver.Linear.KrylovDimension = 10
col.Solver.Linear.Preconditioner = "PFMG"

col.Solver.PrintSubsurfData = False
col.Solver.PrintPressure = True
col.Solver.PrintSaturation = False
col.Solver.PrintMask = False

# -----------------------------------------------------------------------------
# Run and check
# -----------------------------------------------------------------------------

new_output_dir_name = get_absolute_path("test_output/richards_kinsol_log")
correct_output_dir_name = get_absolute_path("../correct_output")
mkdir(new_output_dir_name)
col.run(working_directory=new_output_dir_name)

passed = True

for i in [1, 2]:
    timestep = str(i).rjust(5, "0")
    filename = f"/{run_name}.out.press.{timestep}.pfb"
    if not pf_test_file(
        new_output_dir_name + filename,
        correct_output_dir_name + filename,
        f"Max difference in Pressure for timestep {timestep}",
    ):
        passed = False

fields = [
    "Nonlin. Its.",
    "Lin. Its.",
    "Func. Evals.",
    "PC Evals.",
    "PC Solves",
    "Lin. Conv. Fails",
    "Beta Cond. Fails",
    "Backtracks",
]
no_linear_work = ["Lin. Its.", "PC Evals.", "PC Solves", "Lin. Conv. Fails"]

with open(f"{new_output_dir_name}/{run_name}.out.kinsol.log") as log_file:
    solves = log_file.read().split("KINSOL starting step for time")[1:]

has_status_lines = any("---KINSOL_" in solve for solve in solves)
previous_total = dict.fromkeys(fields, 0)
solves_without_iterations = 0

for number, solve in enumerate(solves, start=1):
    iteration = {}
    total = {}
    for line in solve.splitlines():
        name, colon, values = line.partition(":")
        if colon and name.strip() in fields:
            iteration[name.strip()], total[name.strip()] = map(int, values.split())

    if len(iteration) != len(fields):
        print(f"Solve {number}: statistics table is incomplete")
        passed = False
        continue

    for field in fields:
        if total[field] != previous_total[field] + iteration[field]:
            print(
                f"Solve {number}: {field} total {total[field]} is not "
                f"{previous_total[field]} + {iteration[field]}"
            )
            passed = False
        previous_total[field] = total[field]

    if iteration["Nonlin. Its."] == 0:
        solves_without_iterations += 1
        for field in no_linear_work:
            if iteration[field] != 0:
                print(
                    f"Solve {number}: no nonlinear iteration, but {field} "
                    f"is {iteration[field]}"
                )
                passed = False
        if iteration["Func. Evals."] != 1:
            print(
                f"Solve {number}: no nonlinear iteration, but Func. Evals. "
                f"is {iteration['Func. Evals.']} instead of 1"
            )
            passed = False

    if has_status_lines and "---KINSOL_" not in solve:
        print(f"Solve {number}: no status line")
        passed = False

if not 0 < solves_without_iterations < len(solves):
    print(
        f"Expected solves with and without nonlinear iterations, found "
        f"{solves_without_iterations} of {len(solves)} without"
    )
    passed = False

if passed:
    print(f"{run_name} : PASSED")
else:
    print(f"{run_name} : FAILED")
    sys.exit(1)
