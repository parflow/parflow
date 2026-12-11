---
name: parflow-tcl-to-python
description: Convert a ParFlow TCL runscript (pfset, pfrun, pfdist) into a Python PFTools Run script. Use when the user asks to convert a .tcl ParFlow input, migrate from TCL to Python, or translate pfset keys to run.Key assignments.
---

# Convert ParFlow TCL runscripts to Python

Translate a ParFlow TCL runscript into a Python PFTools script. Preserve comments and section headers. Do not invent keys.

**Default: preserve behavior.** The Python script must configure the same simulation, execute the same ParFlow commands in the same order, and produce the same output files as the TCL original. Do not simplify, reorder, merge or drop anything unless the user explicitly approves it (see below).

## Conversion modes

**Faithful translation (default).** Translate the TCL statement by statement. Every `pfset`, `pfdist`, `pfrun`, `pfundist`, file operation and test or comparison step in the TCL has a counterpart in the Python, in the same order.

**Standalone example (only when the user explicitly asks for it).** A simplified script intended for documentation or teaching. Simplifications such as dropping the test harness are allowed in this mode only. Say clearly at the top of the response that the result is a simplified example and not a faithful translation.

### Changes that need explicit user approval

Do not make any of these on your own. Ask first, and apply a change only after the user agrees to it:

- Changing any key or value, including `Process.Topology.P/Q/R` or run names
- Adding, removing, merging, splitting or reordering `pfrun`, `pfdist`, `pfundist` or `pfwritedb` calls
- Omitting or relocating post-processing or output handling (for example `pfundist`, file copies, or anything after `pfrun`)
- Removing the test harness, comparison code or PASS/FAIL reporting
- Renaming output files or run names

### Report every change that is not a direct translation

End every conversion with a section titled **Changes from the TCL original**. For each place where the Python is not a direct translation, give the TCL line, the Python line and the reason. Examples: a variable renamed to be a valid Python identifier, a TCL line continuation joined into one string, a Python-only import that was added. If there are no such changes, write "None; all statements translated directly."

## Output skeleton

```python
from parflow import Run
from parflow.tools.fs import mkdir, cp, chdir, get_absolute_path  # only those the TCL needs

run_name = "<runname>"
<run> = Run(run_name, __file__)

# converted keys ...

<run>.run()  # at the position(s) where the TCL calls pfrun
```

### Run name and Python identifier

- The `Run` name is the string the TCL uses for the run: the name passed to `pfrun` / `pfwritedb` or stored in `runname`. Use that exact string so that database and output file names match the TCL run. Only if the TCL has no run name, use the TCL file stem as the string.
- The Python variable name is separate from the run name. Do **not** use the TCL file name as a Python identifier. Names such as `my-test.tcl` or `1d_test.tcl` are not valid identifiers.
  - Replace characters that are invalid in identifiers (such as `-` or `.`) with `_`.
  - If the result starts with a digit or is a Python keyword, prefix it with `run_`.
  - Keep the original string for `Run(...)`; only the variable name changes. List the rename under **Changes from the TCL original**.

Replace this TCL preamble:

```tcl
lappend auto_path $env(PARFLOW_DIR)/bin
package require parflow
namespace import Parflow::*
```

with the `from parflow import Run` / `Run(...)` block above. Do not emit those TCL lines as comments unless the user asked to keep them.

## `pfset` → Python assignment

```
pfset Key.Path.Token   value
```

becomes

```
<run>.Key.Path.Token = <python_value>
```

### Values

| TCL value | Python value |
| --- | --- |
| number (`18`, `1.0`, `1e-9`) | number (`18`, `1.0`, `1e-9`) |
| unquoted word (`Richards`, `Box`) | string (`"Richards"`, `"Box"`) |
| quoted string (`"left right"`) | string (`"left right"`) |
| `True` / `False` | boolean `True` / `False` (not strings) |
| `$varname` | Python name `varname` (define the variable first) |
| `[lindex $argv N]` | see "Command-line arguments" below |

Join TCL line continuations (`\`) into one Python string or parenthesized assignment. Do not leave a backslash-continued string that is invalid Python.

### Command-line arguments

Do not replace `[lindex $argv N]` with a fixed value such as `1`. That changes the process decomposition and the way arguments are handled.

- For `Process.Topology.P/Q/R`: set the key to the value the TCL uses when no argument is given (the `lindex` default, or the literal). PFTools `Run` already accepts `-p`, `-q` and `-r` on the command line and overrides the script values, which matches passing the topology to the TCL script.
- For any other `$argv` use: keep it as an explicit `argparse` argument (or `sys.argv` access) with the same position, type and default as the TCL.
- If the TCL has no default and fails without the argument, keep that requirement. Do not invent a default.

### Tokens that are not valid Python identifiers

Do **not** rewrite hyphens to underscores. Hyphens in patch or geometry names must stay identical to the TCL database tokens (and to `Geom.*.Patches` / `BCPressure.PatchNames`).

Use bracket notation for any token that is not a valid Python identifier (hyphens, leading digits):

```python
<run>.Patch["x-lower"].BCPressure.Type = "FluxConst"
<run>.Patch["z-upper"].BCPressure.Type = "OverlandFlow"
```

Integer tokens (for example `Cell.0.dzScale.Value` or `Patch.z-upper.BCPressure.0.Value`) use a leading underscore, which is the PFTools prefix:

```python
<run>.Cell._0.dzScale.Value = 1.0
<run>.Patch["z-upper"].BCPressure._0.Value = rec_flux
```

User-defined names listed in `GeomInput.Names`, `Cycle.Names`, `Phase.Names`, `Wells.Names`, and similar keys must be assigned **before** they are used as tokens later in the script.

## TCL ParFlow commands

Keep each command at the same position relative to the other commands as in the TCL.

| TCL | Python |
| --- | --- |
| `pfrun $runname` / `pfrun name` | `<run>.run()` at the same position |
| `pfwritedb $runname` | `<run>.write()` at the same position (`run()` also writes the database, but keep the explicit call if the TCL has it) |
| `pfdist file.pfb` | `<run>.dist("file.pfb")` |
| `pfdist -nz N file.pfb` | `<run>.dist("file.pfb", NZ=N)` |
| `pfundist name` | `<run>.undist()` at the same position, or `<run>.run(undist=True)` when it immediately follows the matching `pfrun` |
| `pfget Key.Path` | `<run>.Key.Path` |
| `file mkdir dir` | `mkdir("dir")` from `parflow.tools.fs` |
| `file copy -force src dest` | `cp("src", "dest")` from `parflow.tools.fs` |
| `cd dir` | `chdir("dir")` from `parflow.tools.fs` |
| `puts "..."` | `print("...")` |
| `set name value` | `name = value` (same value rules as `pfset`) |
| `expr {..}` | Python arithmetic |
| `format` / `foreach` | f-strings / `for` loops |

`$env(PARFLOW_DIR)` and similar environment paths can stay as `"$PARFLOW_DIR/..."` strings passed to `parflow.tools.fs` helpers, which expand them.

Place `dist()` calls after the `Process.Topology` keys are set, and before the `pfrun` they precede in the TCL.

### Execution order and multiple runs

- Do not move a `pfrun` to the end of the script, and do not add a `.run()` that the TCL does not have. Each `pfrun` becomes one `.run()` call at the same position, and statements that come after it in the TCL (post-processing, `pfundist`, copies, comparisons) stay after it.
- If the TCL calls `pfrun` more than once, for example after changing keys between runs, keep each run with the keys that were set when it executed. Use a separate `Run` object per configuration, or `<run>.clone("new_name")` when the TCL reuses a configuration with a few changes, so that no key from a later run leaks into an earlier one.
- Note that `Run.run()` exits the script with status 1 if validation or the ParFlow execution fails, so later statements do not execute after a failed run. If the TCL continues after a failed `pfrun`, report this under **Changes from the TCL original**.

## Test harness and comparison code

The default is to **keep** it. It is the check that detects an incorrect conversion.

| TCL | Python |
| --- | --- |
| `source pftest.tcl` | nothing to import in Python; the helpers come from `parflow.tools.compare` |
| `pftestFile file "message"` | `pf_test_file(file, correct_file, "message")` from `parflow.tools.compare` |
| `pftestFile file "message" sig_digits` | `pf_test_file(file, correct_file, "message", sig_digits)` |
| `pftestFileWithAbs file "message" abs_value` | `pf_test_file_with_abs(file, correct_file, "message", abs_value)` |
| `correct_output` references and symlinks | keep the same `correct_output` paths |
| PASS/FAIL printing | keep as `print(...)` |

Remove any of this only if the user explicitly asks for a standalone example. If so, say so under **Changes from the TCL original**.

Leave unused or solver-incompatible keys as they appear in the TCL (do not delete them unless the user approves). If a key is invalid Python after conversion, fix the syntax; do not drop the key.

## Side-by-side key reference

TCL `pfset` and Python `run.Key =` forms for every ParFlow key are documented together in the ParFlow User Manual chapter **ParFlow Input Keys**. Use that chapter when a token or value is ambiguous.

## Minimal example

TCL:

```tcl
lappend auto_path $env(PARFLOW_DIR)/bin
package require parflow
namespace import Parflow::*

pfset FileVersion 4
pfset Process.Topology.P 1
pfset GeomInput.Names "domain_input"
pfset GeomInput.domain_input.InputType Box
pfset Geom.domain.Patches "x-lower x-upper z-upper"
pfset Patch.z-upper.BCPressure.Type OverlandFlow
pfdist -nz 1 slopes.pfb
pfrun default_richards
pfundist default_richards
```

Python:

```python
from parflow import Run

default_richards = Run("default_richards", __file__)

default_richards.FileVersion = 4
default_richards.Process.Topology.P = 1
default_richards.GeomInput.Names = "domain_input"
default_richards.GeomInput.domain_input.InputType = "Box"
default_richards.Geom.domain.Patches = "x-lower x-upper z-upper"
default_richards.Patch["z-upper"].BCPressure.Type = "OverlandFlow"
default_richards.dist("slopes.pfb", NZ=1)
default_richards.run(undist=True)
```

Changes from the TCL original: none. `pfrun` followed by `pfundist` is expressed as `run(undist=True)`.

## Validate the converted script against the TCL original

Successful execution does not show that the conversion is correct. Always do the following, and report which steps you ran and what you found. If you cannot run a step, say so explicitly; do not claim equivalence.

1. Review the Python against the TCL line by line. Every `pfset`, `pfdist`, `pfrun`, `pfundist` and file operation in the TCL must have a counterpart, in the same order.
2. Run the TCL script and the Python script in separate, clean working directories, with the same topology (`-p`, `-q`, `-r`) and the same arguments.
3. Compare the databases. The Python script writes `<runname>.pfidb`. Use `--dry-run` to write it without executing ParFlow, and `--write-yaml` to also get a YAML copy that is easy to diff. Every key must match the TCL run's database, apart from the items listed under **Changes from the TCL original**.
4. Compare the output files (`.pfb`, `.silo`, `.out.txt` and others). The same set of files must be produced. Compare values using `pf_test_file` or a similar check with an appropriate tolerance.
5. If the original TCL has a test harness, the converted script must pass it with the same `correct_output` references.

## Checklist before finishing

- [ ] Mode is stated: faithful translation (default) or standalone example (only if the user asked)
- [ ] Script instantiates `Run(name, __file__)` with the run name used by the TCL
- [ ] Python variable name is a valid identifier and is not derived by reusing an invalid TCL file name
- [ ] Every `pfset` became an assignment; values have the correct Python type
- [ ] `Process.Topology.*` and `$argv` handling are preserved, with no hard-coded default
- [ ] Hyphenated tokens use `["token"]`; integer tokens use `_N`
- [ ] `Names` keys appear before those names are used as tokens
- [ ] Each `pfrun` has one `.run()` at the same position; post-processing stays after it
- [ ] `pfdist` became `.dist()`; `pfundist` is preserved; file copies use `parflow.tools.fs`
- [ ] Test harness and comparison code are preserved unless the user asked to remove them
- [ ] A **Changes from the TCL original** section is present (or states there are none)
- [ ] Validation steps were run and reported, or explicitly marked as not run
