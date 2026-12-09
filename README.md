# oniomtools

Toolkits for ONIOM calculations with Gaussian 16.

## Installation

[uv](https://docs.astral.sh/uv) is recommended to install and develop the package. See the instructions of uv: <https://docs.astral.sh/uv/getting-started/installation/>

```bash
# For macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, install the package with uv:

```bash
git clone git@github.com:cddlab/oniomtools.git
cd oniomtools
uv sync
```

> [!NOTE]
> `cpptraj` command of Ambertools is required. Ambertools can be installed via conda or Homebrew.
>
> ```bash
> # via conda
> conda install conda-forge::ambertools
> # via homebrew (macOS)
> brew install brewsci/bio/ambertools
> ```

## Commands

All tools are provided as subcommands of the unified `oniomtools` command:

```bash
oniomtools <subcommand> [options]
```

| Subcommand | Description |
| ----------- | ------------- |
| `pdb2oniom` | Generate a Gaussian ONIOM input (`.gjf`) from AMBER topology files |
| `atomfit` | Superpose trajectory frames (Kabsch) and write an XYZ trajectory |
| `transgeom` | Transfer geometry changes from a partial gjf to the full gjf |
| `monitor` | Summary/monitor tool for Gaussian ONIOM log files (energies, dipole, opt path) |
| `extractcoords` | Write a gjf from a template with coordinates taken from a log optimization step |
| `writepdb` | Write a PDB from a template with coordinates taken from log optimization step(s) |
| `gtable` | Tabulate final ONIOM energies across multiple Gaussian log files |

Run `oniomtools <subcommand> --help` for command-specific options.

## pdb2oniom

Generates a Gaussian ONIOM (QM/MM) input file (`.gjf`) from AMBER topology (`.parm7`) / coordinate (`.rst7`) files, or from a PDB file. Force-field parameters (bonds, angles, dihedrals, van der Waals) are read automatically from the AMBER topology and embedded in the gjf.

This is an alternative implementation of the Perl `pdb2oniom` from the [TAO package](http://schlegelgroup.wayne.edu/Software/oniomtoolTAO/TAOtutorial.html). The feature to import force-field parameters from a parm7 file is inspired by the `topcrd2mmcom` command of the [CATs package](https://github.com/kulhanek/cats).

### Features

- Generates a Gaussian ONIOM input file from AMBER topology (`.parm7`) and coordinates (`.rst7`).
- Writes force-field parameters into the output gjf automatically.
- Automatically removes water molecules beyond a given distance from the core region (`-s`).
- If a PDB file is given directly (`-i`), `tleap` is run internally to generate parm7/rst7 automatically.

### Example

`[...]` indicates optional arguments.

```bash
$ oniomtools pdb2oniom -p init.parm7 -r init.rst7 --resid corelist.txt \
  -n 7.0 [-o newinput.gjf -s 5.0 --cpptraj_binary_path /path/to/cpptraj]
```

Format of the core-residue list file given to `--resid` (`[ResidueName] "ResidueID"`):

```shell
[ALA] "1"
[HID] "288"
```

### Arguments

#### Input specification (one of the two is required)

Specify either the pair `-p/--parmfile` and `-r/--rst7file`, or `-i/--pdbfile` (mutually exclusive).

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-p`, `--parmfile` | △ | none | Path to the input parm7 topology file. Required unless `-i` is used. |
| `-r`, `--rst7file` | △ | none | Path to the input rst7 coordinate file. Must be consistent with the parm7. Required unless `-i` is used. |
| `-i`, `--pdbfile` | △ | none | Path to the input PDB file. If given, `tleap` generates `leap.parm7`/`leap.rst7` automatically. Mutually exclusive with `-p`/`-r`. |

#### Core / movable region settings

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `--resid` | ✔ | — | Residue-list file for the core region (QM/High layer). The distance from these residues determines the optimization flags. See the format above. |
| `-n`, `--near` | | `999.0` | Any residue having at least one atom within this distance (Å) of any core-residue atom becomes movable (flag `0`) during optimization. Others are frozen (flag `-1`). |
| `-s`, `--shell` | | `5.0` | Removes water molecules farther than this distance (Å) from the protein. |
| `--ambermask` | | none | Amber mask string selecting residues to keep. Default keeps all residues. |

#### Output / route section

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-o`, `--outputfile` | | `newinput.gjf` | Output gjf file name. |
| `--config_path` | | `params/config.yaml` in the package | Path to the config.yaml defining the Gaussian route section. Replaceable. |
| `--improper` | | `False` | Whether to include improper torsions in the output gjf (flag). |

#### Additional core-structure output

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `--pdbcore` | | `False` | If set, also outputs a core gjf with the region farther than `-n` + `--core_distance` Å from the core region removed (flag). Example: with `-n 8.0 --pdbcore --core_distance 10.0`, the region more than 18 Å from the core is removed. |
| `--core_distance` | | `10.0` | Value (Å) added to `-n` to define the removal distance when `--pdbcore` is set. |

#### External tools / PDB input helpers (when using `-i`)

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `--cpptraj_binary_path` | | searched in PATH | Path to the `cpptraj` binary. |
| `--tleap_binary_path` | | searched in PATH | Path to the `tleap` binary (when using `-i`). |
| `--frcmod` | | none | frcmod parameter file(s) for `tleap` (multiple allowed, space-separated). |
| `--prep` | | none | AMBER prep file(s) for `tleap` (multiple allowed, space-separated). |

#### Others

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-d`, `--debug` | | off | Print verbose debug logs. |
| `--keep_tmp` | | `False` | Keep the temporary resinfo file (`/tmp/residue_mapping_tmp_*.txt`) for debugging. |

### Output files

- `newinput.gjf`: Gaussian input file for the ONIOM calculation (includes force-field parameters).
- `newinput.gjf.onb`: A backup file without the force-field parameters. Used by `transgeom` for residue-information matching.

> [!NOTE]
> After output, adjust the charges and multiplicities of the High layer for your calculation. GaussView 6 is recommended for adjusting the QM regions and link atoms.

## monitor

Parses a Gaussian ONIOM log file and displays a summary of the ONIOM extrapolated energy, per-layer components, dipole moment, and geometry-optimization path. This is a port of the Perl `oniomlog` from the TAO package (implemented in `digest()` of `ESPT::Oniom.pm`). Both 2-layer and 3-layer ONIOM are supported.

```bash
# Show the energy summary only
$ oniomtools monitor -i job.log
# Also show the optimization-path table and the dipole moment
$ oniomtools monitor -o -d -i job.log
```

### monitor arguments

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-i`, `--inputlog` | ✔ | — | Path to the Gaussian ONIOM log file to parse. |
| `-o`, `--opt` | | off | Flag. If set, prints a table of the energy change of all optimization steps (relative to the final structure, kcal/mol). |
| `-d`, `--dipole` | | off | Flag. If set, prints the ONIOM dipole moment (X, Y, Z, total). This is an **option unique to this version, not present in the Perl version**, and is shown only when set. |

### monitor output

- Always: banner, log file name, ONIOM extrapolated energy and per-layer components (Hartree).
- With `-d`: dipole moment.
- With `-o`: a table of the relative energy of each optimization step (the final step is `0.000000`).
- If no Normal termination line is found, an additional warning that the calculation did not terminate normally is shown.

## extractcoords

Extracts the coordinates of a specified step from a geometry-optimization log (`-i`) and replaces only the $x, y, z$ of the coordinate section of a template gjf (`-t`), writing a new gjf (`-o`). Everything other than the coordinates (route section, charge/multiplicity, atom species/atom type/charge, freeze flags, ONIOM layer H/M/L, link atoms, connectivity, force-field parameters) is preserved verbatim.

```bash
# Python version (oniomtools)
oniomtools extractcoords -t template.gjf -i job.log -n 0 -o out.gjf
```

### extractcoords examples

```bash
# Write the final converged structure (the last step)
$ oniomtools extractcoords -t template.gjf -i job.log -n 0 -o out_final.gjf
# Write the 3rd optimization step
$ oniomtools extractcoords -t template.gjf -i job.log -n 3 -o out_step3.gjf
```

### extractcoords arguments

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-t`, `--template` | ✔ | — | Template ONIOM gjf file. Its coordinate section is the replacement target. |
| `-i`, `--inputlog` | ✔ | — | Gaussian log file to read the optimized coordinates from. |
| `-n`, `--number` | | `0` | Number of the structure to write, in order of appearance of the orientation blocks (`Input`/`Standard`/`Z-Matrix orientation`) in the log (**1-based**). `0` selects the last block (= the final converged structure). |
| `-o`, `--output` | ✔ | — | Path to the output gjf file. |
| `-d`, `--debug` | | off | Flag. If set, prints Perl-equivalent debug information (log/template/output file names, selected structure, atom count, total number of structures). |

> [!NOTE]
> If the template atom count does not match the atom count of the selected log step, an error is raised. An element-symbol mismatch produces a warning but processing continues.

## transgeom

Transfers geometry changes from a partial-system gjf to the full-system gjf. The intended workflow is: create the full- and partial-system (core region only) gjf/onb files with `pdb2oniom`, optimize only the partial system with Gaussian, then reflect its coordinate changes back into the full-system gjf for the next calculation.

Using the residue information contained in the `.onb` files (output of `pdb2oniom`), it matches the atoms of the partial and full systems and updates only the atoms whose coordinates changed in the partial system.

### transgeom example

```bash
$ oniomtools transgeom \
    -pg part_opt.gjf   -po part.gjf.onb \
    -fg full.gjf       -fo full.gjf.onb \
    -o  full_updated.gjf
```

### transgeom arguments

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-pg`, `--partgjf` | ✔ | — | Partial-system gjf file (contains the updated coordinates; typically the gjf after optimizing the partial system). |
| `-po`, `--partonb` | ✔ | — | Partial-system onb file (contains the original coordinates and residue information). |
| `-fg`, `--fullgjf` | ✔ | — | Full-system gjf file to be updated. |
| `-fo`, `--fullonb` | ✔ | — | Full-system onb file (residue information for atom matching). |
| `-o`, `--output` | ✔ | — | Path to the output gjf file. |
| `--tol` | | `1e-8` | Tolerance for detecting coordinate changes. Only atoms whose coordinates changed by more than this value in the partial system are transferred to the full system. |

## writepdb

Replaces the coordinates of a PDB template (`-t`) with the coordinates of one or more optimization steps from a Gaussian ONIOM log (`-i`), and writes a new PDB (`-o`). Only the X/Y/Z coordinate columns (PDB columns 31–54) of each `ATOM`/`HETATM` record are updated; every other field (atom name, residue, chain, occupancy, B-factor, element) and every non-coordinate line (`TER`, `END`, etc.) is preserved verbatim. Coordinates are rounded to 3 decimals (fixed-width `%8.3f`). This is a port of the Perl `oniom2pdb` (`ESPT::ONIOMtoPDB`), extended with a range option for multi-model output.

The step to extract is given by `-n`:

- `N` (1-based) — that optimization step.
- `0` — the last step (final converged structure).
- `A-B` — steps A through B, written as a **multi-model PDB** (one `MODEL`/`ENDMDL` block per step).
- *omitted* — **all** steps `1..N` in the log (N is counted automatically), written as a multi-model PDB.

`-m`/`--omit` drops specific steps from the selection: a comma-separated list of 1-based step numbers (e.g. `-m 7,17`). Each omitted number must exist within the selected steps, otherwise an error is raised before the log is scanned. The remaining steps keep sequential `MODEL` serials starting from 1.

Adding `-r`/`--reverse` writes the selected steps in reverse order (e.g. `-n 1-3 -r` writes step 3, then 2, then 1). The `MODEL` serials still count up from 1; only the coordinates are reversed.

```bash
# Single structure (last step)
$ oniomtools writepdb -i job.log -t template.pdb -o out.pdb -n 0
# All steps as a multi-model PDB (default when -n is omitted)
$ oniomtools writepdb -i job.log -t template.pdb -o traj.pdb
# A range of steps as a multi-model PDB
$ oniomtools writepdb -i job.log -t template.pdb -o traj.pdb -n 1-3
# A range with steps 7 and 17 omitted
$ oniomtools writepdb -i job.log -t template.pdb -o traj.pdb -n 1-33 -m 7,17
# Same range in reverse order (step 3, 2, 1)
$ oniomtools writepdb -i job.log -t template.pdb -o traj.pdb -n 1-3 -r
```

### writepdb arguments

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-i`, `--inputlog` | ✔ | — | Gaussian log file to read the optimized coordinates from. |
| `-t`, `--template` | ✔ | — | Template PDB whose `ATOM`/`HETATM` coordinates will be updated. Must use standard fixed-column PDB format (X/Y/Z in columns 31–54). |
| `-o`, `--output` | ✔ | — | Path to the output PDB file. |
| `-n`, `--number` | | all steps | Step to extract: `N` (1-based), `0` (last), or `A-B` for a range (multi-model PDB). If omitted, all steps `1..N` in the log are written. |
| `-m`, `--omit` | | — | Comma-separated 1-based step numbers to omit (e.g. `7,17`). Each must exist within the selected steps, otherwise an error is raised before the log is scanned. |
| `-r`, `--reverse` | | off | Flag. If set, writes the selected steps in reverse order (e.g. `-n 1-3 -r` → step 3, 2, 1). `MODEL` serials still count up from 1. |
| `-d`, `--debug` | | off | Flag. If set, prints debug information (log/template/output file names, template atom count, total number of structures). |

> [!NOTE]
> The number of `ATOM`/`HETATM` records in the template must match the atom count of each selected log step; otherwise an error is raised. An element-symbol mismatch (template element column vs log atomic number) produces a warning but processing continues. The coordinate **values** match the Perl tool; the fixed-column output keeps them aligned.

## gtable

Tabulate the **final optimized energies** of several Gaussian ONIOM log files
side by side, so key structures along a reaction (reactant / TS / intermediate /
product …) can be compared at a glance. A port of the Perl `gaussiantable` tool
with added Markdown-table, JSON, and SVG figure output.

```
oniomtools gtable -i reac.log ts1.log int1.log prod.log -o gtable_output.txt
```

For each file the final-step energies are extracted (same method as
`oniomtools monitor`) and printed as two Markdown tables: absolute values in
Hartree, and values relative to the first file in kcal/mol (per column).

### gtable examples

```console
# Space-separated inputs, default output file (gtable_output.txt)
$ oniomtools gtable -i reac.log ts1.log prod.log

# Read the file list from a text file (one path per line)
$ oniomtools gtable -f gtable.in -o gtable_output.txt

# JSON output
$ oniomtools gtable -i reac.log ts1.log --json -o result.json

# Also draw an SVG energy-level figure (written next to -o, as result.svg)
$ oniomtools gtable -i reac.log ts1.log prod.log --figure -t "vusrf pathway" -o result.txt
```

### gtable arguments

| Argument | Required | Default | Description |
| ------ | ------ | ----------- | ------ |
| `-i`, `--input` | one of `-i`/`-f` | — | Gaussian ONIOM output file(s), space-separated. Mutually exclusive with `-f`. |
| `-f`, `--inputfile` | one of `-i`/`-f` | — | Text file listing Gaussian output paths, one per line (blank lines and `#` comments ignored). Mutually exclusive with `-i`. |
| `-o`, `--output` | | `gtable_output.txt` | Output file path. |
| `--json` | | off | Flag. Write the results as JSON instead of the text tables. |
| `-t`, `--title` | | `Energy Comparison` | Title for the `--figure` graph. |
| `--figure` | | off | Flag. Also write an SVG energy-comparison figure (relative ONIOM total energy per file), next to `--output` with a `.svg` extension. |

> [!NOTE]
> Two-layer ONIOM only. A file with no ONIOM energy, or a three-layer ONIOM
> calculation, raises an error (the column set — Model High/Low, Real Low,
> Real-Model Low — assumes a two-layer calculation). Energy **values** match the
> Perl `gaussiantable` output (6 decimals).
