import importlib.metadata as importlib_metadata
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import textwrap
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from dataclasses import dataclass
from typing import Any, Literal

import loguru
import parmed as pmd
import yaml
from loguru import logger
from parmed.amber import AmberParm
from scipy import spatial

from oniomtools import __version__
from oniomtools.constants.atom_types import QM_RESIDUE_SIDECHAIN_ATOMS
from oniomtools.log import log_setup
from oniomtools.utils import add_version_option, int_id_to_str_id


def load_route_from_yaml(yaml_path: str, wrap_width: int = 80) -> str:
    """Load route section from YAML config file and format it as Gaussian route line.

    Args:
        yaml_path: path to the YAML config file
        wrap_width: maximum line length before folding

    Returns:
        Formatted route string for Gaussian input file

    Example:
        Given YAML:
            - route:
              - p
              - opt:
                - quadmac
                - calcfc
                - maxstep: 5
              - oniom:
                - m062x/6-31g(d,p)
                - amber: softonly

        Returns:
            "#p opt=(quadmac,calcfc,maxstep=5) oniom(m062x/6-31g(d,p):amber=softonly) ..."
    """
    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    if not config or not isinstance(config, list):
        raise ValueError(f"Invalid YAML format in {yaml_path}")

    # Find the route section
    route_data = None
    for item in config:
        if isinstance(item, dict) and "route" in item:
            route_data = item["route"]
            break

    if route_data is None:
        raise ValueError(f"No 'route' section found in {yaml_path}")

    route_parts = []
    for element in route_data:
        route_parts.append(_format_route_element(element))

    # First element is typically the route type.
    # so we prepend it with #
    if route_parts:
        route_parts[0] = "#" + route_parts[0]

    return textwrap.fill(" ".join(route_parts), width=wrap_width)


def _format_route_element(element: str | dict | list) -> str:
    """Format a single route element from YAML to Gaussian format.

    Args:
        element: A route element which can be a string, dict, or nested structure

    Returns:
        Formatted string for the route element
    """
    if isinstance(element, str):
        return textwrap.fill(element)

    if isinstance(element, dict):
        parts = []
        for key, value in element.items():
            if value is True:
                # nosymm: true -> nosymm
                parts.append(key)
            elif isinstance(value, list):
                # opt: [quadmac, calcfc, ...] -> opt=(quadmac,calcfc,...)
                formatted_values = []
                for v in value:
                    formatted_values.append(_format_route_value(v))
                # Use colon for oniom, equals for others
                if key.lower() == "oniom":
                    parts.append(f"{key}({':'.join(formatted_values)})")
                else:
                    parts.append(f"{key}=({','.join(formatted_values)})")
            elif isinstance(value, (str, int, float)):
                # geom: connectivity -> geom=connectivity
                parts.append(f"{key}={value}")
            else:
                parts.append(str(key))
        return textwrap.fill(" ".join(parts))

    return textwrap.fill(str(element))


def _format_route_value(value: str | dict | list) -> str:
    """Format a value within a route option.

    Args:
        value: A value which can be a string, dict, or other type

    Returns:
        Formatted string for the value
    """
    if isinstance(value, str):
        return value
    elif isinstance(value, dict):
        # {maxstep: 5} -> maxstep=5
        # {amber: softonly} -> amber=softonly
        # {FirstEquiv: true} -> FirstEquiv
        formatted = []
        for k, v in value.items():
            if v is True:
                formatted.append(str(k))
            else:
                formatted.append(f"{k}={v}")
        return ",".join(formatted)
    else:
        return str(value)


@dataclass(frozen=True)
class CoreResidue:
    """Represents a core residue with name and ID.

    Attributes:
        resname: Residue name (must be 1-3 characters)
        resid: Residue ID

    Raises:
        ValueError: If resname is not 1-3 characters or resid is not a positive integer.
    """

    resname: str
    resid: int

    def __post_init__(self):
        """Validate that resname is 1-3 characters."""
        if not (1 <= len(self.resname) <= 3):
            raise ValueError(
                f"Residue name '{self.resname}' must be 1-3 characters, "
                f"but got {len(self.resname)} characters."
            )
        if not isinstance(self.resid, int) or self.resid < 1:
            raise ValueError(f"Residue ID '{self.resid}' must be a positive integer.")


@dataclass
class Atominfo:
    """Class for storing atom information for Molecule Specifications.
    See also: https://gaussian.com/oniom/

    Attributes:
        element: Element symbol (str)
        atomtype: Atom type (str)
        charge: Partial charge of the atom (float)
        movable: Whether the atom is movable (Literal[-1, 0])
        x: X coordinate (float)
        y: Y coordinate (float)
        z: Z coordinate (float)
        layer: Layer designation (Literal['L', 'M', 'H'])
        atomname: Atom name (str)
        resname: Residue name (str)
        resid: Residue ID (int)
    """

    element: str
    atomtype: str
    charge: float
    movable: Literal[-1, 0]
    x: float
    y: float
    z: float
    layer: str
    atomname: str
    resname: str
    resid: int

    @property
    def atomtriad(self) -> str:
        """Formatted atom section for output."""
        atomtriad = f"{self.element}-{fixatomtype(self.atomtype)}-{self.charge:.6f}"
        return atomtriad

    def output_for_coordinates(self) -> str:
        return (
            f"{self.atomtriad:<16} "
            f"{self.movable:>2}   {self.x:>12.06f}  {self.y:>12.06f}  {self.z:>12.06f} {self.layer}"
        )

    def output_for_onbfile(self) -> str:
        return (
            f"{self.atomtriad:<16} "
            f"{self.movable:>2}   {self.x:>12.06f}  {self.y:>12.06f}  {self.z:>12.06f}  {self.layer} "
            f"{self.atomname:>4}  {self.resname:>3} {self.resid:>5}"
        )


def get_totalcharge(parm: AmberParm) -> int:
    """Calculate total charge of the system from parmfile.
    Args:
      parm: parmfile object loaded by parmed
    Returns:
      total charge (int)
    """
    return round(sum(parm.parm_data["CHARGE"]))


def _stringify_coreresidues(coreresidues: list[CoreResidue]) -> str:
    """Convert list of CoreResidue to a string format for cpptraj input.
    Example:
      - inputs: coreresidues = [CoreResidue(resname="GLN", resid=204), CoreResidue(resname="TYR", resid=255)]
          returns: ":204,255"
    """
    return ":" + ",".join(f"{res.resid}" for res in coreresidues)


def _mapping_residues_to_core(residue_mapping_file: str) -> dict[int, int]:
    """Parse residue_mapping.txt and map #Res values to 1-based row indices.

    Args:
        residue_mapping_file: Path to residue_mapping.txt.

    Returns:
        Mapping from #Res (sequential in stripped topology) to 1-based row index
        (position in partial topology after tleap renumbering). The inverse gives
        the original #Res for any atom.residue.idx+1 in the partial parm.

    Raises:
        ValueError: If the file contains invalid lines or duplicate #Res values.

    Examples:
        Given residue_mapping.txt:
            #Res  Name  First  Last  Natom  #Orig  #Mol  C  I
               1  MET   ...
               2  GLU   ...
               5  LEU   ...
              10  WAT   ...
              11  WAT   ...
        Returns:
            {1: 1, 2: 2, 5: 3, 10: 4, 11: 5}
    """
    mapping: dict[int, int] = {}
    row_index = 0
    with open(residue_mapping_file) as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            match = re.match(r"^\s*(\d+)\s+(\S+)", line)
            if not match:
                raise ValueError(
                    "Invalid residue mapping format on line "
                    f"{line_num}: '{line.rstrip()}'"
                )

            res_id = int(match.group(1))
            if res_id in mapping:
                raise ValueError(
                    f"Duplicate #Res value {res_id} found on line {line_num}."
                )

            row_index += 1
            mapping[res_id] = row_index

    return mapping


def _parse_residue_mapping_tmp(filepath: str) -> list[tuple[int, int, int, str]]:
    """Parse cpptraj resinfo output and return (res_id, orig_resid, mol_id, resname) tuples.

    The resinfo format is:
        #Res  Name First  Last Natom #Orig  #Mol C I
            8 ASP     87    98    12     8     1
          568 WAT   8642  8644     3   765    10

    For protein residues #Res == #Orig (sequential numbering is preserved).
    For WAT residues #Res != #Orig because waters are renumbered after stripping.

    Args:
        filepath: Path to cpptraj resinfo output file.

    Returns:
        List of (res_id, orig_resid, mol_id, resname) tuples in file order,
        where res_id is the #Res column (sequential position in current topology)
        and orig_resid is the #Orig column (original residue number).

    Example:
        Given a cpptraj resinfo file (e.g. generated from leap.parm7 / leap.rst7)
        with contents::

            #Res  Name First  Last Natom #Orig  #Mol C I
                1 MET     1    19    19     1     1
                8 ASP    87    98    12     8     1
              568 WAT  8642  8644     3   765    10

        The header line is skipped and each data row is parsed into a tuple:

        >>> entries = _parse_residue_mapping_tmp("resinfo.txt")
        >>> entries
        [(1, 1, 1, 'MET'), (8, 8, 1, 'ASP'), (568, 765, 10, 'WAT')]

        - ``(1, 1, 1, 'MET')``  — res_id=1, orig_resid=1, mol_id=1, resname='MET'
        - ``(8, 8, 1, 'ASP')``  — res_id=8, orig_resid=8, mol_id=1, resname='ASP'
        - ``(568, 765, 10, 'WAT')`` — res_id=568 (sequential pos in stripped
          topology), orig_resid=765 (original number before stripping), mol_id=10
    """
    entries: list[tuple[int, int, int, str]] = []
    with open(filepath) as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 7:
                continue
            try:
                res_id = int(parts[0])
                resname = parts[1]
                orig_resid = int(parts[5])
                mol_id = int(parts[6])
                entries.append((res_id, orig_resid, mol_id, resname))
            except ValueError:
                continue
    return entries


def _fill_residue_gaps(
    entries: list[tuple[int, int, int, str]], gap_threshold: int = 6
) -> list[int]:
    """Expand a residue list by filling small gaps within the same molecule.

    WAT residues are included using their #Res value (sequential position in
    the current topology), because their #Orig differs from their sequential
    position after stripping. Non-WAT residues are included using #Orig (which
    equals #Res for protein in the stripped topology). Gap-filling applies only
    to consecutive non-WAT residues within the same molecule.

    Args:
        entries: List of (res_id, orig_resid, mol_id, resname) tuples in topology order.
        gap_threshold: Gaps strictly smaller than this value are filled. Default is 6.

    Returns:
        Sorted list of residue numbers for the cpptraj mask.

    Example:
        Using data derived from the leap.parm7 / leap.rst7 topology, consider a
        selection that includes residues MET(1), ALA(3), ASP(8), and a water
        molecule at sequential position 568 (original number 765)::

            entries = [
                (1,   1,   1, 'MET'),   # protein residue 1, mol 1
                (3,   3,   1, 'ALA'),   # protein residue 3, mol 1 — gap of 1 from MET
                (8,   8,   1, 'ASP'),   # protein residue 8, mol 1 — gap of 4 from ALA
                (568, 765, 10, 'WAT'),  # water, res_id=568, orig_resid=765, mol 10
            ]

        Gap between MET (orig 1) and ALA (orig 3): gap = 2 < 6 → fill resid 2.
        Gap between ALA (orig 3) and ASP (orig 8): gap = 5 < 6 → fill resids 4, 5, 6, 7.
        WAT uses res_id (568), not orig_resid (765).

        >>> _fill_residue_gaps(entries)
        [1, 2, 3, 4, 5, 6, 7, 8, 568]

        A gap of exactly ``gap_threshold`` or larger is **not** filled::

            entries_large_gap = [
                (1, 1, 1, 'MET'),
                (9, 9, 1, 'SER'),   # gap = 8 >= 6 → not filled
            ]
            >>> _fill_residue_gaps(entries_large_gap)
            [1, 9]

        Residues from different molecules are never gap-filled::

            entries_cross_mol = [
                (544, 544, 1, 'LIR'),   # protein, mol 1
                (737, 737, 2, 'WAT'),   # water,   mol 2 — different molecule
            ]
            >>> _fill_residue_gaps(entries_cross_mol)
            [544, 737]
    """
    if not entries:
        return []

    result: set[int] = set()
    for res_id, orig_resid, _, resname in entries:
        if resname == "WAT":
            result.add(res_id)  # WAT: use #Res (sequential pos in stripped topology)
        else:
            result.add(orig_resid)  # non-WAT: use #Orig (== #Res for protein)

    non_wat = [(orig, mol) for _, orig, mol, name in entries if name != "WAT"]
    for i in range(len(non_wat) - 1):
        curr_orig, curr_mol = non_wat[i]
        next_orig, next_mol = non_wat[i + 1]

        if curr_mol != next_mol:
            continue

        gap = next_orig - curr_orig
        if 1 < gap < gap_threshold:
            for resid in range(curr_orig + 1, next_orig):
                result.add(resid)

    return sorted(result)


_AMINO_ACID_RESIDUE_NAMES: frozenset[str] = frozenset(QM_RESIDUE_SIDECHAIN_ATOMS.keys())


def _get_fragment_start_aa_resids(
    filled_orig_resids: list[int],
    entries: list[tuple[int, int, int, str]],
) -> list[int]:
    """Return 2nd-and-subsequent range-start residue IDs that are amino acids.

    Range starts are positions in filled_orig_resids where a gap > 1 occurs.
    Only residues whose resname is in QM_RESIDUE_SIDECHAIN_ATOMS are returned.
    WAT uses #Res as its ID; non-WAT uses #Orig.
    """
    if len(filled_orig_resids) < 2:
        return []

    orig_to_resname: dict[int, str] = {}
    for res_id, orig_resid, _, resname in entries:
        if resname == "WAT":
            orig_to_resname[res_id] = resname
        else:
            orig_to_resname[orig_resid] = resname

    starts: list[int] = [filled_orig_resids[0]]
    for i in range(1, len(filled_orig_resids)):
        if filled_orig_resids[i] - filled_orig_resids[i - 1] > 1:
            starts.append(filled_orig_resids[i])

    return [
        s for s in starts[1:] if orig_to_resname.get(s) in _AMINO_ACID_RESIDUE_NAMES
    ]


def _format_residue_mask(resids: list[int]) -> str:
    """Format residue IDs into cpptraj mask syntax with range compression.

    Consecutive residue IDs are compressed as ``start-end``.

    Example:
        [1, 2, 3, 4, 5, 26, 27, 28, 30, 31, 33, 34, 36, 37, 38]
        -> ":1-5,26-28,30-31,33-34,36-38"
    """
    if not resids:
        return ":"

    sorted_resids = sorted(set(resids))
    ranges: list[str] = []
    start = sorted_resids[0]
    end = sorted_resids[0]

    for resid in sorted_resids[1:]:
        if resid == end + 1:
            end = resid
            continue

        if start == end:
            ranges.append(str(start))
        else:
            ranges.append(f"{start}-{end}")
        start = resid
        end = resid

    if start == end:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{end}")

    return ":" + ",".join(ranges)


def make_pdbfile_from_resinfo(
    parmfile: str, rst7file: str, resinfo_file: str, outpdbfile: str
) -> None:
    """Generate a PDB file for visualization from cpptraj resinfo output.
    Args:
        parmfile: Path to the input parm7 file.
        rst7file: Path to the input rst7 file.
        resinfo_file: Path to the cpptraj resinfo output file (e.g., resinfo_10.txt).
        outpdbfile: Path to the output PDB file.
    """
    parm: AmberParm = pmd.load_file(parmfile, rst7file)
    entries = _parse_residue_mapping_tmp(resinfo_file)
    logger.info(f"parm residues: {len(parm.residues)}, resinfo entries: {len(entries)}")
    if len(parm.residues) != len(entries):
        raise ValueError(
            "Number of residues in parm7 does not match number of entries in resinfo file."
            f" parm7 has {len(parm.residues)} residues, but resinfo file has {len(entries)} entries."
        )
    index = 1
    water_resid = 1
    for residue, entry in zip(parm.residues, entries, strict=True):
        _, orig_resid, mol_id, resname = entry
        residue.number = orig_resid
        if resname == "WAT":
            residue.chain = "O"
            residue.number = water_resid
            water_resid += 1
        else:
            residue.chain = int_id_to_str_id(mol_id)
        for atom in residue.atoms:
            atom.number = index
            index += 1
    # renumber=False to preserve original residue numbers, which may be non-sequential after stripping
    parm.save(outpdbfile, overwrite=True, format="pdb", renumber=False)


def run_cpptraj_strip(
    parmfile: str,
    rst7file: str,
    ambermask: str,
    shell: float,
    near: float,
    outprefix="stripped",
    cpptraj_binary_path: str | None = shutil.which("cpptraj"),
    coreresidues: list[CoreResidue] | None = None,
    pdbcore: bool = False,
    core_distance: float = 10.0,
    keep_tmp: bool = False,
    output_dir: str | None = None,
) -> tuple[str, str, dict[int, int] | None, str | None]:
    """Strip water beyond a certain shell from the protein and write new parm7, rst7, and pdb files.
    Args:
        parmfile: Path to the input parm7 file.
        rst7file: Path to the input rst7 file.
        ambermask: Amber mask for the protein (e.g., ":1-544").
        shell: Distance in Angstroms. Water molecules beyond this distance from the protein will be removed.
        near: Distance in Angstroms. Molecules within this distance from the core residues will be included in the movable region.
        outprefix: Prefix for output files.
        cpptraj_binary_path: Path to the cpptraj binary. If None, it will be searched in PATH.
        coreresidues: List of core residues to be included in the output. If None, no specific core residues will be defined.
        pdbcore: Whether to output a core gjf file where the region outside the distance of -n plus --core_distance is removed.
        core_distance: Distance in Angstroms used with --pdbcore to determine the region to be removed.
    Returns:
        Tuple containing paths to the output parm7, rst7 files, and the core residue mapping.
    """

    if cpptraj_binary_path is None:
        raise FileNotFoundError("cpptraj binary not found in PATH.")
    abs_parmfile = str(pathlib.Path(parmfile).resolve())
    abs_rst7file = str(pathlib.Path(rst7file).resolve())
    outparmfile = str(pathlib.Path(abs_parmfile).parent / f"{outprefix}_{shell}.parm7")
    outrst7file = str(pathlib.Path(abs_rst7file).parent / f"{outprefix}_{shell}.rst7")
    outpdbfile = str(pathlib.Path(abs_rst7file).parent / f"{outprefix}_{shell}.pdb")
    fd_resinfo, tmp_resinfo_txt = tempfile.mkstemp(
        suffix=".txt", prefix=f"resinfo_{shell}_"
    )
    os.close(fd_resinfo)
    with tempfile.NamedTemporaryFile(delete=False) as t:
        with open(t.name, "w") as tmp:
            tmp.write(
                textwrap.dedent(
                    """\
                parm {abs_parmfile}
                loadcrd {abs_rst7file} crd1
                reference {abs_rst7file}
                center {ambermask} mass origin
                parmstrip out !({ambermask}<:{shell})|:Na+,Cl-
                parmwrite out {outparmfile}
                clear all
                parm {abs_parmfile}
                trajin {abs_rst7file}
                reference {abs_rst7file}
                strip !({ambermask}<:{shell})|:Na+,Cl-
                resinfo "({ambermask}<:{shell})&!(:Na+,Cl-)" out {tmp_resinfo_txt}
                trajout {outrst7file}
                go
            """.format(
                        abs_parmfile=abs_parmfile,
                        abs_rst7file=abs_rst7file,
                        outparmfile=outparmfile,
                        outrst7file=outrst7file,
                        ambermask=ambermask,
                        shell=shell,
                        tmp_resinfo_txt=tmp_resinfo_txt,
                    )
                )
            )
        cmd = [cpptraj_binary_path, "-i", t.name]
        logger.info("cmd: " + " ".join(cmd))
        stdout, stderr = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ).communicate()
        # make pdb file for visualization
        make_pdbfile_from_resinfo(outparmfile, outrst7file, tmp_resinfo_txt, outpdbfile)
        # assert no error
        if stderr:
            raise RuntimeError(f"cpptraj failed with error:\n{stderr.decode('utf-8')}")
        if not keep_tmp:
            os.unlink(tmp_resinfo_txt)
        if pdbcore is False:
            core_resid_mapping = None
            return outparmfile, outrst7file, core_resid_mapping, None
        else:
            if coreresidues is None:
                raise ValueError("coreresidues must be provided when pdbcore=True")
            core_resids_str = _stringify_coreresidues(coreresidues)
            # generate core gjf file
            near_core_distance = near + core_distance
            coreoutpdbfile = str(
                pathlib.Path(abs_rst7file).parent
                / f"{outprefix}_{shell}_core_{near_core_distance}.pdb"
            )

            # Step 1: Get initial residue mapping via cpptraj resinfo (written to /tmp)
            fd_tmp, tmp_resinfo_path = tempfile.mkstemp(
                suffix=".txt", prefix="residue_mapping_tmp_"
            )
            os.close(fd_tmp)
            with tempfile.NamedTemporaryFile(delete=False) as t_info:
                with open(t_info.name, "w") as tmp_info:
                    tmp_info.write(
                        textwrap.dedent(
                            """\
                        parm {outparmfile}
                        loadcrd {outrst7file} crd1
                        reference {outrst7file}
                        resinfo "({core_resids_str}<:{near_core_distance})&!(:Na+,Cl-)" out {tmp_resinfo_path}
                        go
                    """.format(
                                outparmfile=outparmfile,
                                outrst7file=outrst7file,
                                near_core_distance=near_core_distance,
                                core_resids_str=core_resids_str,
                                tmp_resinfo_path=tmp_resinfo_path,
                            )
                        )
                    )
                cmd_info = [cpptraj_binary_path, "-i", t_info.name]
                logger.info("cmd: " + " ".join(cmd_info))
                stdout_info, stderr_info = subprocess.Popen(
                    cmd_info, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                ).communicate()
                if stderr_info:
                    raise RuntimeError(
                        f"cpptraj failed with error:\n{stderr_info.decode('utf-8')}"
                    )
            # Step 2: Parse resname/#Orig/#Mol, always include WAT,
            #         fill gaps < 6 for non-WAT within same molecule
            entries = _parse_residue_mapping_tmp(tmp_resinfo_path)
            if keep_tmp:
                logger.info(f"Keeping temporary resinfo file: {tmp_resinfo_path}")
                dest = os.path.join(
                    str(pathlib.Path(outparmfile).parent), "residue_mapping_tmp.txt"
                )
                shutil.copy2(tmp_resinfo_path, dest)
                logger.info(f"Kept residue mapping file at {dest}")
            else:
                os.unlink(tmp_resinfo_path)
            filled_orig_resids = _fill_residue_gaps(entries)
            logger.info(
                f"Gap-filling: {len(entries)} -> {len(filled_orig_resids)} residues "
                f"(added {len(filled_orig_resids) - len(entries)} gap residues)."
            )
            filled_resids_str = _format_residue_mask(filled_orig_resids)

            fragment_start_resids = _get_fragment_start_aa_resids(
                filled_orig_resids, entries
            )
            if fragment_start_resids:
                fragment_start_str = ":" + ",".join(
                    str(r) for r in fragment_start_resids
                )
                strip_line = (
                    f"strip !({filled_resids_str})|{fragment_start_str}@H|:Na+,Cl-"
                )
            else:
                strip_line = f"strip !({filled_resids_str})|:Na+,Cl-"
            logger.debug(f"fragment start AA resids: {fragment_start_resids}")

            # Step 3: Run full cpptraj with the explicit gap-filled residue list
            fd_rmap, tmp_rmap_path = tempfile.mkstemp(
                suffix=".txt", prefix="residue_mapping_"
            )
            os.close(fd_rmap)
            with tempfile.NamedTemporaryFile(delete=False) as t_core:
                with open(t_core.name, "w") as tmp_core:
                    tmp_core.write(
                        textwrap.dedent(
                            """\
                        parm {outparmfile}
                        trajin {outrst7file}
                        reference {outrst7file}
                        {strip_line}
                        resinfo "({filled_resids_str})&!(:Na+,Cl-)" out {tmp_rmap_path}
                        trajout {coreoutpdbfile} pdb nobox
                        go
                    """.format(
                                outparmfile=outparmfile,
                                outrst7file=outrst7file,
                                filled_resids_str=filled_resids_str,
                                coreoutpdbfile=coreoutpdbfile,
                                strip_line=strip_line,
                                tmp_rmap_path=tmp_rmap_path,
                            )
                        )
                    )
                cmd_core = [cpptraj_binary_path, "-i", t_core.name]
                logger.info("cmd: " + " ".join(cmd_core))
                stdout_core, stderr_core = subprocess.Popen(
                    cmd_core, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                ).communicate()
                # assert no error
                if stderr_core:
                    raise RuntimeError(
                        f"cpptraj failed with error:\n{stderr_core.decode('utf-8')}"
                    )
            core_resid_mapping = _mapping_residues_to_core(tmp_rmap_path)
            return outparmfile, outrst7file, core_resid_mapping, tmp_rmap_path


def writeheader(
    parmfile: str, rst7file: str, outputfile: str, parm: AmberParm, config_path: str
) -> str:
    """write header line
    Args:
        parmfile: path to the parm7 file
        rst7file: path to the rst7 file
        outputfile: path to the output file
        parm: parmfile object loaded by parmed
        config_path: path to the configuration yaml file
    Returns:
        header string (str)
    """
    basename_without_ext: str = os.path.splitext(os.path.basename(outputfile))[0]
    route_line: str = load_route_from_yaml(config_path)
    total_charge: int = get_totalcharge(parm)
    parmfilename: str = pathlib.Path(parmfile).name
    rst7filename: str = pathlib.Path(rst7file).name
    header: str = textwrap.dedent(
        """\
        %chk={basename_without_ext}.chk
        {route_line}

        ONIOM inputfile generated by pdb2oniom.py from {parmfilename} and {rst7filename}.
        Please use GaussView 6 to modify the qm region and add the link atom info.

        {totalcharge} 1 0 1 0 1
        """
    ).format(
        basename_without_ext=basename_without_ext,
        route_line=route_line,
        parmfilename=parmfilename,
        rst7filename=rst7filename,
        totalcharge=total_charge,
    )

    return header


def parse_residfile(corelistfile) -> list[CoreResidue]:
    """Parse corelist provided by argument `--resid` and
    return a list of CoreResidue.

    The residue name and id should be provided in the following format:
    [RESNAME] "RESID"
    where RESNAME is a 3-character alphanumeric residue name and RESID is an integer.

    Example:
        [ALA] "10"
        [GLY] "25"
        [IM5] "112"

    Args:
        corelistfile: path to the corelist file

    Returns:
        list of CoreResidue (list[CoreResidue])

    Raises:
        ValueError: If the format is invalid or residue name is not 3 characters
    """
    coreresiduelist = []
    with open(corelistfile) as f:
        lines = [line.strip() for line in f.readlines()]
        for line_num, line in enumerate(lines, start=1):
            if line == "":
                continue

            # syntax check for resid file
            resn_resi = re.match(r'^\[([A-Za-z0-9]+)\]\s+"([0-9]+)"$', line)
            if not resn_resi:
                raise ValueError(
                    f"Format error on line {line_num}: '{line}' in {corelistfile}.\n"
                    f'Expected format: [RESNAME] "RESID" (e.g., [ALA] "10")'
                )

            # Extract residue name and ID
            resname = resn_resi.group(1)
            resid_str = resn_resi.group(2)

            # Validate residue name is exactly 3 characters
            if len(resname) != 3:
                raise ValueError(
                    f"Format error on line {line_num}: Residue name '{resname}' must be exactly 3 characters.\n"
                    f"Found in: '{line}' in {corelistfile}"
                )

            # Create CoreResidue and add to list
            coreresiduelist.append(CoreResidue(resname=resname, resid=int(resid_str)))

    return coreresiduelist


def _is_valid_coreresidues(coreresidues: list[CoreResidue], parmfile: str) -> None:
    """Validate that each core residue exists in the parmfile.

    Args:
        coreresidues: List of core residues to validate.
        parmfile: Path to the input parm7 file.

    Raises:
        ValueError: If any core residue is missing or mismatched in the parmfile.
    """
    if not coreresidues:
        return

    parm: AmberParm = pmd.load_file(filename=parmfile)
    residue_count = len(parm.residues)
    errors: list[str] = []

    for core_residue in coreresidues:
        if core_residue.resid < 1 or core_residue.resid > residue_count:
            errors.append(
                f"'{core_residue.resname}-{core_residue.resid}' is out of range "
                f"(1-{residue_count})."
            )
            continue

        parm_residue = parm.residues[core_residue.resid - 1]
        if parm_residue.name != core_residue.resname:
            errors.append(
                f"'{core_residue.resname}-{core_residue.resid}' does not match "
                f"parmfile residue '{parm_residue.name}-{core_residue.resid}'."
            )

    if errors:
        raise ValueError(
            "Core residues not found or mismatched in the input parm7 file "
            f"{parmfile}:\n" + "\n".join(errors)
        )


def get_qm_and_movable_atomidx(
    coreresids: list[int],
    near: float,
    parm: AmberParm,
) -> dict[str, list[bool]]:
    """
    Return atoms included in QM regions and movable regions.
    If at least one atom in a residue is located within near[Å],
    all atoms in the residue will be included.
    """
    # Get atom indices for QM region
    # For the 20 amino acids, atoms in QM_RESIDUE_SIDECHAIN_ATOMS are included in QM region,
    # otherwise (e.g. ligands), all atoms in the residue name are included in QM region.
    qmatomidxs = [
        atom.idx
        for i in coreresids
        for atom in parm.residues[i].atoms
        if parm.residues[i].name not in QM_RESIDUE_SIDECHAIN_ATOMS
        or atom.name in QM_RESIDUE_SIDECHAIN_ATOMS.get(parm.residues[i].name, ())
    ]
    qmflag: list[bool] = [
        True if i in qmatomidxs else False for i in range(len(parm.atoms))
    ]
    # Ensure coordinates are loaded
    if parm.coordinates is None:
        raise ValueError("Coordinates are not loaded in the parm object")

    neighboratoms = (
        spatial.distance.cdist(parm.coordinates, parm.coordinates[qmatomidxs]) <= near
    ).any(axis=1)
    neighborresidueatomidx = [
        atom.idx
        for residue in set(
            [parm.atoms[i].residue for i in list(neighboratoms.nonzero()[0])]
        )
        for atom in residue.atoms
    ]
    movableflag = [False] * len(parm.atoms)
    for i in neighborresidueatomidx:
        movableflag[i] = True

    return {
        "qm": qmflag,
        "movable": movableflag,
    }


def getflag(
    coreresidues: list[CoreResidue],
    near: float,
    parm: AmberParm,
    core_resid_mapping: dict[int, int] | None = None,
) -> dict[str, list[Any]]:
    """get atom indices of movable (-1 or 0) and Low/High-layer (L or H)
    for writecoordinatesinfo"""
    # If core_resid_mapping is provided, map the original residue numbers to the new residue numbers after stripping.
    mapped_coreresids: list[int] = [
        core_resid_mapping[res.resid] - 1 if core_resid_mapping else res.resid - 1
        for res in coreresidues
    ]
    return {
        "qm": get_qm_and_movable_atomidx(mapped_coreresids, near, parm)["qm"],
        "movable": get_qm_and_movable_atomidx(mapped_coreresids, near, parm)["movable"],
    }


def fixatomtype(atom_type: str) -> str:
    """fix undesired atom type such as 2C, 3C, C*, N*,... to read from Gaussian 16.
    Lowercase atom types (e.g. gaff2 force field) are converted to uppercase"""
    atom_type = str(atom_type)
    if atom_type == "2C":
        return "C2C"
    elif atom_type == "3C":
        return "C3C"
    elif atom_type == "C*":
        return "C9"
    elif atom_type == "N*":
        return "N9"
    elif bool(re.match(r"^[a-z]+", atom_type)):
        return f"L{atom_type.upper()}"
    else:
        return atom_type


def writecoordinatesinfo(
    coreresidues: list[CoreResidue],
    near: float,
    parm: AmberParm,
    core_resid_mapping: dict[int, int] | None = None,
) -> tuple[str, str]:
    """write coordinates section
    Args:
        coreresidues: list of CoreResidue
        near: distance in Angstroms to include residues as movable
        parm: parmfile object loaded by parmed
        core_resid_mapping: mapping of original residue numbers to new residue numbers
          after stripping, used for generating .onb file with correct residue numbers.
          If None, original residue numbers will be used.
    Returns:
        coordsinfo: coordinates section for Gaussian input file (str)
        onbinfo: coordinates section for .onb file (str)
    """
    qmflag: list[str] = [
        "H" if i is True else "L"
        for i in getflag(coreresidues, near, parm, core_resid_mapping)["qm"]
    ]
    movableflag: list[int] = [
        0 if i is True else -1
        for i in getflag(coreresidues, near, parm, core_resid_mapping)["movable"]
    ]
    if core_resid_mapping is not None:
        swapped_core_resid_mapping = {v: k for k, v in core_resid_mapping.items()}
    atom_lines = [
        Atominfo(
            element=atom.element_name,
            atomtype=atom.atom_type,
            charge=atom.charge,
            x=atom.xx,
            y=atom.xy,
            z=atom.xz,
            layer=qmflag[atom.idx],
            movable=movableflag[atom.idx],
            atomname=atom.name,
            resname=atom.residue.name,
            resid=swapped_core_resid_mapping[atom.residue.idx + 1]
            if core_resid_mapping
            else atom.residue.idx + 1,
        )
        for atom in parm.atoms
    ]
    coordsinfo: str = (
        "\n".join([atom_line.output_for_coordinates() for atom_line in atom_lines])
        + "\n"
    )
    onbinfo: str = (
        "\n".join([atom_line.output_for_onbfile() for atom_line in atom_lines]) + "\n"
    )
    return coordsinfo, onbinfo


def writebondinfo(parm: AmberParm) -> str:
    """Write bond info section"""
    bondpairs = sorted([[bonds.atom1.idx, bonds.atom2.idx] for bonds in parm.bonds])
    pre = -1
    bondinfo = ""
    for bondpair in bondpairs:
        if bondpair[0] > pre:
            if bondpair[0] > pre + 1:
                for i in range(pre + 1, bondpair[0]):
                    bondinfo += f"\n{i + 1}"
            bondinfo += f"\n{bondpair[0] + 1} {bondpair[1] + 1} 1.0 "
            pre = bondpair[0]
        else:
            bondinfo += f"{bondpair[1] + 1} 1.0 "
    for j in range(pre + 1, bondpairs[-1][1] + 1):
        bondinfo += f"\n{j + 1}"
    bondinfo += "\n\n"
    return bondinfo


def writehrmstr1section(parm: AmberParm) -> str:
    hrmstr1list = []
    hrmstr1info = ""
    hrmstr1_tuple = set(
        (
            fixatomtype(bonds.atom1.atom_type),
            fixatomtype(bonds.atom2.atom_type),
            bonds.type.k,
            bonds.type.req,
        )
        for bonds in parm.bonds
    )
    for i in hrmstr1_tuple:
        # delete duplicate definitions
        if (i[1], i[0], i[2], i[3]) in hrmstr1list:
            continue
        else:
            hrmstr1list.append(i)
    hrmstr1list = sorted(hrmstr1list)
    for j in hrmstr1list:
        hrmstr1info += f"HrmStr1  {j[0]:>3} {j[1]:>3}  {j[2]:>6}  {j[3]:>6}\n"
    # TODO: assert the line number of hrmstr1info matches the number of parm.parm_data["BOND_FORCE_CONSTANT"] (109)
    return hrmstr1info


def writehrmbnd1section(parm: AmberParm) -> str:
    hrmbnd1list = []
    hrmbnd1info = ""
    hrmbnd1_tuple = set(
        (
            fixatomtype(angles.atom1.atom_type),
            fixatomtype(angles.atom2.atom_type),
            fixatomtype(angles.atom3.atom_type),
            angles.type.k,
            format(angles.type.theteq, ".3f"),
        )
        for angles in parm.angles
    )
    for i in hrmbnd1_tuple:
        # delete duplicate definitions
        if (i[2], i[1], i[0], i[3], i[4]) in hrmbnd1list:
            continue
        else:
            hrmbnd1list.append(i)
    hrmbnd1list = sorted(hrmbnd1list)
    for j in hrmbnd1list:
        hrmbnd1info += (
            f"HrmBnd1  {j[0]:>3} {j[1]:>3} {j[2]:>3}  {j[3]:>6}   {j[4]:>6}\n"
        )

    # add HW OW info
    hrmbnd1info += "HrmBnd1   HW  OW  HW   0.000    0.0000\n"
    hrmbnd1info += "HrmBnd1   HW  HW  OW   0.000    0.0000\n"
    return hrmbnd1info


def _torsion_types_key(dihedral) -> tuple[str, str, str, str]:
    """Gaussian atom types of a dihedral, in one fixed orientation for propers.

    A proper torsion a-b-c-d is the same as d-c-b-a, and a topology may list its
    Fourier terms under both orientations. Using the lexicographically smaller
    orientation makes all terms of one torsion share a key, so they are written
    on a single AmbTrs line instead of being split across two lines.
    Impropers keep their order because the third atom is the central atom.
    """
    types = (
        fixatomtype(dihedral.atom1.atom_type),
        fixatomtype(dihedral.atom2.atom_type),
        fixatomtype(dihedral.atom3.atom_type),
        fixatomtype(dihedral.atom4.atom_type),
    )
    if dihedral.improper:
        return types
    return min(types, types[::-1])


def get_unique_list(seq):
    """Remove duplicates for multiple arrays"""
    seen = []
    non_dep_dihedlist = []
    tmplist = [x for x in seq if x not in seen and not seen.append(x)]
    for i in tmplist:
        # delete duplicate definitions
        if [
            (i[0][3], i[0][2], i[0][1], i[0][0]),
            (i[1][0], i[1][1]),
            i[2],
            i[3],
        ] in non_dep_dihedlist:
            continue
        else:
            non_dep_dihedlist.append(i)
    return non_dep_dihedlist


def writeff14sbtorsions() -> str:
    """Write ff14SB torsion section preset"""
    torsions: str = """AmbTrs *   C   C   *     0 180   0   0  0.000 14.50   0.000  0.000 4.0
AmbTrs *   C   CA  *     0 180   0   0  0.000 14.50   0.000  0.000 4.0
AmbTrs *   C   CB  *     0 180   0   0  0.000 12.00   0.000  0.000 4.0
AmbTrs *   C   CM  *     0 180   0   0  0.000  8.70   0.000  0.000 4.0
AmbTrs *   C   CS  *     0 180   0   0  0.000  8.70   0.000  0.000 4.0
AmbTrs *   C   CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   C   CX  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   C   N   *     0 180   0   0  0.000 10.00   0.000  0.000 4.0
AmbTrs *   C   N9  *     0 180   0   0  0.000  5.80   0.000  0.000 4.0
AmbTrs *   C   NA  *     0 180   0   0  0.000  5.40   0.000  0.000 4.0
AmbTrs *   C   NC  *     0 180   0   0  0.000  8.00   0.000  0.000 2.0
AmbTrs *   C   O   *     0 180   0   0  0.000 11.20   0.000  0.000 4.0
AmbTrs *   C   OH  *     0 180   0   0  0.000  4.60   0.000  0.000 2.0
AmbTrs *   C   OS  *     0 180   0   0  0.000  5.40   0.000  0.000 2.0
AmbTrs *   CA  CA  *     0 180   0   0  0.000 14.50   0.000  0.000 4.0
AmbTrs *   CA  CB  *     0 180   0   0  0.000 14.00   0.000  0.000 4.0
AmbTrs *   CA  CM  *     0 180   0   0  0.000 10.20   0.000  0.000 4.0
AmbTrs *   CA  CS  *     0 180   0   0  0.000 10.20   0.000  0.000 4.0
AmbTrs *   CA  CN  *     0 180   0   0  0.000 14.50   0.000  0.000 4.0
AmbTrs *   CA  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CA  N2  *     0 180   0   0  0.000  9.60   0.000  0.000 4.0
AmbTrs *   CA  NA  *     0 180   0   0  0.000  6.00   0.000  0.000 4.0
AmbTrs *   CA  NC  *     0 180   0   0  0.000  9.60   0.000  0.000 2.0
AmbTrs *   CA  OH  *     0 180   0   0  0.000  1.80   0.000  0.000 2.0
AmbTrs *   CB  CB  *     0 180   0   0  0.000 21.80   0.000  0.000 4.0
AmbTrs *   CB  CN  *     0 180   0   0  0.000 12.00   0.000  0.000 4.0
AmbTrs *   CB  N9  *     0 180   0   0  0.000  6.60   0.000  0.000 4.0
AmbTrs *   CB  NB  *     0 180   0   0  0.000  5.10   0.000  0.000 2.0
AmbTrs *   CB  NC  *     0 180   0   0  0.000  8.30   0.000  0.000 2.0
AmbTrs *   CC  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CC  CV  *     0 180   0   0  0.000 20.60   0.000  0.000 4.0
AmbTrs *   CC  CW  *     0 180   0   0  0.000 21.50   0.000  0.000 4.0
AmbTrs *   CC  NA  *     0 180   0   0  0.000  5.60   0.000  0.000 4.0
AmbTrs *   CC  NB  *     0 180   0   0  0.000  4.80   0.000  0.000 2.0
AmbTrs *   CD  CD  *     0 180   0   0  0.000  4.00   0.000  0.000 4.0
AmbTrs *   CD  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CD  CM  *     0 180   0   0  0.000 26.60   0.000  0.000 4.0
AmbTrs *   CD  CS  *     0 180   0   0  0.000 26.60   0.000  0.000 4.0
AmbTrs *   CK  N9  *     0 180   0   0  0.000  6.80   0.000  0.000 4.0
AmbTrs *   CK  NB  *     0 180   0   0  0.000 20.00   0.000  0.000 2.0
AmbTrs *   CP  N9  *     0 180   0   0  0.000  6.80   0.000  0.000 4.0
AmbTrs *   CP  NB  *     0 180   0   0  0.000 20.00   0.000  0.000 2.0
AmbTrs *   CM  CM  *     0 180   0   0  0.000 26.60   0.000  0.000 4.0
AmbTrs *   CM  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CM  N9  *     0 180   0   0  0.000  7.40   0.000  0.000 4.0
AmbTrs *   CM  OS  *     0 180   0   0  0.000  2.10   0.000  0.000 2.0
AmbTrs *   CS  CS  *     0 180   0   0  0.000 26.60   0.000  0.000 4.0
AmbTrs *   CS  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CS  N9  *     0 180   0   0  0.000  7.40   0.000  0.000 4.0
AmbTrs *   CS  OS  *     0 180   0   0  0.000  2.10   0.000  0.000 2.0
AmbTrs *   CN  NA  *     0 180   0   0  0.000  6.10   0.000  0.000 4.0
AmbTrs *   CQ  NC  *     0 180   0   0  0.000 13.60   0.000  0.000 2.0
AmbTrs *   CT  CT  *     0   0   0   0  0.000  0.000  1.40   0.000 9.0
AmbTrs *   CT  CX  *     0   0   0   0  0.000  0.000  1.40   0.000 9.0
AmbTrs *   CT  CY  *     0   0   0   0  0.000  0.00   0.000  0.000 3.0
AmbTrs *   CT  CZ  *     0   0   0   0  0.000  0.00   0.000  0.000 3.0
AmbTrs *   CT  N   *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CX  N   *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CT  N9  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CT  N2  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   CT  NT  *     0   0   0   0  0.000  0.000  1.80   0.000 6.0
AmbTrs *   CT  N3  *     0   0   0   0  0.000  0.000  1.40   0.000 9.0
AmbTrs *   CX  N3  *     0   0   0   0  0.000  0.000  1.40   0.000 9.0
AmbTrs *   CT  OH  *     0   0   0   0  0.000  0.000  0.50   0.000 3.0
AmbTrs *   CT  OS  *     0   0   0   0  0.000  0.000  1.15   0.000 3.0
AmbTrs *   CT  S   *     0   0   0   0  0.000  0.000  1.00   0.000 3.0
AmbTrs *   CT  SH  *     0   0   0   0  0.000  0.000  0.75   0.000 3.0
AmbTrs *   C9  CB  *     0 180   0   0  0.000  6.70   0.000  0.000 4.0
AmbTrs *   C9  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   C9  CW  *     0 180   0   0  0.000 26.10   0.000  0.000 4.0
AmbTrs *   CR  NA  *     0 180   0   0  0.000  9.30   0.000  0.000 4.0
AmbTrs *   CR  NB  *     0 180   0   0  0.000 10.00   0.000  0.000 2.0
AmbTrs *   CV  NB  *     0 180   0   0  0.000  4.80   0.000  0.000 2.0
AmbTrs *   CW  NA  *     0 180   0   0  0.000  6.00   0.000  0.000 4.0
AmbTrs *   OH  P   *     0   0   0   0  0.000  0.000  0.75   0.000 3.0
AmbTrs *   OS  P   *     0   0   0   0  0.000  0.000  0.75   0.000 3.0
AmbTrs *   CI  OS  *     0   0   0   0  0.000  0.000  1.150  0.000 3.0
AmbTrs *   CI  OH  *     0   0   0   0  0.000  0.000  0.500  0.000 3.0
AmbTrs *   CI  CT  *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs *   C5  N9  *     0 180   0   0  0.000  6.80   0.000  0.000 4.0
AmbTrs *   C5  NB  *     0 180   0   0  0.000 20.00   0.000  0.000 2.0
AmbTrs *   C   C4  *     0 180   0   0  0.000  8.70   0.000  0.000 4.0
AmbTrs *   CA  C4  *     0 180   0   0  0.000 10.20   0.000  0.000 4.0
AmbTrs *   C4  C4  *     0 180   0   0  0.000 26.60   0.000  0.000 4.0
AmbTrs *   C4  CT  *     0   0   0   0  0.000  0.00   0.000  0.000 6.0
AmbTrs *   C4  N9  *     0 180   0   0  0.000  7.40   0.000  0.000 4.0
AmbTrs *   C8  C8  *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs *   C8  CX  *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs *   C8  N2  *     0   0   0   0  0.000  0.000  0.000  0.000 6.0
AmbTrs *   C8  N3  *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs *   CA  C2C *     0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs *   CX  C2C *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs *   CX  C3C *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs *   S   C2C *     0   0   0   0  0.000  0.000  1.000  0.000 3.0
AmbTrs *   SH  C2C *     0   0   0   0  0.000  0.000  0.750  0.000 3.0
AmbTrs *   C2C C2C *     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs C   N   CX  C     0   0   0   0  0.000  0.27   0.420  0.000 1.0
AmbTrs N   CX  C   N   180 180 180   0  0.450  1.58   0.550  0.000 1.0
AmbTrs CT  CT  N   C     0   0   0   0  2.000  2.00   0.400  0.000 1.0
AmbTrs CT  CT  C   N     0   0   0   0  0.200  0.20   0.400  0.000 1.0
AmbTrs CX  CT  C   N     0   0   0   0  0.200  0.20   0.400  0.000 1.0
AmbTrs H   N   C   O     0 180   0   0  2.000  2.50   0.000  0.000 1.0
AmbTrs CT  S   S   CT    0   0   0   0  0.000  3.50   0.600  0.000 1.0
AmbTrs H1  CT  C   O     0   0 180   0  0.800  0.00   0.080  0.000 1.0
AmbTrs H1  CX  C   O     0   0 180   0  0.800  0.00   0.080  0.000 1.0
AmbTrs HC  CT  C   O     0   0 180   0  0.800  0.00   0.080  0.000 1.0
AmbTrs HC  CT  CT  HC    0   0   0   0  0.000  0.000  0.15   0.000 1.0
AmbTrs HC  CT  CT  CT    0   0   0   0  0.000  0.000  0.16   0.000 1.0
AmbTrs HC  CT  CT  CX    0   0   0   0  0.000  0.000  0.16   0.000 1.0
AmbTrs HC  CT  CM  CM    0   0 180   0  1.150  0.000  0.38   0.000 1.0
AmbTrs HO  OH  CT  CT    0   0   0   0  0.250  0.00   0.160  0.000 1.0
AmbTrs HO  OH  CT  CX    0   0   0   0  0.250  0.00   0.160  0.000 1.0
AmbTrs HO  OH  C   O     0 180   0   0  1.900  2.30   0.000  0.000 1.0
AmbTrs CT  CT  CT  CT  180 180   0   0  0.200  0.25   0.180  0.000 1.0
AmbTrs CX  CT  CT  CT  180 180   0   0  0.200  0.25   0.180  0.000 1.0
AmbTrs CT  CT  NT  CT    0 180   0   0  0.000  0.48   0.300  0.000 1.0
AmbTrs OH  CT  CT  OH    0   0   0   0  0.000  1.175  0.144  0.000 1.0
AmbTrs H1  CT  CT  OH    0   0   0   0  0.250  0.00   0.000  0.000 1.0
AmbTrs H1  CX  CT  OH    0   0   0   0  0.250  0.00   0.000  0.000 1.0
AmbTrs HC  CT  CT  OH    0   0   0   0  0.250  0.00   0.000  0.000 1.0
AmbTrs N   CT  CT  OH    0   0   0   0  0.000  1.490  0.156  0.000 1.0
AmbTrs C8  CX  N   C     0   0   0   0  2.000  1.800  0.800  0.000 1.0
AmbTrs CT  CX  N   C     0   0   0   0  2.000  1.800  0.800  0.000 1.0
AmbTrs C2C CX  N   C     0   0   0   0  2.000  1.800  0.800  0.000 1.0
AmbTrs C3C CX  N   C     0   0   0   0  2.000  1.800  0.800  0.000 1.0
AmbTrs N   C   CX  C8    0   0   0   0  0.200  0.200  0.400  0.000 1.0
AmbTrs N   C   CX  CT    0   0   0   0  0.200  0.200  0.400  0.000 1.0
AmbTrs N   C   CX  C2C   0   0   0   0  0.200  0.200  0.400  0.000 1.0
AmbTrs N   C   CX  C3C   0   0   0   0  0.200  0.200  0.400  0.000 1.0
AmbTrs N   C   C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs O   C   C2C HC    0   0 180   0  0.800  0.000  0.080  0.000 1.0
AmbTrs OH  C   C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs CB  C9  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs CW  C9  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs C8  C8  C8  HC    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs CX  C8  C8  HC    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  C8  C8  HC    0   0   0   0  0.000  0.000  0.150  0.000 1.0
AmbTrs C2C CC  CV  H4    0 180   0   0  0.000  5.150  0.000  0.000 1.0
AmbTrs C2C CC  CV  NB    0 180   0   0  0.000  5.150  0.000  0.000 1.0
AmbTrs C2C CC  CW  H4    0 180   0   0  0.000  5.375  0.000  0.000 1.0
AmbTrs C2C CC  CW  NA    0 180   0   0  0.000  5.375  0.000  0.000 1.0
AmbTrs C2C CC  NA  CR    0 180   0   0  0.000  1.400  0.000  0.000 1.0
AmbTrs C2C CC  NA  H     0 180   0   0  0.000  1.400  0.000  0.000 1.0
AmbTrs C2C CC  NB  CR    0 180   0   0  0.000  2.400  0.000  0.000 1.0
AmbTrs CV  CC  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs CW  CC  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs NA  CC  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs NB  CC  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs O2  CO  C2C HC    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs H1  CT  S   C2C   0   0   0   0  0.000  0.000  1.000  0.000 3.0
AmbTrs HC  CT  C2C HC    0   0   0   0  0.000  0.000  0.150  0.000 1.0
AmbTrs HC  CT  C2C C3C   0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  CT  C3C CT    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  CT  C3C CX    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  CT  C3C H1    0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs HC  CT  C3C HC    0   0   0   0  0.000  0.000  0.150  0.000 1.0
AmbTrs HC  CT  C3C C2C   0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  CT  C3C OH    0   0   0   0  0.250  0.000  0.000  0.000 1.0
AmbTrs H1  CX  C2C OH    0   0   0   0  0.250  0.000  0.000  0.000 1.0
AmbTrs H1  CX  C3C OH    0   0   0   0  0.250  0.000  0.000  0.000 1.0
AmbTrs HO  OH  C2C H1    0   0   0   0  0.000  0.000  0.500  0.000 3.0
AmbTrs HO  OH  C3C H1    0   0   0   0  0.000  0.000  0.500  0.000 3.0
AmbTrs EP  S   S   C2C   0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs CX  C2C C2C HC    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  C2C C2C HC    0   0   0   0  0.000  0.000  0.150  0.000 1.0
AmbTrs CT  C2C C3C HC    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs CX  C2C C3C HC    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  C2C C3C CT    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  C2C C3C CX    0   0   0   0  0.000  0.000  0.160  0.000 1.0
AmbTrs HC  C2C C3C HC    0   0   0   0  0.000  0.000  0.150  0.000 1.0
AmbTrs C   CX  C8  C8    0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs N   CX  C8  C8    0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs N3  CX  C8  C8    0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs CX  C8  C8  C8  180 180   0   0  0.200  0.250  0.180  0.000 1.0
AmbTrs C8  C8  C8  N2    0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs C8  C8  N2  CA    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs C8  C8  C8  C8  180 180   0   0  0.200  0.250  0.180  0.000 1.0
AmbTrs C8  C8  C8  N3    0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs C8  N2  CA  N2    0 180   0   0  0.000  2.400  0.000  0.000 1.0
AmbTrs H   N2  CA  N2    0 180   0   0  0.000  2.400  0.000  0.000 1.0
AmbTrs C8  C8  N3  H     0   0   0   0  0.000  0.000  1.400  0.000 9.0
AmbTrs C   CX  C2C SH  180 180   0   0  0.269  0.337  0.251  0.075 1.0
AmbTrs N   CX  C2C SH    0 180   0   0  0.154  0.486  0.251  0.033 1.0
AmbTrs N3  CX  C2C SH    0 180   0   0  0.154  0.486  0.251  0.033 1.0
AmbTrs CX  C2C SH  HS    0   0   0   0  0.092  0.612  0.252  0.030 1.0
AmbTrs C   CX  C2C CO    0 180   0   0  0.424  0.459  0.058  0.154 1.0
AmbTrs N   CX  C2C CO  180 180   0   0  2.154  0.647  0.058  0.089 1.0
AmbTrs N3  CX  C2C CO  180 180   0   0  2.154  0.647  0.058  0.089 1.0
AmbTrs CX  C2C CO  O2    0 180   0 180  0.000  0.769  0.000  0.031 1.0
AmbTrs C   CX  C2C C     0 180   0   0  1.046  0.303  0.033  0.107 1.0
AmbTrs N   CX  C2C C   180 180   0   0  0.688  0.297  0.033  0.059 1.0
AmbTrs N3  CX  C2C C   180 180   0   0  0.688  0.297  0.033  0.059 1.0
AmbTrs CX  C2C C   O     0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs CX  C2C C   OH  180 180   0 180  1.199  0.575  0.008  0.199 1.0
AmbTrs C2C C   OH  HO  180 180   0   0  0.448  2.706  0.479  0.113 1.0
AmbTrs CX  C2C C   N   180 180 180   0  0.828  0.485  0.301  0.008 1.0
AmbTrs C   CX  CT  CC  180 180   0   0  0.143  0.244  0.219  0.025 1.0
AmbTrs N   CX  CT  CC  180 180   0   0  0.306  0.221  0.219  0.089 1.0
AmbTrs N3  CX  CT  CC  180 180   0   0  0.306  0.221  0.219  0.089 1.0
AmbTrs CX  CT  CC  NA  180 180   0 180  0.160  0.392  0.686  0.037 1.0
AmbTrs CX  CT  CC  CV  180   0 180 180  0.674  0.750  0.122  0.010 1.0
AmbTrs CX  CT  CC  NB    0   0   0 180  0.690  0.204  0.740  0.047 1.0
AmbTrs C   CX  C3C CT  180 180   0   0  0.406  0.289  0.148  0.112 1.0
AmbTrs C   CX  C3C C2C   0 180   0   0  0.162  0.735  0.113  0.115 1.0
AmbTrs N   CX  C3C CT    0 180   0 180  0.337  0.216  0.148  0.001 1.0
AmbTrs N   CX  C3C C2C   0 180   0 180  0.310  0.144  0.113  0.097 1.0
AmbTrs N3  CX  C3C CT    0 180   0 180  0.337  0.216  0.148  0.001 1.0
AmbTrs N3  CX  C3C C2C   0 180   0 180  0.310  0.144  0.113  0.097 1.0
AmbTrs CX  C3C C2C CT    0   0   0   0  0.447  0.053  0.107  0.230 1.0
AmbTrs CT  C3C C2C CT    0 180   0   0  0.202  0.077  0.107  0.224 1.0
AmbTrs C   CX  C3C OH  180 180   0   0  0.697  0.119  0.315  0.156 1.0
AmbTrs N   CX  C3C OH    0   0   0   0  0.674  0.006  0.315  0.095 1.0
AmbTrs N3  CX  C3C OH    0   0   0   0  0.674  0.006  0.315  0.095 1.0
AmbTrs CX  C3C OH  HO  180   0   0   0  0.006  0.251  0.236  0.013 1.0
AmbTrs CT  C3C OH  HO    0 180   0   0  0.643  0.079  0.236  0.048 1.0
AmbTrs C   CX  C2C C3C   0 180   0   0  0.706  0.620  0.144  0.190 1.0
AmbTrs N   CX  C2C C3C   0 180   0   0  0.098  0.259  0.144  0.073 1.0
AmbTrs N3  CX  C2C C3C   0 180   0   0  0.098  0.259  0.144  0.073 1.0
AmbTrs CX  C2C C3C CT    0 180   0   0  0.379  0.027  0.142  0.179 1.0
AmbTrs C   CX  C2C OH  180 180   0   0  0.661  0.218  0.401  0.129 1.0
AmbTrs N   CX  C2C OH    0 180   0   0  0.666  0.246  0.401  0.160 1.0
AmbTrs N3  CX  C2C OH    0 180   0   0  0.666  0.246  0.401  0.160 1.0
AmbTrs CX  C2C OH  HO    0   0   0   0  0.211  0.444  0.267  0.007 1.0
AmbTrs C   CX  CT  C9  180 180   0   0  0.017  0.353  0.234  0.074 1.0
AmbTrs N   CX  CT  C9    0 180   0   0  0.079  0.313  0.234  0.031 1.0
AmbTrs N3  CX  CT  C9    0 180   0   0  0.079  0.313  0.234  0.031 1.0
AmbTrs CX  CT  C9  CB    0   0   0 180  0.365  0.408  0.819  0.095 1.0
AmbTrs CX  CT  C9  CW    0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs C   CX  CT  CA    0 180   0 180  0.055  0.469  0.192  0.012 1.0
AmbTrs N   CX  CT  CA  180 180   0 180  0.012  0.290  0.192  0.007 1.0
AmbTrs N3  CX  CT  CA  180 180   0 180  0.012  0.290  0.192  0.007 1.0
AmbTrs CX  CT  CA  CA    0 180   0 180  0.000  0.069  0.000  0.048 1.0
AmbTrs CA  C   OH  HO    0 180   0   0  0.000  0.883  0.000  0.065 1.0
AmbTrs C   CX  C2C C2C 180 180   0   0  0.421  0.393  0.144  0.145 1.0
AmbTrs N   CX  C2C C2C 180 180   0   0  0.100  0.184  0.144  0.078 1.0
AmbTrs N3  CX  C2C C2C 180 180   0   0  0.100  0.184  0.144  0.078 1.0
AmbTrs CX  C2C C2C C   180   0 180   0  0.196  0.083  0.412  0.138 1.0
AmbTrs C2C C2C C   O     0   0   0   0  0.000  0.000  0.000  0.000 1.0
AmbTrs C2C C2C C   OH  180 180 180 180  0.824  1.104  0.025  0.066 1.0
AmbTrs C2C C2C C   N   180 180 180   0  0.609  0.845  0.085  0.042 1.0
AmbTrs CX  C2C C2C CO  180 180 180 180  1.367  0.222  0.608  0.056 1.0
AmbTrs C2C C2C CO  O2    0 180   0   0  0.000  0.390  0.000  0.064 1.0
AmbTrs CX  C2C C2C S     0   0   0   0  0.417  0.245  0.016  0.028 1.0
AmbTrs C2C C2C S   CT  180   0   0   0  0.247  0.442  0.414  0.057 1.0
AmbTrs C   CX  C2C S     0 180   0   0  0.602  0.394  0.323  0.278 1.0
AmbTrs N   CX  C2C S     0 180   0   0  0.469  0.021  0.323  0.064 1.0
AmbTrs N3  CX  C2C S     0 180   0   0  0.469  0.021  0.323  0.064 1.0
AmbTrs CX  C2C S   S     0   0   0 180  0.056  0.666  0.302  0.135 1.0
AmbTrs C2C S   S   C2C   0   0   0   0  0.420  4.480  0.682  0.379 1.0
ImpTrs *   *   C   O           10.5         180.0          2.0
ImpTrs *   O2  C   O2          10.5         180.0          2.0
ImpTrs *   *   N   H           1.0          180.0          2.0
ImpTrs *   *   N2  H           1.0          180.0          2.0
ImpTrs *   *   NA  H           1.0          180.0          2.0
ImpTrs *   N2  CA  N2          10.5         180.0          2.0
ImpTrs *   CT  N   CT          1.0          180.0          2.0
ImpTrs *   CT  N   CX          1.0          180.0          2.0
ImpTrs *   *   CA  HA          1.1          180.0          2.0
ImpTrs *   *   CW  H4          1.1          180.0          2.0
ImpTrs *   *   CR  H5          1.1          180.0          2.0
ImpTrs *   *   CV  H4          1.1          180.0          2.0
ImpTrs *   *   CQ  H5          1.1          180.0          2.0
ImpTrs *   *   CK  H5          1.1          180.0          2.0
ImpTrs *   *   CP  H5          1.1          180.0          2.0
ImpTrs *   *   CM  H4          1.1          180.0          2.0
ImpTrs *   *   CM  HA          1.1          180.0          2.0
ImpTrs *   *   CS  H4          1.1          180.0          2.0
ImpTrs *   *   CS  HA          1.1          180.0          2.0
ImpTrs *   *   CA  H4          1.1          180.0          2.0
ImpTrs *   *   CA  H5          1.1          180.0          2.0
ImpTrs *   *   C5  H5          1.1          180.0          2.0
ImpTrs *   *   C4  H4          1.1          180.0          2.0
ImpTrs *   *   C4  HA          1.1          180.0          2.0
ImpTrs *   O2  CO  O2         10.5          180.0          2.0
ImpTrs CB  CK  N9  CT          1.0          180.0          2.0
ImpTrs CB  CP  N9  CT          1.0          180.0          2.0
ImpTrs C   CM  N9  CT          1.0          180.0          2.0
ImpTrs C   CS  N9  CT          1.0          180.0          2.0
ImpTrs C   CS  CM  CT          1.1          180.0          2.0
ImpTrs CT  O   C   OH          10.5         180.0          2.0
ImpTrs CT  CV  CC  NA          1.1          180.0          2.0
ImpTrs CT  CW  CC  NB          1.1          180.0          2.0
ImpTrs CT  CW  CC  NA          1.1          180.0          2.0
ImpTrs CB  CT  C9  CW          1.1          180.0          2.0
ImpTrs CA  CA  CA  CT          1.1          180.0          2.0
ImpTrs C   CM  CM  CT          1.1          180.0          2.0
ImpTrs C   CS  CS  CT          1.1          180.0          2.0
ImpTrs CM  N2  CA  NC          1.1          180.0          2.0
ImpTrs CS  N2  CA  NC          1.1          180.0          2.0
ImpTrs CB  N2  CA  NC          1.1          180.0          2.0
ImpTrs N2  NA  CA  NC          1.1          180.0          2.0
ImpTrs CA  CA  C   OH          1.1          180.0          2.0
ImpTrs CA  CA  CA  OH          1.1          180.0          2.0
ImpTrs H5  O   C   OH          1.1          180.0          2.0
ImpTrs H5  O   C   OS          1.1          180.0          2.0
ImpTrs CM  CT  CM  HA          1.1          180.0          2.0
ImpTrs CS  CT  CS  HA          1.1          180.0          2.0
ImpTrs Br  CA  CA  CA          1.1          180.0          2.0
ImpTrs CM  H4  C   O           1.1          180.0          2.0
ImpTrs CS  H4  C   O           1.1          180.0          2.0
ImpTrs C   CT  N   H           1.1          180.0          2.0
ImpTrs C   CX  N   H           1.1          180.0          2.0
ImpTrs C   CT  N   O           1.1          180.0          2.0
ImpTrs CB  C5  N9  CT          1.0          180.0          2.0
ImpTrs C   C4  N9  CT          1.0          180.0          2.0
ImpTrs C   C4  C4  CT          1.1          180.0          2.0
ImpTrs C4  N2  CA  NC          1.1          180.0          2.0
ImpTrs CA  CA  C   OS          1.1          180.0          2.0
ImpTrs CR  CC  NA  P           1.1          180.0          2.0
ImpTrs C2C O   C   OH         10.5          180.0          2.0
ImpTrs CA  CA  CA  C2C         1.1          180.0          2.0
"""
    return torsions


def writetorsionsection(parm: AmberParm, improper: bool) -> str:
    """Write dihedral sections: AmbTrs and ImpTrs
    dihed_list = [[('LC', 'LC', 'LN', 'LHN'), (180, '1.1000'), 2, True/False], [...], ]
    dihedrals.improper==False -> AmbTrs, True -> ImpTrs

    # Since May 22, 2023
    Note: Now preset AmbTrs and ImpTrs parameters derived from ff14SB are used
    for the dihedrals. Torsion parameters written in parm file is not used.
    """
    torsioninfo = ""
    ambtrsinfo = []
    improperinfo = []
    diheds_list = [
        [
            _torsion_types_key(dihedrals),
            (int(dihedrals.type.phase), "{:.4f}".format(dihedrals.type.phi_k)),
            dihedrals.type.per,
            dihedrals.improper,
        ]
        for dihedrals in parm.dihedrals
    ]
    # remove duplicate definition
    diheds_list = get_unique_list(diheds_list)

    for diheds in diheds_list:
        # For AmbTrs
        if not diheds[3]:
            if diheds[0] not in [x[0] for x in ambtrsinfo]:
                ambtrsinfo.append(
                    [
                        diheds[0],
                        [0, 0, 0, 0],
                        ["0.0000", "0.0000", "0.0000", "0.0000"],
                        1.0,
                    ]
                )
            ambtrsinfo1 = [x[0] for x in ambtrsinfo]
            num = ambtrsinfo1.index(diheds[0])
            ambtrsinfo[num][1][diheds[2] - 1] = diheds[1][0]
            ambtrsinfo[num][2][diheds[2] - 1] = diheds[1][1]
        # For ImpTrs
        else:
            if diheds[0] not in [x[0] for x in improperinfo]:
                improperinfo.append([diheds[0], 0.00, 0.000, 0.0])
            improperinfo1 = [x[0] for x in improperinfo]
            num = improperinfo1.index(diheds[0])
            improperinfo[num][1] = diheds[1][1]
            improperinfo[num][2] = diheds[1][0]
            improperinfo[num][3] = diheds[2]

    for i in ambtrsinfo:
        # if any of i[0][:] starts with L, write it, otherwise skip
        if (
            i[0][0].startswith("L")
            or i[0][1].startswith("L")
            or i[0][2].startswith("L")
            or i[0][3].startswith("L")
        ):
            torsioninfo += (
                f"AmbTrs  {i[0][0]:>3} {i[0][1]:>3} {i[0][2]:>3} {i[0][3]:>3} "
                f"{i[1][0]:>4} {i[1][1]:>4} {i[1][2]:>4} {i[1][3]:>4}   "
                f"{i[2][0]}  {i[2][1]}  {i[2][2]}  {i[2][3]}   1.0\n"
            )

    if improper:
        for i in improperinfo:
            if (
                i[0][0].startswith("L")
                or i[0][1].startswith("L")
                or i[0][2].startswith("L")
                or i[0][3].startswith("L")
            ):
                torsioninfo += f"ImpTrs  {i[0][0]:>3} {i[0][1]:>3} {i[0][2]:>3} {i[0][3]:>3}   {i[1]:>8}   {i[2]:.01f}   {i[3]:.01f}\n"

    torsioninfo += writeff14sbtorsions()
    return torsioninfo


def writevdwsection(parm: AmberParm) -> str:
    """write VDW section"""
    vdwinfo = ""
    vdw_list = []
    vdw_list = [
        [
            fixatomtype(atom.atom_type),
            format(atom.rmin, ".4f"),
            format(atom.epsilon, ".4f"),
        ]
        for atom in parm.atoms
    ]
    seen = []
    tmplist = [x for x in vdw_list if x not in seen and not seen.append(x)]
    for i in tmplist:
        vdwinfo += f"VDW {i[0]:>3} {i[1]} {i[2]}\n"
    # Add Nonbon term
    # See also: https://gaussian.com/mm/
    # -> Specifying Force Fields -> The Non-Bonded Interaction Master Function
    vdwinfo += "NonBon 3 1 0 0  0.00  0.00  0.50  0.00  0.00  -1.2\n"
    return vdwinfo


def run_tleap(
    pdb_file: str,
    frcmodfiles: list[str] | None = None,
    prepfiles: list[str] | None = None,
    tleap_binary_path: str | None = shutil.which("tleap"),
    keep_tmp: bool = False,
    out_parm7: str | None = None,
    out_rst7: str | None = None,
) -> tuple[str, str]:
    """Run tleap to generate parm7 and rst7 from a PDB file.

    Args:
        pdb_file: Path to the input PDB file.
        frcmodfiles: List of frcmod parameter file paths (optional).
        prepfiles: List of AMBER prep file paths (optional).
        tleap_binary_path: Path to tleap binary.
        keep_tmp: Keep the temporary leap.in file for debugging.
        out_parm7: Output parm7 file path. Defaults to leap.parm7 in the PDB directory.
        out_rst7: Output rst7 file path. Defaults to leap.rst7 in the PDB directory.

    Returns:
        Tuple of (parm7_path, rst7_path).

    Raises:
        FileNotFoundError: If input files or tleap binary are not found.
        RuntimeError: If tleap fails or expected output files are missing.
    """
    if tleap_binary_path is None:
        raise FileNotFoundError("tleap binary not found. Please install AmberTools.")
    if not os.path.isfile(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
    if frcmodfiles is not None:
        for f in frcmodfiles:
            if not os.path.isfile(f):
                raise FileNotFoundError(f"frcmod file not found: {f}")
    if prepfiles is not None:
        for f in prepfiles:
            if not os.path.isfile(f):
                raise FileNotFoundError(f"prep file not found: {f}")

    pdb_abs = os.path.abspath(pdb_file)
    outdir = os.path.dirname(pdb_abs)
    outparm7 = (
        out_parm7 if out_parm7 is not None else os.path.join(outdir, "leap.parm7")
    )
    outrst7 = out_rst7 if out_rst7 is not None else os.path.join(outdir, "leap.rst7")

    lines = [
        "source leaprc.protein.ff14SB",
        "source leaprc.water.tip3p",
        "source leaprc.gaff2",
        "loadAmberParams frcmod.ionsjc_tip3p",
    ]
    if frcmodfiles is not None:
        for f in frcmodfiles:
            lines.append(f"loadAmberParams {os.path.abspath(f)}")
    if prepfiles is not None:
        for f in prepfiles:
            lines.append(f"loadAmberPrep {os.path.abspath(f)}")
    lines += [
        f"mol = loadPDB {pdb_abs}",
        f"saveAmberParm mol {outparm7} {outrst7}",
        "quit",
    ]
    leapin_content = "\n".join(lines) + "\n"

    tmp_fd, tmp_leapin = tempfile.mkstemp(prefix="leap_", suffix=".in")
    try:
        with os.fdopen(tmp_fd, "w") as f:
            f.write(leapin_content)
        logger.debug(f"Temporary leap.in written to {tmp_leapin}")
        result = subprocess.run(
            [tleap_binary_path, "-f", tmp_leapin],
            capture_output=True,
            text=True,
        )
        logger.debug(f"tleap stdout: {result.stdout}")
        if result.returncode != 0:
            raise RuntimeError(
                f"tleap failed with return code {result.returncode}.\n"
                f"stderr: {result.stderr}\nstdout: {result.stdout}"
            )
    finally:
        if not keep_tmp:
            os.unlink(tmp_leapin)
        else:
            logger.info(f"Temporary leap.in kept at {tmp_leapin}")

    if not os.path.isfile(outparm7):
        raise RuntimeError(f"tleap did not produce expected output: {outparm7}")
    if not os.path.isfile(outrst7):
        raise RuntimeError(f"tleap did not produce expected output: {outrst7}")

    logger.info(f"tleap successfully generated {outparm7} and {outrst7}")
    return outparm7, outrst7


def writegjffile(
    parmfile: str,
    rst7file: str,
    resid: str,
    outputfile: str,
    shell: float = 5.0,
    near: float = 999.0,
    improper: bool = False,
    ambermask: str | None = None,
    config_path: str | None = os.path.join(
        os.path.dirname(__file__), "params", "config.yaml"
    ),
    cpptraj_binary_path: str | None = shutil.which("cpptraj"),
    tleap_binary_path: str | None = shutil.which("tleap"),
    pdbcore: bool = False,
    core_distance: float = 10.0,
    keep_tmp: bool = False,
    frcmodfiles: list[str] | None = None,
    prepfiles: list[str] | None = None,
) -> None:
    """main process"""
    logger.info(f"Loading parm and rst7 files: {parmfile}, {rst7file} ...")
    if cpptraj_binary_path is None:
        raise FileNotFoundError("cpptraj binary not found. Please install cpptraj.")
    if config_path is None or not os.path.isfile(config_path):
        raise FileNotFoundError(
            "config.yaml file not found. Please provide a valid config file."
        )
    logger.info(f"Core residues list file {resid} provided.")
    coreresidues = parse_residfile(resid)
    # check if core residues are in parmfile
    _is_valid_coreresidues(coreresidues, parmfile)
    if ambermask is None:
        logger.info("No amber mask string provided, keeping all residues.")
        outparmfile, outrst7file = parmfile, rst7file
        core_resid_mapping = None
        tmp_rmap_path = None
    else:
        logger.info(f"Amber mask string to select residues to keep: {ambermask}")
        outparmfile, outrst7file, core_resid_mapping, tmp_rmap_path = run_cpptraj_strip(
            parmfile=parmfile,
            rst7file=rst7file,
            ambermask=ambermask,
            shell=shell,
            near=near,
            outprefix="stripped",
            cpptraj_binary_path=cpptraj_binary_path,
            coreresidues=coreresidues,
            pdbcore=pdbcore,
            core_distance=core_distance,
            keep_tmp=keep_tmp,
            output_dir=str(pathlib.Path(outputfile).parent),
        )
    outparmfile: AmberParm = pmd.load_file(filename=outparmfile, xyz=outrst7file)
    logger.info(
        f"Total charge of low layer is calculated {get_totalcharge(outparmfile)}"
    )
    logger.info(
        f"All residues within {near} Å from core region are free to move (0) "
        "during geometry optimization."
    )
    coordsinfo, onbinfo = writecoordinatesinfo(coreresidues, near, outparmfile, None)
    desc = ""
    desc += writeheader(parmfile, rst7file, outputfile, outparmfile, config_path)
    desc += coordsinfo
    desc += writebondinfo(outparmfile)
    desc += writehrmstr1section(outparmfile)
    desc += writehrmbnd1section(outparmfile)
    desc += writetorsionsection(outparmfile, improper)
    desc += writevdwsection(outparmfile)
    logger.info(f"Opening file {outputfile} for output ...")
    with open(outputfile, "w") as f:
        f.write(desc)
    logger.info(f"Successfully wrote {outputfile} file.")
    logger.info(f"Opening file {outputfile}.onb for output ...")
    onbfile = f"{outputfile}.onb"
    with open(onbfile, "w") as f:
        f.write(onbinfo)
    logger.info(f"Successfully wrote {outputfile}.onb file.")

    if pdbcore and core_resid_mapping is not None:
        near_core_distance = near + core_distance
        coreoutpdbfile = str(
            pathlib.Path(rst7file).resolve().parent
            / f"stripped_{shell}_core_{near_core_distance}.pdb"
        )
        partial_parm7_path = str(
            pathlib.Path(rst7file).resolve().parent / "partial.parm7"
        )
        partial_rst7_path = str(
            pathlib.Path(rst7file).resolve().parent / "partial.rst7"
        )
        partial_pdb_file = str(pathlib.Path(rst7file).resolve().parent / "partial.pdb")
        logger.info(f"Running tleap on truncated structure: {coreoutpdbfile}")
        run_tleap(
            pdb_file=coreoutpdbfile,
            frcmodfiles=frcmodfiles,
            prepfiles=prepfiles,
            tleap_binary_path=tleap_binary_path,
            keep_tmp=keep_tmp,
            out_parm7=partial_parm7_path,
            out_rst7=partial_rst7_path,
        )
        partial_parm: AmberParm = pmd.load_file(
            filename=partial_parm7_path, xyz=partial_rst7_path
        )
        logger.info(
            f"Total charge of partial low layer: {get_totalcharge(partial_parm)}"
        )
        if tmp_rmap_path is not None:
            make_pdbfile_from_resinfo(
                parmfile=partial_parm7_path,
                rst7file=partial_rst7_path,
                resinfo_file=tmp_rmap_path,
                outpdbfile=partial_pdb_file,
            )
            if keep_tmp:
                dest = os.path.join(
                    str(pathlib.Path(outputfile).parent), "residue_mapping.txt"
                )
                shutil.copy2(tmp_rmap_path, dest)
                logger.info(f"Kept residue mapping file at {dest}")
            os.unlink(tmp_rmap_path)
        part_outputfile = str(
            pathlib.Path(outputfile).parent / f"part_{pathlib.Path(outputfile).name}"
        )
        coordsinfo_part, onbinfo_part = writecoordinatesinfo(
            coreresidues, near, partial_parm, core_resid_mapping
        )
        desc_part = ""
        desc_part += writeheader(
            partial_parm7_path,
            partial_rst7_path,
            part_outputfile,
            partial_parm,
            config_path,
        )
        desc_part += coordsinfo_part
        desc_part += writebondinfo(partial_parm)
        desc_part += writehrmstr1section(partial_parm)
        desc_part += writehrmbnd1section(partial_parm)
        desc_part += writetorsionsection(partial_parm, improper)
        desc_part += writevdwsection(partial_parm)
        logger.info(f"Opening file {part_outputfile} for output ...")
        with open(part_outputfile, "w") as f:
            f.write(desc_part)
        logger.info(f"Successfully wrote {part_outputfile} file.")
        onbfile_part = f"{part_outputfile}.onb"
        with open(onbfile_part, "w") as f:
            f.write(onbinfo_part)
        logger.info(f"Successfully wrote {onbfile_part} file.")

    logger.info("pdb2oniom.py ends.\n")
    logger.info(
        "NOTE: The charges and multiplicity of high layer should be modified "
        "for your calculations. "
        "Please use GaussView 6 to modify the QM regions and link atoms."
    )


def main():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    add_version_option(parser)
    parser.add_argument(
        "-i",
        "--pdbfile",
        default=None,
        help="Path to input PDB file. If provided, tleap is used to generate "
        "leap.parm7 and leap.rst7 automatically. Mutually exclusive with -p/-r.",
    )
    parser.add_argument(
        "--frcmod",
        nargs="*",
        default=None,
        help="Path(s) to frcmod parameter file(s) for tleap (used with -i). "
        "Multiple files can be specified separated by spaces. Optional.",
    )
    parser.add_argument(
        "--prep",
        nargs="*",
        default=None,
        help="Path(s) to AMBER prep file(s) for tleap (used with -i). "
        "Multiple files can be specified separated by spaces. Optional.",
    )
    parser.add_argument(
        "--tleap_binary_path",
        default=shutil.which("tleap"),
        help="Path to tleap binary. Default is searching in PATH environment.",
    )
    parser.add_argument(
        "-p",
        "--parmfile",
        required=False,
        default=None,
        help="Path to input parm7 file. Required unless -i is specified.",
    )
    parser.add_argument(
        "-r",
        "--rst7file",
        required=False,
        default=None,
        help="Path to input rst7 file that must be consistent with input parm7. "
        "Required unless -i is specified.",
    )
    parser.add_argument(
        "--resid",
        required=True,
        help="listfile. File containing the list of core residues. "
        "The distance between atoms and these core residues will be used to "
        "set up the optimization flags. "
        'The format of file is [Residue Name] "Residue ID", e.g.: '
        'The file must be [ALA] "1"\n[HID] "288"\n...',
    )
    parser.add_argument(
        "-s",
        "--shell",
        default=5.0,
        type=float,
        help="number is in Angstroms. Any water molecule outside this distance "
        "from the protein will be removed.",
    )
    parser.add_argument(
        "-n",
        "--near",
        default=999.0,
        type=float,
        help="number is in Angstroms. Any residue with at least one atom within "
        "this distance of any atom in the core residues will be free to move "
        "during the optimization process (with flag 0 in the Gaussian ONIOM job file). "
        "Default is 999.0 Å.",
    )
    parser.add_argument(
        "-o",
        "--outputfile",
        default="newinput.gjf",
        help="File name of the output gjf file. Default is newinput.gjf.",
    )
    parser.add_argument(
        "--improper",
        action="store_true",
        help="Write whether improper torsions are included in the output gjf file. "
        "Default is False.",
    )
    parser.add_argument(
        "--ambermask",
        default=None,
        help="Amber mask string to select residues to keep. "
        "Default is None (keep all residues).",
    )
    parser.add_argument(
        "--config_path",
        default=os.path.join(os.path.dirname(__file__), "params", "config.yaml"),
        help="Path to config.yaml file. Default is params/config.yaml in the package.",
    )
    parser.add_argument(
        "--cpptraj_binary_path",
        default=shutil.which("cpptraj"),
        help="Path to cpptraj binary. Default is searching in PATH environment.",
    )
    parser.add_argument(
        "--pdbcore",
        action="store_true",
        help="If set, a core gjf file will also be output, where the region outside the distance of -n plus --core_distance Angstroms away "
        "from the core region is removed. For example, if -n 8.0 and --pdbcore 10.0 are set, "
        "a gjf file will be output where the region more than 18 Å away from the core region is removed.",
    )
    parser.add_argument(
        "--core_distance",
        default=10.0,
        type=float,
        help="number is in Angstroms. If --pdbcore is set, the distance between the core region and the region "
        "to be removed will be the sum of -n and --core_distance. Default is 10.0 Å.",
    )
    parser.add_argument(
        "-d",
        "--debug",
        help="Print lots of debugging statements",
        dest="loglevel",
        action="store_const",
        const="DEBUG",
        default="SUCCESS",
    )
    parser.add_argument(
        "--keep_tmp",
        action="store_true",
        help="Keep the temporary resinfo file (residue_mapping_tmp_*.txt in /tmp) "
        "for debugging. Default is False (file is deleted after use).",
    )

    args = parser.parse_args()
    log_setup(args.loglevel)
    logger.info(f"oniomtools version: {__version__}")

    if args.pdbfile is not None:
        if args.parmfile is not None or args.rst7file is not None:
            parser.error("-i/--pdbfile is mutually exclusive with -p/-r.")
        parmfile, rst7file = run_tleap(
            pdb_file=args.pdbfile,
            frcmodfiles=args.frcmod,
            prepfiles=args.prep,
            tleap_binary_path=args.tleap_binary_path,
            keep_tmp=args.keep_tmp,
        )
    else:
        if args.parmfile is None or args.rst7file is None:
            parser.error(
                "Either -i/--pdbfile or both -p/--parmfile and -r/--rst7file must be specified."
            )
        parmfile = args.parmfile
        rst7file = args.rst7file

    frcmodfiles = args.frcmod
    prepfiles = args.prep
    writegjffile(
        parmfile,
        rst7file,
        args.resid,
        args.outputfile,
        args.shell,
        args.near,
        args.improper,
        args.ambermask,
        args.config_path,
        args.cpptraj_binary_path,
        args.tleap_binary_path,
        args.pdbcore,
        args.core_distance,
        args.keep_tmp,
        frcmodfiles,
        prepfiles,
    )


if __name__ == "__main__":
    main()
