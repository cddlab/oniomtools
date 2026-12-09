import re
from argparse import ArgumentParser
from dataclasses import dataclass
from typing import Final

import numpy as np
from loguru import logger

from oniomtools import __version__


def int_id_to_str_id(num: int) -> str:
    """Encodes a number as a string, using reverse spreadsheet style naming.
    Args:
      num: A positive integer.

    Returns:
      A string that encodes the positive integer using reverse spreadsheet style,
      naming e.g. 1 = A, 2 = B, ..., 27 = AA, 28 = BA, 29 = CA, ... This is the
      usual way to encode chain IDs in mmCIF files.
    """
    if num <= 0:
        raise ValueError(f"Only positive integers allowed, got {num}.")

    num = num - 1  # 1-based indexing.
    output = []
    while num >= 0:
        output.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(output)


def add_version_option(parser: ArgumentParser) -> None:
    """
    Add -v/--version option to an existing ArgumentParser.
    """
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )


def atomnumber_to_symbol(atom_number: int) -> str:
    """Convert an atomic number to its corresponding chemical symbol.

    Args:
        atom_number (int): The atomic number of the element.

    Returns:
        str: The chemical symbol of the element.
    """
    periodic_table = {
        1: "H",
        2: "He",
        3: "Li",
        4: "Be",
        5: "B",
        6: "C",
        7: "N",
        8: "O",
        9: "F",
        10: "Ne",
        11: "Na",
        12: "Mg",
        13: "Al",
        14: "Si",
        15: "P",
        16: "S",
        17: "Cl",
        18: "Ar",
        19: "K",
        20: "Ca",
        21: "Sc",
        22: "Ti",
        23: "V",
        24: "Cr",
        25: "Mn",
        26: "Fe",
        27: "Co",
        28: "Ni",
        29: "Cu",
        30: "Zn",
        31: "Ga",
        32: "Ge",
        33: "As",
        34: "Se",
        35: "Br",
        36: "Kr",
        37: "Rb",
        38: "Sr",
        39: "Y",
        40: "Zr",
        41: "Nb",
        42: "Mo",
        43: "Tc",
        44: "Ru",
        45: "Rh",
        46: "Pd",
        47: "Ag",
        48: "Cd",
        49: "In",
        50: "Sn",
        51: "Sb",
        52: "Te",
        53: "I",
        54: "Xe",
        55: "Cs",
        56: "Ba",
        57: "La",
        58: "Ce",
        59: "Pr",
        60: "Nd",
        61: "Pm",
        62: "Sm",
        63: "Eu",
        64: "Gd",
        65: "Tb",
        66: "Dy",
        67: "Ho",
        68: "Er",
        69: "Tm",
        70: "Yb",
        71: "Lu",
        72: "Hf",
        73: "Ta",
        74: "W",
        75: "Re",
        76: "Os",
        77: "Ir",
        78: "Pt",
        79: "Au",
        80: "Hg",
        81: "Tl",
        82: "Pb",
        83: "Bi",
        84: "Po",
        85: "At",
        86: "Rn",
        87: "Fr",
        88: "Ra",
        89: "Ac",
        90: "Th",
        91: "Pa",
        92: "U",
        93: "Np",
        94: "Pu",
        95: "Am",
        96: "Cm",
        97: "Bk",
        98: "Cf",
        99: "Es",
        100: "Fm",
        101: "Md",
        102: "No",
        103: "Lr",
        104: "Rf",
        105: "Db",
        106: "Sg",
        107: "Bh",
        108: "Hs",
        109: "Mt",
        110: "Ds",
        111: "Rg",
        112: "Cn",
        113: "Nh",
        114: "Fl",
        115: "Mc",
        116: "Lv",
        117: "Ts",
        118: "Og",
    }
    return periodic_table.get(atom_number, "UNK")


@dataclass(frozen=True)
class AtomCoordinate:
    """Single atom coordinate parsed from Gaussian output.

    Attributes:
        index: Center number (sequential index in the block).
        atomnumber: Atomic number.
        atomictype: Gaussian atomic type field.
        coordinates: (x, y, z) tuple in Angstroms.
        layer: ONIOM layer ('H' for High, 'L' for Low).
    """

    index: int
    atomnumber: int
    atomictype: int
    coordinates: tuple[float, float, float]


@dataclass(frozen=True)
class LogParseResult:
    """Aggregated parsed data from a Gaussian16 log file.

    Attributes:
        inputorientations: List of frames; each frame is a list of `AtomCoordinate` from Input orientation blocks.
        standardorientations: List of frames from Standard orientation blocks.
        energies: SCF energies (Hartree) extracted from "SCF Done:" lines.
        layer_map: Dictionary mapping atom index to layer ('H' or 'L').
    """

    inputorientations: list[list[AtomCoordinate]]
    standardorientations: list[list[AtomCoordinate]]
    energies: list[float]
    layer_map: dict[int, str]


def _parse_symbolic_z_matrix(lines_iter) -> dict[int, str]:
    """Parse the Symbolic Z-matrix section to extract layer information.

    Assumes the iterator is positioned after "Symbolic Z-matrix:".
    """
    layer_map = {}
    index = 1
    for line in lines_iter:
        line = line.strip()
        if not line or line.startswith("---"):
            break
        if line.startswith("Charge"):
            continue
        parts = line.split()
        if len(parts) >= 6 and parts[5] in ["H", "L"]:
            layer = parts[5]
            layer_map[index] = layer
            index += 1
    return layer_map


def _parse_orientation_block(
    lines_iter, layer_map: dict[int, str]
) -> list[AtomCoordinate]:
    # Skip the header lines (dashes, column names, column names continuation, dashes)
    next(lines_iter)  # dashed line
    next(lines_iter)  # columns header
    next(lines_iter)  # columns header continuation
    next(lines_iter)  # dashed line

    atoms: list[AtomCoordinate] = []
    for line in lines_iter:
        if line.strip().startswith("-"):
            break
        parts = line.split()
        if len(parts) >= 6:
            try:
                index = int(parts[0])
                atomnumber = int(parts[1])
                atomictype = int(parts[2])  # Convert to int
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5])
                atoms.append(
                    AtomCoordinate(
                        index=index,
                        atomnumber=atomnumber,
                        atomictype=atomictype,
                        coordinates=(x, y, z),
                    )
                )
            except (ValueError, IndexError):
                continue
    return atoms


def parse_logfile(log_file_path: str, only_last: bool = False) -> LogParseResult:
    """
    Parse a Gaussian 16 log file.
    Args:
        log_file_path: Path to the Gaussian log file.
        only_last: If True, only the last occurrence of each block is returned.
    - Collect every "Input orientation:" block into inputorientations.
    - Collect every "Standard orientation:" block into standardorientations.
    - Collect every energy value from "SCF Done:" lines into energies.
    """
    _input_frames: list[list[AtomCoordinate]] = []
    _standard_frames: list[list[AtomCoordinate]] = []
    energies: list[float] = []
    layer_map: dict[int, str] = {}

    energy_re = re.compile(
        r"SCF Done:\s+E\([^)]+\)\s*=\s*([+-]?\d+\.\d+(?:[DEde][+-]?\d+)?)"
    )

    with open(log_file_path, "r", encoding="utf-8") as f:
        lines_iter = iter(f)
        for line in lines_iter:
            # energies
            if "SCF Done:" in line:
                m = energy_re.search(line)
                if m:
                    val = m.group(1).replace("D", "E").replace("d", "E")
                    try:
                        energies.append(float(val))
                    except ValueError:
                        pass
                continue

            if "Symbolic Z-matrix:" in line:
                try:
                    layer_map = _parse_symbolic_z_matrix(lines_iter)
                except StopIteration:
                    break
                continue

            if "Input orientation:" in line:
                try:
                    frame = _parse_orientation_block(lines_iter, layer_map)
                    if frame:
                        _input_frames.append(frame)
                except StopIteration:
                    break
                continue

            if "Standard orientation:" in line:
                try:
                    frame = _parse_orientation_block(lines_iter, layer_map)
                    if frame:
                        _standard_frames.append(frame)
                except StopIteration:
                    break
                continue

    # The last frame should be omitted, but energy list is complete
    input_frames = _input_frames[:-1]
    standard_frames = _standard_frames[:-1]
    # keep only last frame if requested
    if only_last:
        input_frames = input_frames[-1:]
        standard_frames = standard_frames[-1:]
        energies = energies[-1:]
    logger.debug(
        f"Parsed {len(input_frames)} input frames, {len(standard_frames)} standard frames, {len(energies)} energies from {log_file_path}",
    )
    return LogParseResult(input_frames, standard_frames, energies, layer_map)


# --- Lightweight orientation-block frame selection ---------------------------
# Shared by ``extractcoords`` and ``writepdb``. Unlike ``parse_logfile`` (which
# builds ``AtomCoordinate`` objects and drops the last frame via ``[:-1]``),
# these helpers return a plain ``(atomnumber, x, y, z)`` tuple per atom, keep
# every orientation block (so ``number == 0`` is the true final structure), and
# scan lazily so huge logs stay O(atoms) in memory.

# (atomnumber, x, y, z) for a single atom in a log orientation block.
LogAtom = tuple[int, float, float, float]

# Gaussian prints geometries under one of three orientation headers. Every
# orientation block (of any kind) is counted in file order; frame numbers are
# 1-based and ``0`` selects the last one. (The Perl reference counts only
# Standard/Z-Matrix, but counting all three keeps this consistent with
# ``extractcoords`` and matches nosymm logs, which only emit "Input".)
_ORIENT_RE = re.compile(r"^\s*(?:Input|Standard|Z-Matrix)\s+orientation:")


def read_orientation_block(lines_iter) -> list[LogAtom]:
    """Read one orientation block, assuming the iterator is positioned just
    after the orientation header line. Mirrors :func:`_parse_orientation_block`
    (skip 4 header lines, then read atom rows until the closing dashed line),
    but returns lightweight ``(atomnumber, x, y, z)`` tuples.
    """
    next(lines_iter)  # dashed line
    next(lines_iter)  # column header
    next(lines_iter)  # column header continuation
    next(lines_iter)  # dashed line

    atoms: list[LogAtom] = []
    for line in lines_iter:
        if line.strip().startswith("-"):
            break
        parts = line.split()
        if len(parts) >= 6:
            try:
                atomnumber = int(parts[1])
                x, y, z = float(parts[3]), float(parts[4]), float(parts[5])
            except (ValueError, IndexError):
                continue
            atoms.append((atomnumber, x, y, z))
    return atoms


def select_frames(logfile: str, numbers) -> dict[int, list[LogAtom]]:
    """Return the atoms of each requested orientation block in ``logfile``.

    ``numbers`` is an iterable of 1-based block indices (matching the Perl
    ``-fn`` option); ``0`` selects the last block. The result maps each
    requested number to its list of atoms. The file is scanned once. If only
    positive numbers are requested the scan stops as soon as the largest one has
    been read; if ``0`` is requested the whole file is scanned while keeping only
    the most recent block, so memory stays O(atoms) even for huge logs.

    Raises:
        ValueError: if any number is negative, or a requested block does not
            exist (empty log or a number beyond the number of blocks).
    """
    wanted = list(numbers)
    for n in wanted:
        if n < 0:
            raise ValueError(f"Step number must be >= 0, got {n}")

    want_last = 0 in wanted
    positive = {n for n in wanted if n > 0}
    max_positive = max(positive) if positive else 0

    result: dict[int, list[LogAtom]] = {}
    count = 0
    last: list[LogAtom] | None = None
    with open(logfile, "r", encoding="utf-8") as f:
        lines_iter = iter(f)
        for line in lines_iter:
            if not _ORIENT_RE.match(line):
                continue
            try:
                block = read_orientation_block(lines_iter)
            except StopIteration:
                break
            if not block:
                continue
            count += 1
            if count in positive:
                result[count] = block
            last = block
            if not want_last and count >= max_positive:
                break

    if want_last:
        if last is None:
            raise ValueError(f"No orientation block found in {logfile}")
        result[0] = last

    missing = positive - result.keys()
    if missing:
        raise ValueError(
            f"Requested step {min(missing)} but only {count} orientation "
            f"block(s) found in {logfile}"
        )
    return result


def select_frame(logfile: str, number: int) -> list[LogAtom]:
    """Return the atoms of the ``number``-th orientation block in ``logfile``.

    Thin wrapper over :func:`select_frames` for the single-frame case.
    ``number`` is 1-based; ``number == 0`` selects the last block.
    """
    return select_frames(logfile, [number])[number]


def count_structures(logfile: str) -> int:
    """Count the orientation blocks (structures) in ``logfile``.

    Counts every orientation header, matching how the Perl reference derives its
    total-structure count.
    """
    with open(logfile, "r", encoding="utf-8") as f:
        return sum(1 for line in f if _ORIENT_RE.match(line))


def count_optimization_steps(logfile: str) -> int:
    """Count orientation blocks that belong to distinct optimization steps.

    When a Gaussian optimization converges it prints ``Optimization completed.``
    and then re-prints the converged geometry as one extra orientation block.
    That trailing block duplicates the last step, so it is excluded here: the
    count stops at the first ``Optimization completed.`` line. If the log has no
    such line (the job is still running), every orientation block is counted.
    """
    count = 0
    with open(logfile, "r", encoding="utf-8") as f:
        for line in f:
            if _ORIENT_RE.match(line):
                count += 1
            elif "Optimization completed." in line:
                break
    return count


@dataclass
class Oniom_values:
    """ONIOM energy data class."""

    extrapolated_energies: np.ndarray
    dipole_moments: (
        np.ndarray
    )  # shape (4,): [X, Y, Z, Tot] Debye, last-seen value only (not per-step)
    lowmodel: np.ndarray
    highmodel: np.ndarray
    lowreal: np.ndarray
    medmodel: np.ndarray
    lowmid: np.ndarray
    medmid: np.ndarray
    lowreal_model: np.ndarray


HFtoKcalmol: Final = 627.509


# --- Frequency / normal-mode parsing -----------------------------------------
# Moved here from the former ``utils_freq.py``. These reuse the shared
# ``AtomCoordinate``, ``_parse_symbolic_z_matrix`` and ``_parse_orientation_block``
# above; the per-atom ONIOM layer is looked up through ``layer_map`` (consumers
# filter High-layer atoms via ``layer_map.get(atom.index)``), so no extra layer
# field is carried on ``AtomCoordinate``.


@dataclass(frozen=True)
class LogParseResultFreq:
    """Aggregated parsed data from a Gaussian16 frequency log file.

    Same shape as :class:`LogParseResult` plus normal-mode data:

    Attributes:
        modes: Mapping of mode number to harmonic frequency (cm^-1).
        mode_vectors: Mapping of mode number to the per-atom displacement
            vectors ``[(dx, dy, dz), ...]``.
    """

    inputorientations: list[list[AtomCoordinate]]
    standardorientations: list[list[AtomCoordinate]]
    energies: list[float]
    layer_map: dict[int, str]
    modes: dict[int, float]
    mode_vectors: dict[int, list[tuple[float, float, float]]]


def _parse_mode_block(
    lines_iter, mode_number: int = 1, n_atoms: int | None = None
) -> tuple[dict[int, float], dict[int, list[tuple[float, float, float]]]]:
    """Parse a "Frequencies --" block and return ``(modes, mode_vectors)`` for
    the requested ``mode_number``. ``n_atoms`` must be provided so the atom
    displacement rows can be read.
    """
    if n_atoms is None:
        raise ValueError("n_atoms must be provided")

    modes: dict[int, float] = {}
    mode_vectors: dict[int, list[tuple[float, float, float]]] = {}

    for line in lines_iter:
        if line.strip().startswith("---"):
            break
        if line.strip().startswith("Frequencies --"):
            freqs = [float(p) for p in line.split()[2:]]
            for idx, f in enumerate(freqs, start=1):
                modes[idx] = f

            # Skip next 5 lines (Red. masses, Frc consts, etc.)
            for _ in range(5):
                next(lines_iter)

            # Skip header line starting with "Atom"
            while True:
                header_line = next(lines_iter)
                if header_line.strip().startswith("Atom"):
                    break

            # Prepare temp vectors
            temp_vectors = {idx: [] for idx in range(1, len(freqs) + 1)}

            # Parse n_atoms lines
            for _ in range(n_atoms):
                line = next(lines_iter)
                cols = line.split()
                # Extract only the columns that are present.
                for idx in range(1, len(freqs) + 1):
                    start = 2 + (idx - 1) * 3
                    try:
                        x = float(cols[start])
                        y = float(cols[start + 1])
                        z = float(cols[start + 2])
                        temp_vectors[idx].append((x, y, z))
                    except (IndexError, ValueError):
                        # No value for this mode: pad with a zero vector.
                        temp_vectors[idx].append((0.0, 0.0, 0.0))

            # Keep only the requested mode
            if mode_number not in temp_vectors:
                raise ValueError(f"Mode number {mode_number} not found in block")
            mode_vectors[mode_number] = temp_vectors[mode_number]

            return modes, mode_vectors

    return modes, {}


def parse_logfile_freq(
    log_file_path: str, only_last: bool = False, mode_number: int = 1
) -> LogParseResultFreq:
    """Parse a Gaussian16 log file for energies, orientations, and mode vectors.

    Unlike :func:`parse_logfile`, this keeps every orientation frame (it does not
    drop the last one) and stops after the first "Frequencies --" block.
    """
    input_frames: list[list[AtomCoordinate]] = []
    standard_frames: list[list[AtomCoordinate]] = []
    energies: list[float] = []
    layer_map: dict[int, str] = {}
    modes: dict[int, float] = {}
    mode_vectors: dict[int, list[tuple[float, float, float]]] = {}

    energy_re = re.compile(
        r"SCF Done:\s+E\([^)]+\)\s*=\s*([+-]?\d+\.\d+(?:[DEde][+-]?\d+)?)"
    )

    with open(log_file_path, "r", encoding="utf-8") as f:
        lines_iter = iter(f)
        for line in lines_iter:
            if "SCF Done:" in line:
                m = energy_re.search(line)
                if m:
                    val = m.group(1).upper().replace("D", "E")
                    try:
                        energies.append(float(val))
                        logger.debug(f"Parsed energy: {energies[-1]} Hartree.")
                    except ValueError:
                        logger.warning(f"Failed to parse energy from line: {line}")

            elif "Symbolic Z-matrix:" in line:
                logger.debug("Parsing Symbolic Z-matrix for layer information.")
                try:
                    layer_map = _parse_symbolic_z_matrix(lines_iter)
                    logger.debug(f"Parsed layer map for {len(layer_map)} atoms.")
                except StopIteration:
                    logger.warning("Reached end of file while parsing Z-matrix.")
                    break

            elif "Input orientation:" in line:
                logger.debug("Parsing Input orientation block.")
                try:
                    frame = _parse_orientation_block(lines_iter, layer_map)
                    if frame:
                        input_frames.append(frame)
                        logger.debug(f"Parsed input frame with {len(frame)} atoms.")
                except StopIteration:
                    break

            elif "Standard orientation:" in line:
                logger.debug("Parsing Standard orientation block.")
                try:
                    frame = _parse_orientation_block(lines_iter, layer_map)
                    if frame:
                        standard_frames.append(frame)
                        logger.debug(f"Parsed standard frame with {len(frame)} atoms.")
                except StopIteration:
                    break

            elif "Frequencies --" in line:
                logger.debug("Parsing Frequencies block for mode vectors.")
                # Determine n_atoms
                n_atoms = (
                    len(input_frames[0]) if input_frames else len(standard_frames[0])
                )
                try:
                    parsed_modes, parsed_mode_vectors = _parse_mode_block(
                        lines_iter, mode_number=mode_number, n_atoms=n_atoms
                    )
                    modes.update(parsed_modes)
                    mode_vectors.update(parsed_mode_vectors)
                    logger.debug(
                        f"Parsed modes: {list(parsed_modes.keys())} with vectors."
                    )
                except StopIteration:
                    logger.warning("Reached end of file while parsing mode vectors.")
                    break
                break  # only first Frequencies block

    # keep only last frame if requested
    if only_last:
        input_frames = input_frames[-1:]
        standard_frames = standard_frames[-1:]
        energies = energies[-1:]

    logger.debug(
        f"Parsed {len(input_frames)} input frames, {len(standard_frames)} standard "
        f"frames, {len(energies)} energies from {log_file_path}"
    )

    return LogParseResultFreq(
        input_frames, standard_frames, energies, layer_map, modes, mode_vectors
    )
