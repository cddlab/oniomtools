"""Write a Gaussian ONIOM ``.gjf`` from a template, swapping in the
coordinates of one optimization step read from a log file.

Port of the Perl ``oniomlog -oi -t <template> -i <log> -fn <n> -fo <out>``
mode (``ESPT::Oniominput::digest``). Only the x/y/z columns of the template's
coordinate section are replaced; everything else (route section, charges/
multiplicities, atom spec, freeze flags, ONIOM layer, link atoms,
connectivity, force-field parameters) is preserved verbatim.

Unlike the Perl version -- which splices the raw log strings with fixed
whitespace gaps and therefore misaligns columns whenever a sign appears -- the
output here re-aligns the coordinate columns into fixed-width fields so they
line up regardless of the template's original spacing.
"""

import argparse
import re
from pathlib import Path

from loguru import logger

from oniomtools.log import log_setup
from oniomtools.utils import (
    add_version_option,
    atomnumber_to_symbol,
    count_structures,
    select_frame,
)

# ``select_frame`` is re-exported from :mod:`oniomtools.utils` (shared with
# ``writepdb``). It is imported above and kept in this module's namespace so
# ``from oniomtools.extractcoords import select_frame`` keeps working.
__all__ = ["extract_coords", "select_frame", "main"]

# Template atom line: "<elem-type-charge> <freeze> <x> <y> <z> <layer>[ <link>]".
# The atom spec's embedded charge sign is safe here because it is joined by '-'
# with no whitespace, so it is captured wholesale as the first token.
_ATOM_LINE_RE = re.compile(r"^\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)(.*)$", re.DOTALL)


def _emit_debug_info(
    template: str, logfile: str, output: str, number: int, natoms: int
) -> None:
    """Emit the Perl-style ``oniomlog -oi`` debug report via ``logger.debug``.

    The total-structure line requires a full pass over the log, so it is logged
    with ``opt(lazy=True)``: the count is only computed when a DEBUG sink is
    active, keeping the default (WARNING) path free of the extra scan.
    """
    logger.debug("Gaussian out file is {}", logfile)
    logger.debug(
        "Gaussian oniom input file {} is used as template input file.", template
    )
    logger.debug("Gaussian oniom new input file is {}.", output)
    if number == 0:
        logger.debug("The last structure will be taken from log file.")
    else:
        logger.debug("Structure No. {} will be taken from log file.", number)
    logger.debug("There are {} atoms in LOG file.", natoms)
    logger.opt(lazy=True).debug(
        "There are {} structures in {}.",
        lambda: count_structures(logfile),
        lambda: logfile,
    )


def _find_coord_block(lines: list[str]) -> tuple[int, int]:
    """Return (start, end) line indices of the coordinate block.

    ``start`` is the first atom line (the line after the charge/multiplicity
    line); ``end`` is the terminating blank line. Same detection approach as
    ``transgeom._parse_gjf``.
    """
    coord_start: int | None = None
    for i, line in enumerate(lines):
        if re.match(r"^-?\d+\s+\d+", line):
            coord_start = i + 1
            break
    if coord_start is None:
        raise ValueError("Could not find charge/multiplicity line in template")

    coord_end = len(lines)
    for i in range(coord_start, len(lines)):
        if not lines[i].strip():
            coord_end = i
            break
    return coord_start, coord_end


def _rewrite_atom_line(
    line: str, x: float, y: float, z: float, triad_width: int
) -> str:
    """Rewrite one template atom line with new x/y/z in aligned fixed-width
    columns, preserving the atom spec, freeze flag, ONIOM layer, and any
    trailing link-atom text. Returns the line unchanged if it does not parse.
    """
    eol = line[len(line.rstrip("\r\n")) :]
    m = _ATOM_LINE_RE.match(line.rstrip("\r\n"))
    if m is None:
        return line
    triad, freeze, rest = m.group(1), m.group(2), m.group(6).strip()
    tail = f" {rest}" if rest else ""
    return (
        f" {triad:<{triad_width}} {freeze:>2}   "
        f"{x:>12.06f}  {y:>12.06f}  {z:>12.06f}{tail}{eol}"
    )


def extract_coords(template: str, logfile: str, number: int, output: str) -> None:
    """Write ``output`` from ``template`` with coordinates from step ``number``
    of ``logfile``. Non-coordinate lines are copied verbatim.

    Raises:
        ValueError: on a missing coordinate block, a template/log atom-count
            mismatch, or an invalid ``number`` (via :func:`select_frame`).
    """
    lines = Path(template).read_text().splitlines(keepends=True)
    coord_start, coord_end = _find_coord_block(lines)
    atom_indices = [i for i in range(coord_start, coord_end) if lines[i].strip()]

    frame = select_frame(logfile, number)
    _emit_debug_info(template, logfile, output, number, len(frame))
    if len(atom_indices) != len(frame):
        raise ValueError(
            f"Atom count mismatch: template has {len(atom_indices)} atoms but "
            f"log step has {len(frame)} atoms"
        )

    triad_width = max(
        len(_ATOM_LINE_RE.match(lines[i].rstrip("\r\n")).group(1))  # type: ignore[union-attr]
        for i in atom_indices
    )

    for atom_pos, (i, (atomnumber, x, y, z)) in enumerate(
        zip(atom_indices, frame, strict=True), start=1
    ):
        m = _ATOM_LINE_RE.match(lines[i].rstrip("\r\n"))
        if m is None:
            continue
        template_element = m.group(1).split("-")[0].upper()
        log_element = atomnumber_to_symbol(atomnumber).upper()
        if template_element != log_element:
            logger.warning(
                f"Element mismatch at atom {atom_pos}: "
                f"template '{template_element}' vs log '{log_element}'"
            )
        lines[i] = _rewrite_atom_line(lines[i], x, y, z, triad_width)

    Path(output).write_text("".join(lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="oniomtools extractcoords",
        description=(
            "Write a gjf from a template with coordinates taken from a "
            "Gaussian log optimization step."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-t",
        "--template",
        required=True,
        help="Template ONIOM .gjf whose coordinate section will be updated.",
    )
    parser.add_argument(
        "-i",
        "--inputlog",
        required=True,
        help="Gaussian log file to read the optimized coordinates from.",
    )
    parser.add_argument(
        "-n",
        "--number",
        type=int,
        default=0,
        help="Optimization step number to extract (1-based; 0 = last step).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output .gjf file path.",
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
    add_version_option(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_setup(level=args.loglevel)
    extract_coords(args.template, args.inputlog, args.number, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
