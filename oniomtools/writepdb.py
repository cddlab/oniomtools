import argparse
import re
from pathlib import Path

from loguru import logger

from oniomtools.log import log_setup
from oniomtools.utils import (
    LogAtom,
    add_version_option,
    atomnumber_to_symbol,
    count_optimization_steps,
    select_frames,
)

_ATOM_REC = ("ATOM", "HETATM")

# PDB coordinate columns (0-indexed): X=30:38, Y=38:46, Z=46:54.
_COORD_START = 30
_COORD_END = 54


def parse_step_spec(spec: str) -> list[int]:
    """Parse the ``-n`` value into a list of 1-based step numbers.

    ``"3"`` -> ``[3]``; ``"0"`` -> ``[0]`` (last step); ``"1-3"`` -> ``[1, 2, 3]``.
    A range requires ``start >= 1`` and ``end >= start``.

    Raises:
        ValueError: on a malformed spec or an invalid range.
    """
    spec = spec.strip()
    m = re.fullmatch(r"(\d+)-(\d+)", spec)
    if m:
        start, end = int(m.group(1)), int(m.group(2))
        if start < 1:
            raise ValueError(f"Range start must be >= 1, got {start} in '{spec}'")
        if end < start:
            raise ValueError(f"Range end must be >= start in '{spec}'")
        return list(range(start, end + 1))
    if re.fullmatch(r"\d+", spec):
        return [int(spec)]
    raise ValueError(f"Invalid step specification: '{spec}' (use N, 0, or A-B)")


def parse_omit_spec(spec: str) -> list[int]:
    """Parse the ``-m``/``--omit`` value into a list of 1-based step numbers.

    ``"7,17"`` -> ``[7, 17]``. Whitespace around each value is ignored.
    Duplicates are preserved (the caller de-duplicates via a set).

    Raises:
        ValueError: on an empty field, a non-integer token, or a value < 1.
    """
    result: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not re.fullmatch(r"\d+", token):
            raise ValueError(
                f"Invalid omit specification: '{spec}' "
                "(use comma-separated positive integers, e.g. 7,17)"
            )
        value = int(token)
        if value < 1:
            raise ValueError(f"Omit step must be >= 1, got {value} in '{spec}'")
        result.append(value)
    return result


def _is_atom_record(line: str) -> bool:
    return line.startswith(_ATOM_REC)


def _is_bare_end(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("END") and not stripped.startswith("ENDMDL")


def _replace_pdb_coords(line: str, x: float, y: float, z: float) -> str:
    """Return the PDB record with columns 31-54 replaced by ``x/y/z`` as
    ``%8.3f`` (rounds to 3 decimals). Everything before column 31 and from
    column 55 on (occupancy, B-factor, element) is preserved, as is the EOL.
    """
    body = line.rstrip("\r\n")
    eol = line[len(body) :]
    if len(body) < _COORD_END:
        body = body.ljust(_COORD_END)
    coords = f"{x:8.3f}{y:8.3f}{z:8.3f}"
    return body[:_COORD_START] + coords + body[_COORD_END:] + eol


def _warn_element_mismatches(
    lines: list[str], atom_indices: list[int], frame: list[LogAtom]
) -> None:
    """Warn (non-fatal) when the template element column disagrees with the log
    atomic number, mirroring the Perl sanity check.
    """
    for pos, (i, atom) in enumerate(zip(atom_indices, frame, strict=True), start=1):
        body = lines[i].rstrip("\r\n")
        template_element = body[76:78].strip().upper() if len(body) > 76 else ""
        if not template_element:
            continue
        log_element = atomnumber_to_symbol(atom[0]).upper()
        if template_element != log_element:
            logger.warning(
                f"Element mismatch at atom {pos}: template '{template_element}' "
                f"vs log '{log_element}'"
            )


def _render_model_body(body: list[str], frame: list[LogAtom]) -> list[str]:
    """Render a template body for one model: replace coordinates on atom
    records with ``frame`` (in order), keep non-atom lines (e.g. TER), and drop
    bare ``END`` lines (the caller emits a single ``END`` at the very end).
    """
    out: list[str] = []
    ai = 0
    for line in body:
        if _is_atom_record(line):
            _, x, y, z = frame[ai]
            out.append(_replace_pdb_coords(line, x, y, z))
            ai += 1
        elif _is_bare_end(line):
            continue
        else:
            out.append(line)
    return out


def extract_to_pdb(logfile: str, template: str, output: str, steps: list[int]) -> None:
    """Write ``output`` from PDB ``template`` with coordinates from ``steps`` of
    ``logfile``. A single step yields a plain PDB (template preserved verbatim
    except coordinates); multiple steps yield a multi-model PDB.

    Raises:
        ValueError: if the template has no atom records, or a template/log
            atom-count mismatch, or an invalid step (via :func:`select_frames`).
    """
    lines = Path(template).read_text().splitlines(keepends=True)
    atom_indices = [i for i, line in enumerate(lines) if _is_atom_record(line)]
    if not atom_indices:
        raise ValueError(f"No ATOM/HETATM records found in template {template}")

    frames = select_frames(logfile, steps)

    logger.debug("Gaussian out file is {}", logfile)
    logger.debug("PDB template file is {}", template)
    logger.debug("Output PDB file is {}", output)
    logger.debug("There are {} atoms in the PDB template.", len(atom_indices))
    logger.opt(lazy=True).debug(
        "There are {} optimization steps in {}.",
        lambda: count_optimization_steps(logfile),
        lambda: logfile,
    )

    for step in steps:
        if len(frames[step]) != len(atom_indices):
            raise ValueError(
                f"Atom count mismatch: template has {len(atom_indices)} atoms "
                f"but log step {step} has {len(frames[step])} atoms"
            )

    # Element sanity check against the first requested step (warnings only).
    _warn_element_mismatches(lines, atom_indices, frames[steps[0]])

    if len(steps) == 1:
        frame = frames[steps[0]]
        out: list[str] = []
        ai = 0
        for line in lines:
            if _is_atom_record(line):
                _, x, y, z = frame[ai]
                out.append(_replace_pdb_coords(line, x, y, z))
                ai += 1
            else:
                out.append(line)
        Path(output).write_text("".join(out))
        return

    # Multi-model: preamble (before first atom) once, then one MODEL per step,
    # then a single trailing END.
    first = atom_indices[0]
    preamble = lines[:first]
    body = lines[first:]
    parts: list[str] = list(preamble)
    for model_no, step in enumerate(steps, start=1):
        parts.append(f"MODEL     {model_no:>4}\n")
        parts.extend(_render_model_body(body, frames[step]))
        parts.append("ENDMDL\n")
    parts.append("END\n")
    Path(output).write_text("".join(parts))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="oniomtools writepdb",
        description=(
            "Write a PDB from a template with coordinates taken from Gaussian "
            "log optimization step(s)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--inputlog",
        required=True,
        help="Gaussian log file to read the optimized coordinates from.",
    )
    parser.add_argument(
        "-t",
        "--template",
        required=True,
        help="Template PDB whose ATOM/HETATM coordinates will be updated.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output PDB file path.",
    )
    parser.add_argument(
        "-n",
        "--number",
        default=None,
        help="Step to extract: N (1-based), 0 (last), or A-B for a range "
        "(multi-model PDB). If omitted, all steps 1..N in the log are written.",
    )
    parser.add_argument(
        "-m",
        "--omit",
        default=None,
        help="Comma-separated 1-based step numbers to omit (e.g. 7,17). "
        "Each must exist within the selected steps, otherwise an error is "
        "raised before the log is scanned.",
    )
    parser.add_argument(
        "-r",
        "--reverse",
        action="store_true",
        help="Reverse the order in which the selected steps are written "
        "(e.g. -n 1-3 -r writes step 3, 2, 1).",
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
    if args.number is None:
        n = count_optimization_steps(args.inputlog)
        if n == 0:
            raise ValueError(f"No orientation block found in {args.inputlog}")
        steps = list(range(1, n + 1))
        logger.debug("No -n given; writing all {} optimization step(s) 1..{}.", n, n)
    else:
        steps = parse_step_spec(args.number)
    if args.omit:
        omit_set = set(parse_omit_spec(args.omit))
        missing = sorted(omit_set - set(steps))
        if missing:
            raise ValueError(
                f"Cannot omit step(s) {missing}: not in the selected steps "
                f"{steps[0]}..{steps[-1]}"
            )
        logger.debug("Omitting step(s) {} from the output.", sorted(omit_set))
        steps = [s for s in steps if s not in omit_set]
        if not steps:
            raise ValueError("All selected steps were omitted; nothing to write.")
        logger.debug("Writing {} step(s) after omission: {}.", len(steps), steps)
    if args.reverse:
        steps = steps[::-1]
    extract_to_pdb(args.inputlog, args.template, args.output, steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
