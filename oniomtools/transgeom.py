import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class _AtomKey:
    resname: str
    resid: int
    atomname: str


@dataclass
class _OnbAtom:
    key: _AtomKey
    x: float
    y: float
    z: float


def _parse_onb(filepath: str | Path) -> list[_OnbAtom]:
    atoms: list[_OnbAtom] = []
    with open(filepath) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 9:
                continue
            atoms.append(
                _OnbAtom(
                    key=_AtomKey(
                        resname=parts[7],
                        resid=int(parts[8]),
                        atomname=parts[6],
                    ),
                    x=float(parts[2]),
                    y=float(parts[3]),
                    z=float(parts[4]),
                )
            )
    return atoms


def _parse_gjf(filepath: str | Path) -> tuple[list[str], int, int]:
    """Parse gjf, returning (lines, coord_start, coord_end).

    coord_start: index of first coordinate line (line after charge/multiplicity)
    coord_end: index of blank line terminating the coordinate block
    """
    lines = Path(filepath).read_text().splitlines(keepends=True)
    coord_start: int | None = None
    for i, line in enumerate(lines):
        if re.match(r"^-?\d+\s+\d+", line):
            coord_start = i + 1
            break
    if coord_start is None:
        raise ValueError(f"Could not find charge/multiplicity line in {filepath}")

    coord_end = len(lines)
    for i in range(coord_start, len(lines)):
        if not lines[i].strip():
            coord_end = i
            break

    return lines, coord_start, coord_end


_COORD_RE = re.compile(r"^(\S+\s+\S+\s+)(\S+)(\s+)(\S+)(\s+)(\S+)(.*)")


def _update_line_coords(line: str, x: float, y: float, z: float) -> str:
    eol = line[len(line.rstrip("\r\n")) :]
    m = _COORD_RE.match(line.rstrip("\r\n"))
    if not m:
        return line

    def _rjust(val: float, orig: str) -> str:
        return f"{val:.6f}".rjust(len(orig))

    return (
        m.group(1)
        + _rjust(x, m.group(2))
        + m.group(3)
        + _rjust(y, m.group(4))
        + m.group(5)
        + _rjust(z, m.group(6))
        + m.group(7)
        + eol
    )


def transgeom(
    partgjf: str | Path,
    partonb: str | Path,
    fullgjf: str | Path,
    fullonb: str | Path,
    output: str | Path,
    tol: float = 1e-8,
) -> None:
    """Transfer coordinate changes from a partial gjf to the full gjf.

    Detects atoms whose coordinates differ between partonb and partgjf,
    then applies those updated coordinates to the matching atoms in fullgjf.
    Atoms present in part but absent in full (e.g. capping H) are silently
    skipped.

    Atom matching uses (resname, resid, atomname) from the onb files.
    """
    part_onb = _parse_onb(partonb)
    part_lines, part_start, part_end = _parse_gjf(partgjf)
    part_coord_lines = [
        line for line in part_lines[part_start:part_end] if line.strip()
    ]

    changed: dict[_AtomKey, tuple[float, float, float]] = {}
    for gjf_line, onb_atom in zip(part_coord_lines, part_onb, strict=True):
        m = re.match(r"^\S+\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)", gjf_line)
        if not m:
            continue
        gx, gy, gz = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if (
            abs(gx - onb_atom.x) > tol
            or abs(gy - onb_atom.y) > tol
            or abs(gz - onb_atom.z) > tol
        ):
            changed[onb_atom.key] = (gx, gy, gz)

    full_onb = _parse_onb(fullonb)
    full_lines, full_start, full_end = _parse_gjf(fullgjf)

    full_coord_indices = [
        i for i in range(full_start, full_end) if full_lines[i].strip()
    ]
    key_to_idx: dict[_AtomKey, int] = {
        atom.key: idx for atom, idx in zip(full_onb, full_coord_indices, strict=True)
    }

    result = list(full_lines)
    for key, (x, y, z) in changed.items():
        if key in key_to_idx:
            i = key_to_idx[key]
            result[i] = _update_line_coords(result[i], x, y, z)

    Path(output).write_text("".join(result))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transfer geometry changes from a partial gjf to the full gjf"
    )
    parser.add_argument(
        "-pg",
        "--partgjf",
        required=True,
        help="Partial gjf file (contains updated coordinates)",
    )
    parser.add_argument(
        "-po",
        "--partonb",
        required=True,
        help="Partial onb file (original coordinates + residue info)",
    )
    parser.add_argument(
        "-fg",
        "--fullgjf",
        required=True,
        help="Full gjf file to update",
    )
    parser.add_argument(
        "-fo",
        "--fullonb",
        required=True,
        help="Full onb file (residue info for atom matching)",
    )
    parser.add_argument("-o", "--output", required=True, help="Output gjf file path")
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-8,
        help="Tolerance for detecting coordinate changes",
    )
    args = parser.parse_args()

    transgeom(
        partgjf=args.partgjf,
        partonb=args.partonb,
        fullgjf=args.fullgjf,
        fullonb=args.fullonb,
        output=args.output,
        tol=args.tol,
    )


if __name__ == "__main__":
    main()
