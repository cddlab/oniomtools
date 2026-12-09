#!/usr/bin/env python3
"""Extract Input orientation frames from Gaussian log and save as XYZ format.

Each frame is saved as a separate XYZ file with element symbols derived from atomic numbers.
Optionally filter to extract only high-layer (QM) atoms from an ONIOM calculation.

使い方:$ uv run  oniomtools/extract_QM.py -i 54_frame_MD_OPT_1point7_restart.log -s qm_trajectory.xyz -t 54_frame_MD_OPT_1point7_restart.gjf
"""

import re
import sys
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path
from typing import Optional

from oniomtools.utils import atomnumber_to_symbol, parse_logfile


def extract_frames_to_xyz(
    log_path: str,
    out_path: str,
    frame_index: Optional[int] = None,
    qm_indices: Optional[set[int]] = None,
    trajectory_format: bool = False,
) -> None:
    """Extract Input orientation frames from log and save as XYZ format.

    If frame_index is None, all frames are saved to a single multi-frame XYZ file.
    If frame_index is specified, only that frame is saved.
    If qm_indices is provided, only atoms with indices in that set are included.

    Args:
        log_path: Path to Gaussian log file.
        out_path: Output path. If directory, saves frames individually.
                 If file path, saves all frames to one file (or single frame if frame_index specified).
        frame_index: Optional frame index to extract (0-based). If None, extract all frames.
        qm_indices: Optional set of 1-based atom indices to include (QM layer). If None, include all.
        trajectory_format: If True, use trajectory.xyz format (Frame N, Energy XXX Ha).

    Raises:
        ValueError: If log file has no input orientations or frame_index is out of range.
    """
    parsed = parse_logfile(log_path)
    if not parsed.inputorientations:
        raise ValueError(f"No Input orientation blocks found in {log_path}")

    frames = parsed.inputorientations
    energies = parsed.energies

    # determine output mode
    out_path_obj = Path(out_path)
    is_dir = out_path_obj.is_dir() or (
        not out_path_obj.suffix and out_path_obj.parent.is_dir()
    )

    if frame_index is not None:
        # single frame extraction
        try:
            frame = frames[frame_index]
        except IndexError as exc:
            raise ValueError(
                f"Frame index {frame_index} out of range; found {len(frames)} frames"
            ) from exc

        energy = energies[frame_index] if frame_index < len(energies) else None
        xyz_lines = _frame_to_xyz_lines(
            frame,
            qm_indices=qm_indices,
            frame_num=frame_index + 1,
            energy=energy,
            trajectory_format=trajectory_format,
        )
        if is_dir:
            # save to directory with filename derived from frame index
            out_file = out_path_obj / f"frame_{frame_index:04d}.xyz"
        else:
            out_file = out_path_obj

        out_file.write_text("\n".join(xyz_lines) + "\n")
        print(f"Wrote frame {frame_index} to {out_file}")
    else:
        # all frames extraction
        if is_dir:
            # save each frame to separate file
            out_path_obj.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(frames):
                energy = energies[i] if i < len(energies) else None
                xyz_lines = _frame_to_xyz_lines(
                    frame,
                    qm_indices=qm_indices,
                    frame_num=i + 1,
                    energy=energy,
                    trajectory_format=trajectory_format,
                )
                out_file = out_path_obj / f"frame_{i:04d}.xyz"
                out_file.write_text("\n".join(xyz_lines) + "\n")
            print(f"Wrote {len(frames)} frames to {out_path_obj}/")
        else:
            # append all frames to single file (multi-frame XYZ or trajectory format)
            all_lines = []
            for i, frame in enumerate(frames):
                energy = energies[i] if i < len(energies) else None
                xyz_lines = _frame_to_xyz_lines(
                    frame,
                    qm_indices=qm_indices,
                    frame_num=i + 1,
                    energy=energy,
                    trajectory_format=trajectory_format,
                )
                all_lines.extend(xyz_lines)

            out_path_obj.parent.mkdir(parents=True, exist_ok=True)
            out_path_obj.write_text("\n".join(all_lines) + "\n")
            print(f"Wrote {len(frames)} frames to {out_path_obj}")


def _frame_to_xyz_lines(
    frame,
    qm_indices: Optional[set[int]] = None,
    frame_num: int = 1,
    energy: Optional[float] = None,
    trajectory_format: bool = False,
) -> list[str]:
    """Convert a single frame (list of AtomCoordinate) to XYZ format lines.

    Args:
        frame: List of AtomCoordinate objects.
        qm_indices: Optional set of 1-based atom indices to include. If None, include all.
        frame_num: Frame number (1-based) for output.
        energy: Energy value (Hartree) to include in comment line if provided.
        trajectory_format: If True, use "Frame N, Energy XXX Ha" format; else use "Extracted from Gaussian log".

    Returns list of lines suitable for XYZ file (without trailing newline).
    """
    lines = []

    # filter atoms if qm_indices specified
    if qm_indices:
        atoms = [atom for atom in frame if atom.index in qm_indices]
    else:
        atoms = frame

    # header: number of atoms
    lines.append(str(len(atoms)))

    # comment line
    if trajectory_format and energy is not None:
        lines.append(f"Frame {frame_num}, Energy {energy:.10f} Ha")
    else:
        lines.append("Extracted from Gaussian log")

    # atom lines: element_symbol x y z
    for atom in atoms:
        symbol = atomnumber_to_symbol(atom.atomnumber)
        x, y, z = atom.coordinates
        lines.append(f"{symbol} {x:.6f} {y:.6f} {z:.6f}")

    return lines


def _extract_qm_indices_from_gjf(gjf_path: str) -> set[int]:
    """Extract QM layer atom indices from ONIOM GJF file.

    ONIOM format marks QM atoms with 'H' (high layer) at the end of the coordinate line.
    Returns a set of 1-based atom indices (as they appear in the log file).

    Args:
        gjf_path: Path to .gjf file.

    Returns:
        Set of 1-based atom indices marked as high layer (QM).

    Raises:
        ValueError: If no coordinate block found or file format unexpected.
    """
    with open(gjf_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    qm_indices = set()
    in_coord_block = False
    coord_index = 1  # 1-based indexing

    for line in lines:
        stripped = line.strip()

        # skip empty lines and headers
        if not stripped or stripped.startswith("%") or stripped.startswith("#"):
            continue

        # detect start of coordinate block (after blank line following header)
        if not in_coord_block and re.match(r"^-?\d+\s+\d+", stripped):
                in_coord_block = True
            continue

        # detect end of coordinate block (blank line after coordinates)
        if in_coord_block and not stripped:
            break

        # parse coordinate lines
        if in_coord_block:
            # ONIOM format: atom_type x y z [layer]
            # where layer is 'H' (high/QM) or 'L' (low/MM)
            parts = stripped.split()
            if len(parts) >= 4:
                # check if line ends with H (QM layer marker)
                if parts[-1].upper() == "H":
                    qm_indices.add(coord_index)
                coord_index += 1

    if not qm_indices:
        raise ValueError(f"No QM (high-layer) atoms found in {gjf_path}")

    return qm_indices


def main():
    parser = ArgumentParser(
        description="Extract Input orientation frames from Gaussian log and save as XYZ format",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input-log",
        required=True,
        help="Path to Gaussian log file",
    )

    parser.add_argument(
        "-s",
        "--out-name",
        required=True,
        help="Output path (file or directory)",
    )
    parser.add_argument(
        "-f",
        "--frame",
        type=int,
        default=None,
        help="Extract only this frame index (0-based). If not specified, extract all frames.",
    )
    parser.add_argument(
        "-t",
        "--template-gjf",
        default=None,
        help="Path to ONIOM GJF file (to extract QM layer atoms)",
    )
    parser.add_argument(
        "-q",
        "--qm-only",
        action="store_true",
        help="Extract only QM (high-layer) atoms. Requires --template-gjf.",
    )
    parser.add_argument(
        "-tf",
        "--trajectory-format",
        action="store_true",
        help="Use trajectory.xyz format (Frame N, Energy XXX Ha) instead of simple XYZ.",
    )
    args = parser.parse_args()

    qm_indices = None
    if args.qm_only:
        if not args.template_gjf:
            print("Error: --qm-only requires --template-gjf", file=sys.stderr)
            raise SystemExit(1)
        try:
            qm_indices = _extract_qm_indices_from_gjf(args.template_gjf)
            print(
                f"Extracted {len(qm_indices)} QM layer atoms from {args.template_gjf}"
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            raise SystemExit(1) from e

    try:
        extract_frames_to_xyz(
            args.input_log,
            args.out_name,
            frame_index=args.frame,
            qm_indices=qm_indices,
            trajectory_format=args.trajectory_format,
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()
