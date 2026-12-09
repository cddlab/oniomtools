#!/usr/bin/env python3
# %%
import argparse
import textwrap
from pathlib import Path

import numpy as np
from loguru import logger

from oniomtools.log import log_setup
from oniomtools.utils import AtomCoordinate, atomnumber_to_symbol, parse_logfile


def kabsch_rotation(
    P: np.ndarray, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the optimal rotation matrix using Kabsch algorithm.

    Args:
        P: Reference coordinates (N x 3)
        Q: Coordinates to align (N x 3)

    Returns:
        Tuple of (rotation_matrix, centroid_P, centroid_Q)
        - rotation_matrix: 3x3 matrix that best aligns Q to P
        - centroid_P: centroid of reference coordinates
        - centroid_Q: centroid of coordinates to align
    """
    # Center both sets of coordinates
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)

    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # Compute covariance matrix
    H = Q_centered.T @ P_centered

    # SVD
    U, S, Vt = np.linalg.svd(H)

    # Calculate rotation matrix
    R = Vt.T @ U.T

    # Ensure proper rotation (det(R) = 1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    return R, centroid_P, centroid_Q


def calculate_rmsd(
    frame1: list[AtomCoordinate],
    frame2: list[AtomCoordinate],
    reference_indices: list[int],
) -> float:
    """
    Calculate RMSD between two frames using specified reference atoms.

    Args:
        frame1: First frame as a list of AtomCoordinate.
        frame2: Second frame as a list of AtomCoordinate.
        reference_indices: List of atom indices (1-based) to use for RMSD calculation.

    Returns:
        RMSD value as a float.
    """
    ref_indices_0based = [idx - 1 for idx in reference_indices]

    coords1 = np.array([frame1[i].coordinates for i in ref_indices_0based])
    coords2 = np.array([frame2[i].coordinates for i in ref_indices_0based])

    rmsd = np.sqrt(np.mean(np.sum((coords1 - coords2) ** 2, axis=1)))
    return rmsd


def fitting(
    frames: list[list[AtomCoordinate]], reference_indices: list[int]
) -> list[list[AtomCoordinate]]:
    """
    Align all frames to the first frame using specified reference atoms.

    This function performs rigid body alignment (translation + rotation) to
    superimpose all frames onto the first frame, minimizing RMSD for the
    specified reference atoms.

    Args:
        frames: List of frames, where each frame is a list of AtomCoordinate.
        reference_indices: List of atom indices (1-based) to use for alignment.
                          These atoms will be used to calculate the optimal
                          rotation and translation.

    Returns:
        List of aligned frames with the same structure as input.

    Example:
        >>> result = parse_logfile("data.log")
        >>> # Align using atoms 1, 5, 10, 15
        >>> aligned = fitting(result.standardorientations, [1, 5, 10, 15])
    """
    if not frames:
        logger.warning("No frames provided for fitting")
        return []

    if len(frames) < 1:
        logger.warning("At least one frame is required")
        return frames

    # Validate reference indices
    n_atoms = len(frames[0])
    for idx in reference_indices:
        if idx < 1 or idx > n_atoms:
            raise ValueError(f"Reference index {idx} out of range (1-{n_atoms})")

    logger.info(
        f"Fitting {len(frames)} frames using {len(reference_indices)} reference atoms: {reference_indices}"
    )

    # Extract reference coordinates from the first frame (0-based indexing)
    ref_indices_0based = [idx - 1 for idx in reference_indices]
    reference_frame = frames[0]

    # Reference coordinates for alignment
    ref_coords = np.array([reference_frame[i].coordinates for i in ref_indices_0based])

    aligned_frames = []

    for frame_idx, frame in enumerate(frames):
        # Extract all coordinates from current frame
        all_coords = np.array([atom.coordinates for atom in frame])

        # Extract reference atom coordinates from current frame
        current_ref_coords = all_coords[ref_indices_0based]

        # Calculate optimal rotation and translation
        R, centroid_ref, centroid_cur = kabsch_rotation(ref_coords, current_ref_coords)

        # Apply transformation: translate to origin, rotate, translate to reference
        transformed_coords = (all_coords - centroid_cur) @ R.T + centroid_ref

        # Create new frame with transformed coordinates
        aligned_frame = []
        for i, atom in enumerate(frame):
            new_coord = AtomCoordinate(
                index=atom.index,
                atomnumber=atom.atomnumber,
                atomictype=atom.atomictype,
                coordinates=tuple(transformed_coords[i]),
            )
            aligned_frame.append(new_coord)

        aligned_frames.append(aligned_frame)

        if frame_idx == 0:
            logger.debug(f"Frame {frame_idx + 1}: Reference frame (no transformation)")
        else:
            rmsd = calculate_rmsd(reference_frame, aligned_frame, reference_indices)
            logger.debug(f"Frame {frame_idx + 1}: RMSD = {rmsd:.6f} Å")

    logger.info(f"Successfully aligned {len(aligned_frames)} frames")
    return aligned_frames


def write_xyz_with_energies(
    frames: list[list[AtomCoordinate]],
    energies: list[float],
    file_path: str,
) -> None:
    """
    Write frames to an XYZ file with energy information in comments.

    Args:
        frames: List of frames, where each frame is a list of AtomCoordinate.
        energies: List of SCF energies corresponding to each frame.
        file_path: Path to the output XYZ file.
    Expected XYZ format:
        <number of atoms>
        <optional comment line>
        <atom symbol> <x> <y> <z>
        ...
        e.g.
        26
        Frame 1, Energy {energy}
        S     -2.413247    -0.096192     0.519187
        C     -2.995563    -0.800698    -1.042967
        H     -3.989069    -0.408396    -1.264242
        ...
        ...
        26
        Frame 2, Energy {energy}
        S     -2.230457    -0.123141     0.537083
        C     -2.849991    -0.812384    -1.014771
        H     -3.865284    -0.448684    -1.177021
        ...
        ...
    """
    with open(file_path, "w", encoding="utf-8") as f:
        for frame_idx, frame in enumerate(frames):
            f.write(f"{len(frame)}\n")

            # Write energy if available
            if frame_idx < len(energies):
                f.write(
                    f"Frame {frame_idx + 1}, Energy {energies[frame_idx]:.10f} Ha\n"
                )
            else:
                f.write(f"Frame {frame_idx + 1}\n")

            for atom in frame:
                symbol = atomnumber_to_symbol(atom.atomnumber)
                x, y, z = atom.coordinates
                f.write(f"{symbol:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")

    logger.info(f"Wrote {len(frames)} frames to {file_path}")


def process_log_files(
    input_files: list[str],
    reverse_files: list[str],
    last_files: list[str],
) -> tuple[list[list[AtomCoordinate]], list[float]]:
    """
    Process multiple log files and concatenate frames.

    Args:
        input_files: List of input log file paths.
        reverse_files: List of file paths to reverse frame order.
        last_files: List of file paths to use only last frame.

    Returns:
        Tuple of (all_frames, all_energies) where frames are concatenated from all input files.
    """
    all_frames = []
    all_energies = []

    for input_file in input_files:
        # Check if file exists
        if not Path(input_file).exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        # Determine if only_last should be used
        only_last = input_file in last_files

        logger.info(f"Keep the last frame from {input_file} (only_last={only_last})")

        # Parse the log file
        result = parse_logfile(input_file, only_last=only_last)

        # Use standard orientations if available, otherwise use input orientations
        frames = (
            result.standardorientations
            if result.standardorientations
            else result.inputorientations
        )
        energies = result.energies

        if not frames:
            logger.warning(f"No frames found in {input_file}, skipping.")
            continue

        # Apply reverse if requested
        if input_file in reverse_files:
            logger.info(f"Reversing frame order for {input_file}")
            frames = frames[::-1]
            energies = result.energies[::-1]

        # Concatenate frames and energies
        all_frames.extend(frames)
        all_energies.extend(energies)
        logger.debug(
            f"Added {len(energies)} energies from {input_file} (total: {len(all_energies)})"
        )
        logger.debug(
            f"Added {len(frames)} frames from {input_file} (total: {len(all_frames)})"
        )

    return all_frames, all_energies


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Fit and align molecular trajectories from Gaussian16 log files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
    Examples:
    # Process single log file
    %(prog)s -i R_lig_reactant.log -o output.xyz

    # Process multiple log files
    %(prog)s -i R_lig_reactant.log R_lig_ts.log R_lig_product.log -o trajectory.xyz

    # Reverse frames from specific file
    %(prog)s -i file1.log file2.log -o output.xyz -r file1.log

    # Use only last frame from specific file
    %(prog)s -i file1.log file2.log file3.log -o output.xyz -l file2.log

    # Combine options
    %(prog)s -i file1.log file2.log file3.log -o output.xyz -r file1.log -l file3.log
            """,
        ),
    )

    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        required=True,
        metavar="FILE",
        help="Input Gaussian16 log file(s). Multiple files can be specified.",
    )

    parser.add_argument(
        "-o",
        "--output",
        required=True,
        metavar="FILE",
        help="Output XYZ trajectory file.",
    )

    parser.add_argument(
        "-r",
        "--reverse",
        nargs="+",
        default=[],
        metavar="FILE",
        help="Reverse the frame order for specified input file(s).",
    )

    parser.add_argument(
        "-l",
        "--last",
        nargs="+",
        default=[],
        metavar="FILE",
        help="Use only the last frame from specified input file(s).",
    )

    parser.add_argument(
        "--refatoms",
        nargs="+",
        type=int,
        metavar="INDEX",
        help="Reference atom indices (1-based) for alignment. If not specified, no fitting is performed.",
        dest="ref_atoms",
    )
    parser.add_argument(
        "-d",
        "--debug",
        help="Set the debug logging level. Default is INFO.",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        dest="loglevel",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    log_setup(level=args.loglevel)

    # Process all input files
    all_frames, all_energies = process_log_files(args.input, args.reverse, args.last)

    if not all_frames:
        raise RuntimeError("No frames were collected from input files.")

    logger.info(f"Total frames collected: {len(all_frames)}")

    # Apply fitting if reference atoms are specified
    if args.ref_atoms:
        logger.info(f"Applying fitting with reference atoms: {args.ref_atoms}")
        all_frames = fitting(all_frames, args.ref_atoms)
    else:
        logger.info("No reference atoms specified, skipping fitting.")

    # Write output XYZ file
    write_xyz_with_energies(all_frames, all_energies, args.output)

    logger.info("Processing complete!")


if __name__ == "__main__":
    main()
