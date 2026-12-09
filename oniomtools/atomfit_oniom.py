"""
usage: python atomfit_oniom.py -i <input_logfile1> <input_logfile2> ... -o <output_xyzfile> [options]
example: uv run  ./oniomtools/atomfit_oniom.py -i R_lig_reactant.log -o output.xyz --refatoms 1 5 10 15 --high-layer
"""

import argparse
import logging
import textwrap
from pathlib import Path

from oniomtools.atomfit import fitting, write_xyz_with_energies
from oniomtools.log import log_setup
from oniomtools.utils import AtomCoordinate, parse_logfile


def _filter_high_layer_atoms(LogParseResult) -> list[list[AtomCoordinate]]:
    """Filter and return only High layer (QM) atoms from ONIOM log parse result.

    Args:
        LogParseResult: Parsed log file data.
    Returns:
        List of frames with only High layer atoms.
    """
    filtered_frames = []

    # Use standard orientations if available, otherwise input orientations
    frames = (
        LogParseResult.standardorientations
        if LogParseResult.standardorientations
        else LogParseResult.inputorientations
    )

    for frame in frames:
        high_layer_frame = [
            atom
            for atom in frame
            if LogParseResult.layer_map.get(atom.index, "") == "H"
        ]
        filtered_frames.append(high_layer_frame)

    return filtered_frames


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

        logging.info(f"Keep the last frame from {input_file} (only_last={only_last})")

        # Parse the log file
        result = parse_logfile(input_file, only_last=only_last)

        # Use standard orientations if available, otherwise use input orientations
        filtered_frames = _filter_high_layer_atoms(result)

        energies = result.energies

        if not filtered_frames:
            logging.warning(f"No frames found in {input_file}, skipping.")
            continue

        # Apply reverse if requested
        if input_file in reverse_files:
            logging.info(f"Reversing frame order for {input_file}")
            filtered_frames = filtered_frames[::-1]
            energies = result.energies[::-1]

        # Concatenate frames and energies
        all_frames.extend(filtered_frames)
        all_energies.extend(energies)
        logging.debug(
            f"Added {len(energies)} energies from {input_file} (total: {len(all_energies)})"
        )
        logging.debug(
            f"Added {len(filtered_frames)} frames from {input_file} (total: {len(all_frames)})"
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

    # Process multiple log files with High layer only
    %(prog)s -i file1.log file2.log -o output.xyz --high-layer

    # Reverse frames from specific file
    %(prog)s -i file1.log file2.log -o output.xyz -r file1.log

    # Use only last frame from specific file
    %(prog)s -i file1.log file2.log file3.log -o output.xyz -l file2.log

    # Combine options
    %(prog)s -i file1.log file2.log file3.log -o output.xyz -r file1.log -l file3.log --high-layer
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
        "--high-layer",
        action="store_true",
        help="Extract only High layer atoms from ONIOM calculations.",
        dest="high_layer",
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

    logging.info(f"Total frames collected: {len(all_frames)}")

    # Apply fitting if reference atoms are specified
    if args.ref_atoms:
        logging.info(f"Applying fitting with reference atoms: {args.ref_atoms}")
        all_frames = fitting(all_frames, args.ref_atoms)
    else:
        logging.info("No reference atoms specified, skipping fitting.")

    # Write output XYZ file
    write_xyz_with_energies(all_frames, all_energies, args.output)

    logging.info("Processing complete!")


if __name__ == "__main__":
    main()
