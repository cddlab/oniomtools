#!/usr/bin/env python3
"""
extract_modes.py

Parse a Gaussian frequency log and produce multi-frame XYZ and PDB
files for visualizing normal modes in PyMOL / VMD / Avogadro.

Usage:
uv run ./oniomtools/extract_modes_oniom.py <logfile> [--out-prefix PREFIX]
    [--nframes NFRAMES] [--amplitude AMPLITUDE] [--mode_numbers MODE_NUMBERS]

This script is conservative and uses only the standard orientation and
the "Harmonic frequencies" blocks. Amplitude is an arbitrary scaling
factor (Angstroms) to make the motion visible.
"""

import argparse
import logging
import math
from concurrent.futures import ProcessPoolExecutor, as_completed

from oniomtools.utils import (
    AtomCoordinate,
    LogParseResultFreq,
    atomnumber_to_symbol,
    parse_logfile_freq,
)


def _filter_high_layer_atoms(
    parse_result: LogParseResultFreq,
) -> list[list[AtomCoordinate]]:
    """Filter and return only High layer (QM) atoms from ONIOM log parse result.

    Args:
        parse_result: Parsed log file data.
    Returns:
        List of frames with only High layer atoms.
    """
    filtered_frames = []

    # Use standard orientations if available, otherwise input orientations
    frames = (
        parse_result.standardorientations
        if parse_result.standardorientations
        else parse_result.inputorientations
    )

    for frame in frames:
        high_layer_frame = [
            atom for atom in frame if parse_result.layer_map.get(atom.index, "") == "H"
        ]
        filtered_frames.append(high_layer_frame)

    return filtered_frames


def _filter_high_layer_atoms_vectors(
    parse_result: LogParseResultFreq,
    mode_vectors_dict: dict[int, list[tuple[float, float, float]]],
) -> tuple[list[list[AtomCoordinate]], dict[int, list[tuple[float, float, float]]]]:
    """Filter and return only High layer (QM) atoms and corresponding mode vectors.

    Args:
        parse_result: Parsed log file data.
        mode_vectors_dict: Dict of mode vectors for all atoms."""
    filtered_frames = []
    filtered_mode_vectors = {}

    # Use standard orientations if available, otherwise input orientations
    frames = (
        parse_result.standardorientations
        if parse_result.standardorientations
        else parse_result.inputorientations
    )

    for frame in frames:
        high_layer_frame = [
            atom for atom in frame if parse_result.layer_map.get(atom.index, "") == "H"
        ]
        filtered_frames.append(high_layer_frame)

    for mode_num, mode_vector in mode_vectors_dict.items():
        high_layer_mode_vector = [
            vec
            for atom, vec in zip(frames[0], mode_vector, strict=True)
            if parse_result.layer_map.get(atom.index, "") == "H"
        ]
        filtered_mode_vectors[mode_num] = high_layer_mode_vector

    return filtered_frames, filtered_mode_vectors


def get_high_layer_atoms_and_vectors(logfile):
    logging.info(f"Parsing logfile: {logfile}")
    result = parse_logfile_freq(logfile, only_last=True)
    logging.info(
        f"Parsed result: {len(result.inputorientations)} input frames, {len(result.standardorientations)} standard frames, {len(result.modes)} modes"
    )
    high_layer_atoms = _filter_high_layer_atoms(result)
    _, high_layer_mode_vectors = _filter_high_layer_atoms_vectors(
        result, result.mode_vectors
    )
    logging.info(
        f"Filtered to {len(high_layer_atoms)} high layer frames and {len(high_layer_mode_vectors)} high layer modes"
    )
    print(f"Filtered to {high_layer_mode_vectors} high layer modes")
    return high_layer_atoms, high_layer_mode_vectors


def write_xyz_frames_from_vectors(
    atoms, mode_vectors, outpath, nframes=21, amplitude=0.5
):
    logging.info(f"Writing {nframes} frames to {outpath}")
    nat = len(atoms)
    with open(outpath, "w") as f:
        for fr in range(nframes):
            # use sinusoidal motion from -1..1
            t = fr / float(nframes - 1)
            factor = math.sin(2 * math.pi * t)
            factor *= amplitude
            f.write(f"{nat}\n")
            f.write(f"Frame {fr + 1}\n")
            for a, disp in zip(atoms, mode_vectors, strict=True):
                sym = atomnumber_to_symbol(a.atomnumber)
                x0, y0, z0 = a.coordinates
                dx, dy, dz = disp
                x = x0 + factor * dx
                y = y0 + factor * dy
                z = z0 + factor * dz
                f.write(f"{sym} {x:.6f} {y:.6f} {z:.6f}\n")
    logging.info(f"Finished writing to {outpath}")


def main():
    logging.basicConfig(
        filename="extract_modes.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.info("Starting extract_modes_oniom script")

    parser = argparse.ArgumentParser(
        description="Extract normal modes from ONIOM Gaussian frequency log file."
    )
    parser.add_argument(
        "logfile", type=str, help="Path to Gaussian frequency log file."
    )
    parser.add_argument(
        "--out-prefix", type=str, default="modes", help="Output file prefix"
    )
    parser.add_argument(
        "--nframes", type=int, default=21, help="Number of frames per mode"
    )
    parser.add_argument(
        "--amplitude", type=float, default=2.0, help="Amplitude scaling factor"
    )
    parser.add_argument(
        "--mode_numbers",
        type=int,
        nargs="+",
        default=[1],
        help="Mode numbers to extract",
    )

    args = parser.parse_args()

    logfile = args.logfile
    out_prefix = args.out_prefix
    nframes = args.nframes
    amplitude = args.amplitude

    logging.info(
        f"Parsed arguments: logfile={logfile}, out_prefix={out_prefix}, nframes={nframes}, amplitude={amplitude}"
    )

    # ←ここで定義
    high_layer_atoms, high_layer_mode_vectors = get_high_layer_atoms_and_vectors(
        logfile
    )
    if not high_layer_mode_vectors:
        logging.warning("No mode vectors found in the log file.")
        print("No mode vectors found in the log file.")
        return
    atoms = high_layer_atoms[0]  # Use equilibrium structure

    logging.info(
        f"Parsed {len(high_layer_atoms)} frames and {len(high_layer_mode_vectors)} modes from {logfile}"
    )

    # 並列処理
    futures_dict = {}
    with ProcessPoolExecutor() as executor:
        for mode_num in high_layer_mode_vectors:
            mode_vectors = high_layer_mode_vectors[mode_num]
            outpath = f"{out_prefix}_mode{mode_num:02d}.xyz"
            logging.info(f"Submitting mode {mode_num} for processing to {outpath}")
            future = executor.submit(
                write_xyz_frames_from_vectors,
                atoms,
                mode_vectors,
                outpath,
                nframes,
                amplitude,
            )
            futures_dict[future] = (mode_num, outpath)

        for future in as_completed(futures_dict):
            mode_num, outpath = futures_dict[future]
            try:
                future.result()
                logging.info(f"Completed processing mode {mode_num} to {outpath}")
                print(f"Completed processing mode {mode_num} to {outpath}")
            except Exception as e:
                logging.error(f"Error processing mode {mode_num}: {e}")
                print(f"Error processing mode {mode_num}: {e}")

    logging.info("All modes processed successfully")


if __name__ == "__main__":
    main()
