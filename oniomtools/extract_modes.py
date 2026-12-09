#!/usr/bin/env python3
"""
extract_modes.py

Parse a Gaussian frequency log and produce multi-frame XYZ and PDB
files for visualizing normal modes in PyMOL / VMD / Avogadro.

Usage:
  python3 extract_modes.py <logfile> --out-prefix modes --nframes 21 --amplitude 0.5

Outputs:
  <out-prefix>_modeXX.xyz   (one file per mode, multi-frame)
  <out-prefix>_all_modes.pdb (all modes concatenated as MODEL/ENDMDL)

This script is conservative and uses only the standard orientation and
the "Harmonic frequencies" blocks. Amplitude is an arbitrary scaling
factor (Angstroms) to make the motion visible.
"""

import argparse
import math
import os
import re
import sys

from oniomtools.utils import atomnumber_to_symbol, parse_logfile


def parse_standard_orientation(logfile):
    result = parse_logfile(logfile, only_last=True)
    if not result.standardorientations:
        raise RuntimeError('No "Standard orientation:" block found')
    frame = result.standardorientations[0]
    atoms = []
    for atom in frame:
        symbol = atomnumber_to_symbol(atom.atomnumber)
        x, y, z = atom.coordinates
        atoms.append((symbol, x, y, z))
    return atoms


def parse_modes(logfile, natoms_hint=None):
    with open(logfile, "r") as fh:
        lines = fh.readlines()
    modes = []  # list of dicts: {freq: float, redmass: float, displacements: [ [dx,dy,dz], ... ] }
    i = 0
    natoms = None
    while i < len(lines):
        if "Frequencies --" in lines[i]:
            freqs = [float(x) for x in lines[i].split("--", 1)[1].split()]
            nm = len(freqs)
            # look ahead for Atom header
            j = i + 1
            # skip lines until we find 'Atom  AN' or similar
            while j < len(lines) and "Atom  AN" not in lines[j]:
                j += 1
            if j >= len(lines):
                i += 1
                continue
            j += 1
            atom_lines = []
            # If we know number of atoms (from standard orientation), read exactly that many lines.
            if natoms is not None:
                count = natoms
            elif natoms_hint is not None:
                count = natoms_hint
            else:
                # fallback: read lines while they look like atom lines
                count = None
            if count is not None:
                for k in range(count):
                    if j + k < len(lines):
                        atom_lines.append(lines[j + k].rstrip("\n"))
                j = j + (count if count is not None else 0)
            else:
                # collect atom lines starting with an integer index
                atom_re = re.compile(r"^\s*\d+\s+\d+")
                while j < len(lines) and atom_re.match(lines[j]):
                    atom_lines.append(lines[j].rstrip("\n"))
                    j += 1
            if not atom_lines:
                i = j
                continue
            # natoms detection
            this_nat = len(atom_lines)
            if natoms is None:
                natoms = this_nat
            # prepare storage for each mode in this group
            group_disps = [[] for _ in range(nm)]
            # handle possible line-wrapping: if an atom's displacement list
            # is split, try to concatenate successive lines until we have enough
            k = 0
            while k < len(atom_lines):
                al = atom_lines[k]
                parts = al.split()
                floats = [float(x) for x in parts[2:]]
                # if insufficient floats, attempt to pull from following lines
                lookahead = 1
                while len(floats) < 3 * nm and (k + lookahead) < len(atom_lines):
                    # stop if next line begins a new atom entry
                    if re.match(r"^\s*\d+\s+\d+", atom_lines[k + lookahead]):
                        break
                    more_parts = atom_lines[k + lookahead].split()
                    floats.extend([float(x) for x in more_parts])
                    lookahead += 1
                if len(floats) < 3 * nm:
                    raise RuntimeError(
                        f"Unexpected atom line format when parsing displacements (have {len(floats)}, need {3 * nm})\nLine: '{al.strip()}'"
                    )
                for m in range(nm):
                    dx = floats[3 * m + 0]
                    dy = floats[3 * m + 1]
                    dz = floats[3 * m + 2]
                    group_disps[m].append((dx, dy, dz))
                k += lookahead
            # append each mode dict in order
            for m in range(nm):
                modes.append({"freq": freqs[m], "displacements": group_disps[m]})
            i = j
        else:
            i += 1
    return modes


def write_xyz_frames(atoms, mode_disp, outpath, nframes=21, amplitude=0.5):
    # atoms: list of (symbol,x,y,z)
    nat = len(atoms)
    with open(outpath, "w") as f:
        for fr in range(nframes):
            # use sinusoidal motion from -1..1
            t = fr / float(nframes - 1)
            factor = math.sin(2 * math.pi * t)
            factor *= amplitude
            f.write(f"{nat}\n")
            f.write(f"Frame {fr + 1}\n")
            for a, disp in zip(atoms, mode_disp):
                sym, x0, y0, z0 = a
                dx, dy, dz = disp
                x = x0 + factor * dx
                y = y0 + factor * dy
                z = z0 + factor * dz
                f.write(f"{sym} {x:.6f} {y:.006f} {z:.006f}\n")


def write_pdb_models(
    atoms, mode_disp, outpdb, mode_index, nframes=21, amplitude=0.5, start_model=1
):
    # append models for one mode to a PDB file
    nat = len(atoms)
    with open(outpdb, "a") as f:
        model_no = start_model
        for fr in range(nframes):
            t = fr / float(nframes - 1)
            factor = math.sin(2 * math.pi * t)
            factor *= amplitude
            f.write(f"MODEL     {model_no}\n")
            for idx, (a, disp) in enumerate(zip(atoms, mode_disp), start=1):
                sym, x0, y0, z0 = a
                dx, dy, dz = disp
                x = x0 + factor * dx
                y = y0 + factor * dy
                z = z0 + factor * dz
                # PDB atom line: use element as atom name, resname MOL, chain A, resi 1
                f.write(
                    "ATOM  %5d %-4s MOL A   1    %8.3f%8.3f%8.3f  1.00  0.00           %2s\n"
                    % (idx, sym, x, y, z, sym.rjust(2))
                )
            f.write("ENDMDL\n")
            model_no += 1
        return model_no


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logfile")
    parser.add_argument("--out-prefix", default="modes")
    parser.add_argument("--nframes", type=int, default=21)
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.5,
        help="scaling factor (Angstroms) for displacements",
    )
    args = parser.parse_args()

    atoms = parse_standard_orientation(args.logfile)
    modes = parse_modes(args.logfile, natoms_hint=len(atoms))
    modes = parse_modes(lines, natoms_hint=len(atoms))

    if not modes:
        print("No vibrational modes parsed. Exiting.")
        sys.exit(1)

    outdir = os.path.dirname(os.path.abspath(args.logfile))
    # make PDB header
    outpdb = os.path.join(outdir, f"{args.out_prefix}_all_modes.pdb")
    # remove existing file
    if os.path.exists(outpdb):
        os.remove(outpdb)

    model_counter = 1
    for midx, mode in enumerate(modes, start=1):
        freq = mode["freq"]
        mode_disp = mode["displacements"]
        xyzname = os.path.join(outdir, f"{args.out_prefix}_mode{midx:02d}.xyz")
        write_xyz_frames(
            atoms, mode_disp, xyzname, nframes=args.nframes, amplitude=args.amplitude
        )
        model_counter = write_pdb_models(
            atoms,
            mode_disp,
            outpdb,
            midx,
            nframes=args.nframes,
            amplitude=args.amplitude,
            start_model=model_counter,
        )
        print(f"Wrote mode {midx}: freq={freq:.2f} cm^-1 -> {xyzname}")

    print("\nWrote combined PDB:", outpdb)
    print("Done.")


if __name__ == "__main__":
    main()
