"""Summary and monitor tool for Gaussian ONIOM log files."""

import argparse
import os
import re
from typing import NamedTuple

import numpy as np
from loguru import logger

from oniomtools.log import add_report_sink, log_setup
from oniomtools.utils import HFtoKcalmol, Oniom_values, add_version_option

_FLOAT = rb"[+-]?\d+\.\d+(?:[DdEe][+-]?\d+)?"

# All ONIOM data lines share the "ONIOM:" prefix, factored out of the
# alternation so re can fast-forward to the next literal "ONIOM:" occurrence
# instead of re-testing every branch at every byte offset. Benchmarked at
# ~25-30x faster than testing each pattern per line (or folding "Normal
# termination" into this same alternation, which has a different prefix and
# defeats the optimization for the whole regex).
_ENERGY_DIPOLE_RE = re.compile(
    rb"ONIOM:\s+(?:"
    rb"gridpoint\s+1\s+method:\s+low\s+system:\s+model\s+energy:\s*(?P<lowmodel>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+2\s+method:\s+high\s+system:\s+model\s+energy:\s*(?P<highmodel2>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+3\s+method:\s+low\s+system:\s+real\s+energy:\s*(?P<lowreal3>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+2\s+method:\s+med\s+system:\s+model\s+energy:\s*(?P<medmodel>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+3\s+method:\s+low\s+system:\s+mid\s+energy:\s*(?P<lowmid>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+4\s+method:\s+high\s+system:\s+model\s+energy:\s*(?P<highmodel4>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+5\s+method:\s+med\s+system:\s+mid\s+energy:\s*(?P<medmid>"
    + _FLOAT
    + rb")"
    rb"|gridpoint\s+6\s+method:\s+low\s+system:\s+real\s+energy:\s*(?P<lowreal6>"
    + _FLOAT
    + rb")"
    rb"|extrapolated\s+energy\s*=\s*(?P<extrap>" + _FLOAT + rb")"
    rb"|Dipole moment \(Debye\):\s*\r?\n\s*"
    rb"X=\s*(?P<dx>" + _FLOAT + rb")\s*"
    rb"Y=\s*(?P<dy>" + _FLOAT + rb")\s*"
    rb"Z=\s*(?P<dz>" + _FLOAT + rb")\s*"
    rb"Tot=\s*(?P<dtot>" + _FLOAT + rb")"
    rb")"
)
_NORMAL_TERM_RE = re.compile(rb"Normal\s+termination")
# Printed by Gaussian when a geometry optimization has converged.
_CONVERGED_RE = re.compile(rb"Stationary\s+point\s+found")

# The log is read in large sequential chunks rather than mmap'ed: on NFS,
# mmap page faults are served with a small readahead window (many small
# synchronous RPCs), while big read() calls are split into parallel rsize
# RPCs. Every match starts with "ONIOM:" and is far shorter than
# _MAX_MATCH_LEN, which bounds how much of a chunk must be carried over.
_CHUNK_SIZE = 16 * 1024 * 1024
_MATCH_PREFIX = b"ONIOM:"
_MAX_MATCH_LEN = 4096
_NORMAL_TERM_OVERLAP = 64


class _EnergyAccumulator:
    """Per-file parse state filled in match by match."""

    def __init__(self) -> None:
        self.lowmodel: list[float] = []
        self.highmodel: list[float] = []
        self.lowreal: list[float] = []
        self.medmodel: list[float] = []
        self.lowmid: list[float] = []
        self.medmid: list[float] = []
        self.extrap: list[float] = []
        self.lowreal_model: list[float] = []
        self.dipole = np.zeros(4)
        self.is_three_layer = False

    def scan(self, buf: bytes) -> None:
        for m in _ENERGY_DIPOLE_RE.finditer(buf):
            self._consume(m)

    def _consume(self, m: re.Match[bytes]) -> None:
        gd = m.groupdict()
        if gd["lowmodel"] is not None:
            self.lowmodel.append(float(gd["lowmodel"]))
        elif gd["highmodel2"] is not None:
            self.highmodel.append(float(gd["highmodel2"]))
        elif gd["lowreal3"] is not None:
            self.lowreal.append(float(gd["lowreal3"]))
            self.lowreal_model.append(self.lowreal[-1] - self.lowmodel[-1])
            self.is_three_layer = False
        elif gd["medmodel"] is not None:
            self.medmodel.append(float(gd["medmodel"]))
        elif gd["lowmid"] is not None:
            self.lowmid.append(float(gd["lowmid"]))
        elif gd["highmodel4"] is not None:
            self.highmodel.append(float(gd["highmodel4"]))
        elif gd["medmid"] is not None:
            self.medmid.append(float(gd["medmid"]))
        elif gd["lowreal6"] is not None:
            self.lowreal.append(float(gd["lowreal6"]))
            self.is_three_layer = True
        elif gd["extrap"] is not None:
            self.extrap.append(float(gd["extrap"]))
        elif gd["dx"] is not None:
            self.dipole[:] = (
                float(gd["dx"]),
                float(gd["dy"]),
                float(gd["dz"]),
                float(gd["dtot"]),
            )

    def to_values(self) -> Oniom_values:
        return Oniom_values(
            extrapolated_energies=np.array(self.extrap),
            dipole_moments=self.dipole,
            lowmodel=np.array(self.lowmodel),
            highmodel=np.array(self.highmodel),
            lowreal=np.array(self.lowreal),
            medmodel=np.array(self.medmodel),
            lowmid=np.array(self.lowmid),
            medmid=np.array(self.medmid),
            lowreal_model=np.array(self.lowreal_model),
        )


def _split_complete(buf: bytes) -> tuple[bytes, bytes]:
    """Split buf into (scannable, carry-over).

    A match may be cut off at the chunk end, so the last "ONIOM:" that lies
    within _MAX_MATCH_LEN of the end is held back for the next chunk. Earlier
    matches are necessarily complete. When there is none, only a possible
    partial prefix ("ONIOM" without the colon) is carried over.
    """
    cut = buf.rfind(_MATCH_PREFIX, max(0, len(buf) - _MAX_MATCH_LEN))
    if cut >= 0:
        return buf[:cut], buf[cut:]
    keep = len(_MATCH_PREFIX) - 1
    return buf, buf[-keep:]


class LogSummary(NamedTuple):
    """Result of a single pass over a Gaussian ONIOM log."""

    values: Oniom_values
    is_three_layer: bool
    is_normal_terminated: bool
    is_converged: bool


class _MarkerWatch:
    """Detects a fixed marker in a chunked stream, including across chunk borders."""

    def __init__(self, pattern: re.Pattern[bytes]) -> None:
        self._pattern = pattern
        self._tail = b""
        self.found = False

    def feed(self, chunk: bytes) -> None:
        if self.found:
            return
        window = self._tail + chunk
        self.found = self._pattern.search(window) is not None
        self._tail = window[-_NORMAL_TERM_OVERLAP:]


def extract_log_summary(logfile: str, *, chunk_size: int = _CHUNK_SIZE) -> LogSummary:
    """Extract ONIOM energies, the final dipole moment and the job status.

    Scans the file once, in large sequential chunks, with a single combined
    regex. All fields use "last match wins" overwrite semantics (matching the
    Perl reference), except the stepwise energy arrays which accumulate one
    entry per optimization step (needed for the optimization-path table).
    "Normal termination" and "Stationary point found" (a converged geometry
    optimization) are detected in the same pass.
    """
    acc = _EnergyAccumulator()
    termination = _MarkerWatch(_NORMAL_TERM_RE)
    convergence = _MarkerWatch(_CONVERGED_RE)
    carry = b""

    with open(logfile, "rb", buffering=0) as f:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        while chunk := f.read(chunk_size):
            termination.feed(chunk)
            convergence.feed(chunk)
            scannable, carry = _split_complete(carry + chunk)
            acc.scan(scannable)
        acc.scan(carry)

    logger.debug(
        f"Parsed {len(acc.extrap)} optimization steps from {logfile} "
        f"(three_layer={acc.is_three_layer}, "
        f"normal_terminated={termination.found}, converged={convergence.found})"
    )
    return LogSummary(
        values=acc.to_values(),
        is_three_layer=acc.is_three_layer,
        is_normal_terminated=termination.found,
        is_converged=convergence.found,
    )


def extract_energies_and_dipole(
    logfile: str, *, chunk_size: int = _CHUNK_SIZE
) -> tuple[Oniom_values, bool, bool]:
    """Backward-compatible wrapper of :func:`extract_log_summary`.

    Returns:
        (values, is_three_layer, is_normal_terminated)
    """
    summary = extract_log_summary(logfile, chunk_size=chunk_size)
    return summary.values, summary.is_three_layer, summary.is_normal_terminated


def report_status_message(is_converged: bool, is_normal_terminated: bool) -> str:
    """Describe which structure the final energy report refers to."""
    if is_converged:
        return (
            "This corresponds to the final converged structure of the "
            "geometry optimization job."
        )
    if is_normal_terminated:
        return (
            "This corresponds to the last step recorded in the log "
            "(no converged geometry optimization was found)."
        )
    return (
        "This corresponds to the last complete step of an unfinished "
        "geometry optimization job."
    )


def print_header(logfile: str, is_opt: bool) -> None:
    logger.success(
        "oniomtools monitor : Summary and monitor tool for Gaussian ONIOM log files.\n\n"
    )
    logger.success(f"Gaussian out file is {logfile}")
    logger.success("")
    if is_opt:
        logger.success("Optimization -o was used")


def print_energy_report(
    values: Oniom_values, is_three_layer: bool, status: str
) -> None:
    """Print the final-step ONIOM energy report (Hartree).

    The three-layer branch (label layout) is a best-effort port from the
    Perl source only: no three-layer ONIOM log is available in testfiles/
    to verify it against, so it is unverified.
    """
    if is_three_layer:
        logger.success(
            "Final ONIOM energy report for a three-layer ONIOM calculation (Hartree):"
        )
        logger.success(f"  {status}")
        logger.success("")
        logger.success(f"Low Level Model:\t{values.lowmodel[-1]:16.6f}")
        logger.success(f"Med Level Model:\t{values.medmodel[-1]:16.6f}")
        logger.success(f"Low Level Mid:\t{values.lowmid[-1]:16.6f}")
        logger.success(f"High Level Model:\t{values.highmodel[-1]:16.6f}")
        logger.success(f"Med Level Mid:\t{values.medmid[-1]:16.6f}")
        logger.success(f"Low Level Real :\t{values.lowreal[-1]:16.6f}")
        logger.success("")
        logger.success(f"ONIOM Energy :\t\t{values.extrapolated_energies[-1]:16.6f}")
        logger.success("")
    else:
        logger.success(
            "Final ONIOM energy report for a two-layer ONIOM calculation (Hartree):"
        )
        logger.success(f"  {status}")
        logger.success("")
        logger.success(f"High Level Model:\t{values.highmodel[-1]:16.6f}")
        logger.success(f"Low  Level Model:\t{values.lowmodel[-1]:16.6f}")
        logger.success(f"Low  Level Real :\t{values.lowreal[-1]:16.6f}")
        logger.success(f"Low  Level Real-Model :\t{values.lowreal_model[-1]:16.6f}")
        logger.success("")
        logger.success(f"ONIOM Energy :\t\t{values.extrapolated_energies[-1]:16.6f}")
        logger.success("")


def print_dipole(values: Oniom_values) -> None:
    dx, dy, dz, dtot = values.dipole_moments
    logger.success("")
    logger.success("Dipole moment (Debye) (X, Y, Z) is ")
    logger.success(f"({dx:15.4f}, {dy:15.4f}, {dz:15.4f}).")
    logger.success(f"Total Dipole moment (Debye) is {dtot:15.4f}.")


def print_termination_warning(is_normal_terminated: bool) -> None:
    if not is_normal_terminated:
        logger.success("")
        logger.success(
            "Attention: this Gaussian calculation did not terminate normally!"
        )


def print_optimization_table(values: Oniom_values, is_three_layer: bool) -> None:
    """Print the per-step optimization energy table (kcal/mol, relative to the
    final step). The three-layer column layout is unverified (see
    print_energy_report's docstring).
    """
    n = len(values.extrapolated_energies)
    final_oniom = values.extrapolated_energies[-1]
    final_high = values.highmodel[-1]

    print()
    print("OPT flag -o was turned on. Energy of each step will be printed.")
    print("Energies along the optimization path (kcal/mol):")

    if is_three_layer:
        print("Step Number\t   ONIOM \t\tHigh Model")
        for i in range(n):
            od = (values.extrapolated_energies[i] - final_oniom) * HFtoKcalmol
            hd = (values.highmodel[i] - final_high) * HFtoKcalmol
            print(f" {i + 1:3d}     {od:20.6f} {hd:20.6f}")
    else:
        final_lrm = values.lowreal_model[-1]
        print("Step Number\t     ONIOM \t\tHigh Model\t    Low (Real-Model)")
        for i in range(n):
            od = (values.extrapolated_energies[i] - final_oniom) * HFtoKcalmol
            hd = (values.highmodel[i] - final_high) * HFtoKcalmol
            ld = (values.lowreal_model[i] - final_lrm) * HFtoKcalmol
            print(f" {i + 1:3d}     {od:20.6f} {hd:20.6f} {ld:20.6f}")

    print(f"There are {n} steps of optimization in this job.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="oniomtools monitor",
        description="Summary and monitor tool for Gaussian ONIOM log files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--inputlog",
        required=True,
        help="Path to Gaussian log file that contains ONIOM energy data.",
    )
    parser.add_argument(
        "-o",
        "--opt",
        action="store_true",
        help="Optimization flag. If present, print all optimization results.",
    )
    parser.add_argument(
        "-d",
        "--dipole",
        action="store_true",
        help="Dipole moment flag. If present, print dipole moment.",
    )
    add_version_option(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_setup(level="WARNING")
    add_report_sink()

    summary = extract_log_summary(args.inputlog)
    values, is_three_layer = summary.values, summary.is_three_layer

    print_header(args.inputlog, args.opt)
    print_energy_report(
        values,
        is_three_layer,
        report_status_message(summary.is_converged, summary.is_normal_terminated),
    )
    if args.dipole:
        print_dipole(values)
    print_termination_warning(summary.is_normal_terminated)
    if args.opt:
        print_optimization_table(values, is_three_layer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
