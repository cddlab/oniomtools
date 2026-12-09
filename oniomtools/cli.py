"""Unified ``oniomtools`` command-line entry point.

Dispatches to each tool's existing ``main()`` without modifying them. Every
sub-tool parses ``sys.argv[1:]`` itself, so we rewrite ``sys.argv`` to
``["oniomtools <sub>", *rest]`` before delegating. argparse derives ``prog``
from ``os.path.basename(sys.argv[0])``; the rewritten argv[0] has no path
separator, so each tool's usage/help/version renders as
``usage: oniomtools <sub> ...`` automatically.
"""

from __future__ import annotations

import argparse
import importlib
import sys

from oniomtools import __version__

# subcommand -> (module path, one-line help shown in `oniomtools -h`).
# Modules are imported lazily (pdb2oniom pulls in rdkit/parmed), keeping this
# module cheap to import and `oniomtools --help` instant.
_COMMANDS: dict[str, tuple[str, str]] = {
    "pdb2oniom": (
        "oniomtools.pdb2oniom",
        "Generate a Gaussian ONIOM input (.gjf) from AMBER topology files",
    ),
    "atomfit": (
        "oniomtools.atomfit",
        "Superpose trajectory frames (Kabsch) and write an XYZ trajectory",
    ),
    "transgeom": (
        "oniomtools.transgeom",
        "Transfer geometry changes from a partial gjf to the full gjf",
    ),
    "monitor": (
        "oniomtools.monitor",
        "Summary/monitor tool for Gaussian ONIOM log files (energies, dipole, opt path)",
    ),
    "extractcoords": (
        "oniomtools.extractcoords",
        "Write a gjf from a template with coordinates from a log optimization step",
    ),
    "writepdb": (
        "oniomtools.writepdb",
        "Write a PDB from a template with coordinates from log optimization step(s)",
    ),
    "gtable": (
        "oniomtools.gtable",
        "Tabulate final ONIOM energies across multiple Gaussian log files",
    ),
}


def _build_toplevel_parser() -> argparse.ArgumentParser:
    """Parser for `oniomtools -h` / `--version` / unknown-command errors only.

    Registered subparsers carry help text only; their bodies are never run.
    Real dispatch happens manually in :func:`main`.
    """
    parser = argparse.ArgumentParser(
        prog="oniomtools",
        description="ONIOM toolkit for Gaussian 16.",
        epilog="Run 'oniomtools <command> --help' for command-specific options.",
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (_module, help_text) in _COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point registered as the ``oniomtools`` console script."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_toplevel_parser()

    if not argv:  # no subcommand -> usage hint + non-zero exit (git-like)
        parser.print_help(sys.stderr)
        return 1

    first = argv[0]
    if first in _COMMANDS:
        # --- manual dispatch (load-bearing) ---
        module_path, _ = _COMMANDS[first]
        sys.argv = [f"oniomtools {first}", *argv[1:]]
        module = importlib.import_module(module_path)  # lazy import
        result = module.main()
        return 0 if result is None else int(result)

    # -h / --help / --version / unknown command: let argparse handle it.
    # parse_args() raises SystemExit (0 for help/version, 2 for unknown).
    parser.parse_args(argv)
    return 0  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
