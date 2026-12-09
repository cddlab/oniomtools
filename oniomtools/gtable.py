"""Tabulate final ONIOM energies across multiple Gaussian log files.

Reimplementation of the Perl ``gaussiantable`` tool with added Markdown/JSON
output and an optional matplotlib energy-level figure. For each input Gaussian
ONIOM log the final optimization-step energies are extracted (reusing
:func:`oniomtools.monitor.extract_energies_and_dipole`) and printed as an
absolute-value table (Hartree) plus a relative-value table (kcal/mol, relative
to the first file, per column).

Two-layer ONIOM only: the column set (Model High/Low, Real Low, Real-Model Low)
assumes a two-layer calculation; three-layer logs raise ``ValueError``.
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from oniomtools.log import log_setup
from oniomtools.monitor import extract_energies_and_dipole
from oniomtools.utils import HFtoKcalmol, add_version_option

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_DEFAULT_OUTPUT = "gtable_output.txt"
_DEFAULT_TITLE = "Energy Comparison"

_LEVEL_HALF_WIDTH = 0.15  # each level bar spans x ± this (bar width = 0.4)
_CONNECTOR_LINESTYLE = "--"  # dotted line from one bar's right end to the next's left
_CONNECTOR_LINEWIDTH = 1.0
# Font preference order; matplotlib uses the first one that is installed.
_FONT_FAMILY = ("Liberation Sans", "Arial")

# Table columns in display order: (header, GtableRow attribute name).
_COLUMNS: tuple[tuple[str, str], ...] = (
    ("ONIOM Total Energy", "oniom_total"),
    ("Model High", "model_high"),
    ("Model Low", "model_low"),
    ("Real Low", "real_low"),
    ("Real-Model Low", "real_model_low"),
)


@dataclass(frozen=True)
class GtableRow:
    """Final-step ONIOM energies for a single Gaussian log file (Hartree)."""

    filename: str
    oniom_total: float
    model_high: float
    model_low: float
    real_low: float
    real_model_low: float


def read_input_list(inputfile: str) -> list[str]:
    """Read a text file of Gaussian output paths, one per line.

    Blank lines and lines whose first non-space character is ``#`` are ignored.

    Raises:
        FileNotFoundError: if ``inputfile`` does not exist.
    """
    path = Path(inputfile)
    if not path.exists():
        raise FileNotFoundError(f"Input list file not found: {inputfile}")
    files: list[str] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        files.append(stripped)
    return files


def collect_rows(files: list[str]) -> list[GtableRow]:
    """Build one :class:`GtableRow` per file from its final optimization step.

    Raises:
        FileNotFoundError: if a listed file does not exist.
        ValueError: if a file has no ONIOM energy data, or is a three-layer
            ONIOM calculation (unsupported column layout).
    """
    rows: list[GtableRow] = []
    for f in files:
        if not Path(f).exists():
            raise FileNotFoundError(f"Input file not found: {f}")
        values, is_three_layer, _ = extract_energies_and_dipole(f)
        if is_three_layer:
            raise ValueError(
                f"{f}: three-layer ONIOM is not supported by gtable "
                "(two-layer column layout only)."
            )
        if len(values.extrapolated_energies) == 0:
            raise ValueError(f"{f}: no ONIOM energy found in the log file.")
        rows.append(
            GtableRow(
                filename=Path(f).name,
                oniom_total=float(values.extrapolated_energies[-1]),
                model_high=float(values.highmodel[-1]),
                model_low=float(values.lowmodel[-1]),
                real_low=float(values.lowreal[-1]),
                real_model_low=float(values.lowreal_model[-1]),
            )
        )
        logger.debug(f"Collected final energies for {f}: {rows[-1]}")
    return rows


def _relative_rows(rows: list[GtableRow]) -> list[GtableRow]:
    """Return per-column relative energies in kcal/mol (relative to the first
    row). The first row is all zeros by construction.
    """
    if not rows:
        return []
    ref = rows[0]
    relative: list[GtableRow] = []
    for row in rows:
        relative.append(
            GtableRow(
                filename=row.filename,
                oniom_total=(row.oniom_total - ref.oniom_total) * HFtoKcalmol,
                model_high=(row.model_high - ref.model_high) * HFtoKcalmol,
                model_low=(row.model_low - ref.model_low) * HFtoKcalmol,
                real_low=(row.real_low - ref.real_low) * HFtoKcalmol,
                real_model_low=(row.real_model_low - ref.real_model_low) * HFtoKcalmol,
            )
        )
    return relative


def format_markdown_table(rows: list[GtableRow]) -> str:
    """Render ``rows`` as a Markdown pipe table with 6-decimal values."""
    headers = ["Gaussian File", *(h for h, _ in _COLUMNS)]

    # Build every cell as a string first so column widths can be computed.
    body: list[list[str]] = []
    for row in rows:
        cells = [row.filename]
        for _, attr in _COLUMNS:
            cells.append(f"{getattr(row, attr):.6f}")
        body.append(cells)

    widths = [len(h) for h in headers]
    for cells in body:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))

    def render(cells: list[str]) -> str:
        padded = [cell.ljust(widths[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * (w) for w in widths) + " |"
    lines = [render(headers), sep, *(render(cells) for cells in body)]
    return "\n".join(lines)


def format_text_output(rows: list[GtableRow]) -> str:
    """Full text report: absolute table (Hartree) + relative table (kcal/mol)."""
    absolute = format_markdown_table(rows)
    relative = format_markdown_table(_relative_rows(rows))
    return (
        "Absolute values in Hartree:\n\n"
        f"{absolute}\n"
        "\n"
        f"{'-' * 49}\n\n"
        "Relative values in kcal/mol:\n\n"
        f"{relative}\n"
    )


def to_json(rows: list[GtableRow]) -> dict:
    """Serialize absolute (Hartree) and relative (kcal/mol) rows to a dict."""
    return {
        "files": [asdict(row) for row in rows],
        "relative_kcal_mol": [asdict(row) for row in _relative_rows(rows)],
    }


def _hide_primary_font_not_found(record: logging.LogRecord) -> bool:
    """Logging filter dropping "findfont: Font family 'Liberation Sans' not found.".

    matplotlib logs this for every text it draws when the first font of
    ``_FONT_FAMILY`` is missing, even though the next one is then used. Other
    font warnings (e.g. Arial missing as well) still get through.
    """
    return (
        record.getMessage() != f"findfont: Font family {_FONT_FAMILY[0]!r} not found."
    )


def build_figure(rows: list[GtableRow], title: str) -> "Figure":
    """Draw an energy-level diagram of the relative ONIOM total energy.

    Each file is drawn as a short, thick black horizontal level at its relative
    ONIOM total energy (kcal/mol), left to right in input order, with the energy
    annotated above the level and the file name as the x tick label. Adjacent
    levels are joined by a dotted line from the right end of one bar to the left
    end of the next. Only the left (energy) spine is drawn. matplotlib is
    imported lazily so the rest of the tool works without it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    from matplotlib.collections import LineCollection

    rcParams["font.family"] = list(_FONT_FAMILY)
    # No-op if already added (Logger.addFilter skips duplicates).
    logging.getLogger("matplotlib.font_manager").addFilter(_hide_primary_font_not_found)
    rcParams["font.size"] = 18
    rcParams["axes.labelsize"] = 14
    rcParams["axes.titlesize"] = 14
    rcParams["xtick.labelsize"] = 12
    rcParams["ytick.labelsize"] = 12
    rcParams["mathtext.fontset"] = "cm"
    rcParams["svg.fonttype"] = "none"

    relative = _relative_rows(rows)
    energies = [row.oniom_total for row in relative]
    names = [row.filename for row in rows]

    fig, ax = plt.subplots(figsize=(max(6.0, 0.8 * len(rows)), 6.0))
    half = _LEVEL_HALF_WIDTH
    xs = range(len(rows))
    # Drawn before the bars so the bar ends cover the dotted line ends; the
    # connectors lie within the bars' extent, so they need no autoscaling.
    connectors = [
        [(i + half, e0), (i + 1 - half, e1)]
        for i, (e0, e1) in enumerate(pairwise(energies))
    ]
    ax.add_collection(
        LineCollection(
            connectors,
            colors="black",
            linestyles=_CONNECTOR_LINESTYLE,
            linewidths=_CONNECTOR_LINEWIDTH,
            gid="connectors",
        ),
        autolim=False,
    )
    ax.hlines(
        energies,
        [i - half for i in xs],
        [i + half for i in xs],
        color="black",
        linewidth=4.0,
        gid="levels",
    )
    for i, energy in enumerate(energies):
        ax.annotate(
            f"{energy:.2f}",
            (i, energy),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=12,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=45, ha="right")
    # No bottom spine, so drop the x tick marks too and keep only the labels.
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Relative Energy (kcal/mol)")
    ax.set_title(title)
    for side in ("top", "bottom", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def make_figure(rows: list[GtableRow], title: str, svgpath: str) -> None:
    """Write the :func:`build_figure` energy-level diagram to ``svgpath`` (SVG)."""
    import matplotlib.pyplot as plt

    fig = build_figure(rows, title)
    fig.savefig(svgpath, format="svg")
    plt.close(fig)
    logger.debug(f"Wrote energy comparison figure to {svgpath}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="oniomtools gtable",
        description=(
            "Tabulate final ONIOM energies (absolute Hartree and relative "
            "kcal/mol) across multiple Gaussian ONIOM log files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-i",
        "--input",
        nargs="+",
        metavar="FILE",
        help="Gaussian ONIOM output file(s), space-separated.",
    )
    group.add_argument(
        "-f",
        "--inputfile",
        metavar="LISTFILE",
        help="Text file listing Gaussian output paths, one per line "
        "(mutually exclusive with -i).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=_DEFAULT_OUTPUT,
        help="Output file path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write the results as JSON instead of a text table.",
    )
    parser.add_argument(
        "-t",
        "--title",
        default=_DEFAULT_TITLE,
        help="Title for the --figure graph.",
    )
    parser.add_argument(
        "--figure",
        action="store_true",
        help="Also generate an SVG energy-comparison graph "
        "(next to --output, with a .svg extension).",
    )
    add_version_option(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_setup(level="WARNING")

    if args.input is not None:
        files = list(args.input)
    else:
        files = read_input_list(args.inputfile)
    if not files:
        raise ValueError("No input Gaussian files were provided.")

    rows = collect_rows(files)

    output = Path(args.output)
    if args.json:
        output.write_text(json.dumps(to_json(rows), indent=2) + "\n")
    else:
        output.write_text(format_text_output(rows))

    if args.figure:
        svgpath = str(output.with_suffix(".svg"))
        make_figure(rows, args.title, svgpath)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
