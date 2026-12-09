"""Tests for the ``oniomtools gtable`` subcommand (oniomtools/gtable.py)."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from oniomtools.gtable import (
    _LEVEL_HALF_WIDTH,
    GtableRow,
    _relative_rows,
    build_figure,
    collect_rows,
    format_markdown_table,
    read_input_list,
    to_json,
)
from oniomtools.utils import HFtoKcalmol

TESTFILES = Path(__file__).parent.parent / "testfiles" / "gtable"
A_LOG = TESTFILES / "a.log"
B_LOG = TESTFILES / "b.log"
C_LOG = TESTFILES / "c.log"
LIST_TXT = TESTFILES / "list.txt"

# Known final-step values baked into the fixtures.
EXPECTED = {
    "a.log": (-110.300000, -100.500000, 0.200000, -10.500000, -10.700000),
    "b.log": (-110.100000, -100.300000, 0.400000, -10.200000, -10.600000),
    "c.log": (-110.500000, -100.800000, 0.100000, -10.900000, -11.000000),
}


class TestCollectRows:
    def test_final_values_match_fixtures(self):
        rows = collect_rows([str(A_LOG), str(B_LOG), str(C_LOG)])
        assert [r.filename for r in rows] == ["a.log", "b.log", "c.log"]
        for row in rows:
            exp = EXPECTED[row.filename]
            assert row.oniom_total == pytest.approx(exp[0])
            assert row.model_high == pytest.approx(exp[1])
            assert row.model_low == pytest.approx(exp[2])
            assert row.real_low == pytest.approx(exp[3])
            assert row.real_model_low == pytest.approx(exp[4])

    def test_real_model_low_is_real_minus_model(self):
        (row,) = collect_rows([str(A_LOG)])
        assert row.real_model_low == pytest.approx(row.real_low - row.model_low)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            collect_rows([str(TESTFILES / "does_not_exist.log")])

    def test_empty_data_raises(self, tmp_path):
        f = tmp_path / "empty.log"
        f.write_text("no oniom data here\nNormal termination\n")
        with pytest.raises(ValueError, match="no ONIOM energy"):
            collect_rows([str(f)])

    def test_three_layer_raises(self, tmp_path):
        f = tmp_path / "three_layer.log"
        f.write_text(
            " ONIOM: gridpoint  1 method:  low   system:  model energy:     1.000000\n"
            " ONIOM: gridpoint  2 method:  med   system:  model energy:     2.000000\n"
            " ONIOM: gridpoint  3 method:  low   system:  mid   energy:     3.000000\n"
            " ONIOM: gridpoint  4 method:  high  system:  model energy:     4.000000\n"
            " ONIOM: gridpoint  5 method:  med   system:  mid   energy:     5.000000\n"
            " ONIOM: gridpoint  6 method:  low   system:  real  energy:     6.000000\n"
            " ONIOM: extrapolated energy =   -10.000000\n"
        )
        with pytest.raises(ValueError, match="three-layer"):
            collect_rows([str(f)])


class TestRelativeRows:
    def test_first_row_is_zero(self):
        rows = collect_rows([str(A_LOG), str(B_LOG), str(C_LOG)])
        rel = _relative_rows(rows)
        first = rel[0]
        assert first.oniom_total == pytest.approx(0.0)
        assert first.model_high == pytest.approx(0.0)
        assert first.model_low == pytest.approx(0.0)
        assert first.real_low == pytest.approx(0.0)
        assert first.real_model_low == pytest.approx(0.0)

    def test_relative_values_kcal_mol(self):
        rows = collect_rows([str(A_LOG), str(B_LOG), str(C_LOG)])
        rel = _relative_rows(rows)
        b = rel[1]
        # b - a, per column, times HFtoKcalmol.
        assert b.oniom_total == pytest.approx((-110.1 - -110.3) * HFtoKcalmol)
        assert b.real_low == pytest.approx((-10.2 - -10.5) * HFtoKcalmol)
        assert b.real_model_low == pytest.approx((-10.6 - -10.7) * HFtoKcalmol)


class TestMarkdownTable:
    def test_header_and_separator(self):
        rows = collect_rows([str(A_LOG)])
        table = format_markdown_table(rows)
        lines = table.splitlines()
        assert lines[0].startswith("| Gaussian File")
        assert "ONIOM Total Energy" in lines[0]
        assert "Real-Model Low" in lines[0]
        assert len(lines[1]) == len(lines[0])
        cells = lines[1].strip("|").split("|")
        assert len(cells) == lines[0].count("|") - 1
        assert all(set(c.strip()) == {"-"} for c in cells)

    def test_six_decimal_format(self):
        rows = collect_rows([str(A_LOG)])
        table = format_markdown_table(rows)
        assert "-110.300000" in table
        assert "-10.700000" in table


class TestJson:
    def test_json_structure(self):
        rows = collect_rows([str(A_LOG), str(B_LOG)])
        data = to_json(rows)
        assert set(data) == {"files", "relative_kcal_mol"}
        assert data["files"][0]["filename"] == "a.log"
        assert data["files"][0]["oniom_total"] == pytest.approx(-110.3)
        assert data["relative_kcal_mol"][0]["oniom_total"] == pytest.approx(0.0)


class TestFigure:
    @pytest.fixture
    def ax(self):
        import matplotlib.pyplot as plt

        rows = collect_rows([str(A_LOG), str(B_LOG), str(C_LOG)])
        fig = build_figure(rows, "Energy Comparison")
        yield fig.axes[0]
        plt.close(fig)

    @staticmethod
    def _collection(ax, gid):
        (coll,) = [c for c in ax.collections if c.get_gid() == gid]
        return coll

    def test_no_xlabel(self, ax):
        assert ax.get_xlabel() == ""

    def test_font_family_liberation_sans_then_arial(self, ax):
        assert ax.yaxis.label.get_family() == ["Liberation Sans", "Arial"]

    def test_only_liberation_sans_not_found_warning_is_hidden(self, ax, caplog):
        import logging

        fm_log = logging.getLogger("matplotlib.font_manager")
        with caplog.at_level(logging.WARNING, logger="matplotlib.font_manager"):
            fm_log.warning("findfont: Font family %r not found.", "Liberation Sans")
            fm_log.warning("findfont: Font family %r not found.", "Arial")
        messages = [r.getMessage() for r in caplog.records]
        assert "findfont: Font family 'Liberation Sans' not found." not in messages
        # Losing the Arial fallback too is still worth reporting.
        assert "findfont: Font family 'Arial' not found." in messages

    def test_no_legend(self, ax):
        assert ax.get_legend() is None

    def test_only_left_spine_visible(self, ax):
        assert ax.spines["left"].get_visible()
        for side in ("top", "bottom", "right"):
            assert not ax.spines[side].get_visible()

    def test_levels_are_black_lines_without_markers(self, ax):
        from matplotlib.colors import to_rgba

        # No circle markers / legend proxies: no Line2D artists at all.
        assert ax.get_lines() == []
        levels = self._collection(ax, "levels")
        assert len(levels.get_segments()) == 3
        assert all(tuple(c) == to_rgba("black") for c in levels.get_colors())

    def test_levels_at_relative_energies(self, ax):
        rows = collect_rows([str(A_LOG), str(B_LOG), str(C_LOG)])
        expected = [r.oniom_total for r in _relative_rows(rows)]
        levels = self._collection(ax, "levels")
        ys = [seg[0][1] for seg in levels.get_segments()]
        assert ys == pytest.approx(expected)

    def test_level_width_is_controlled_by_half_width(self, ax):
        segs = self._collection(ax, "levels").get_segments()
        for i, ((x0, _), (x1, _)) in enumerate(segs):
            assert x1 - x0 == pytest.approx(2 * _LEVEL_HALF_WIDTH)
            assert (x0 + x1) / 2 == pytest.approx(i)

    def test_connectors_join_adjacent_level_ends(self, ax):
        levels = self._collection(ax, "levels").get_segments()
        connectors = self._collection(ax, "connectors").get_segments()
        assert len(connectors) == len(levels) - 1
        for conn, left, right in zip(connectors, levels[:-1], levels[1:], strict=True):
            # Right end of one bar -> left end of the next bar.
            assert conn[0] == pytest.approx(left[1])
            assert conn[1] == pytest.approx(right[0])

    def test_connectors_are_dotted_black(self, ax):
        from matplotlib.colors import to_rgba

        connectors = self._collection(ax, "connectors")
        # A solid line has no dash pattern (None); a dotted one has.
        assert all(dashes is not None for _, dashes in connectors.get_linestyles())
        assert all(tuple(c) == to_rgba("black") for c in connectors.get_colors())

    def test_single_file_has_no_connectors(self):
        import matplotlib.pyplot as plt

        fig = build_figure(collect_rows([str(A_LOG)]), "Energy Comparison")
        try:
            connectors = self._collection(fig.axes[0], "connectors")
            assert len(connectors.get_segments()) == 0
        finally:
            plt.close(fig)

    def test_file_names_as_xticklabels(self, ax):
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["a.log", "b.log", "c.log"]


class TestReadInputList:
    def test_reads_paths_skipping_comments_and_blanks(self, tmp_path):
        f = tmp_path / "list.txt"
        f.write_text("# comment\n\nfoo.log\n  bar.log  \n")
        assert read_input_list(str(f)) == ["foo.log", "bar.log"]

    def test_missing_list_raises(self):
        with pytest.raises(FileNotFoundError):
            read_input_list(str(TESTFILES / "nope.txt"))

    def test_inputfile_matches_input_list(self):
        via_list = collect_rows(read_input_list(str(LIST_TXT)))
        via_args = collect_rows([str(A_LOG), str(B_LOG), str(C_LOG)])
        assert via_list == via_args


class TestCliEndToEnd:
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "oniomtools", "gtable", *args],
            capture_output=True,
            text=True,
        )

    def test_text_output_default_name(self, tmp_path):
        out = tmp_path / "gtable_output.txt"
        result = self._run("-i", str(A_LOG), str(B_LOG), str(C_LOG), "-o", str(out))
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        assert "Absolute values in Hartree:" in text
        assert "Relative values in kcal/mol:" in text
        assert "-110.300000" in text

    def test_json_output(self, tmp_path):
        out = tmp_path / "g.json"
        result = self._run("-i", str(A_LOG), str(B_LOG), "--json", "-o", str(out))
        assert result.returncode == 0, result.stderr
        data = json.loads(out.read_text())
        assert data["files"][1]["filename"] == "b.log"

    def test_inputfile_flag(self, tmp_path):
        out = tmp_path / "g.txt"
        result = self._run("-f", str(LIST_TXT), "-o", str(out))
        assert result.returncode == 0, result.stderr
        assert "a.log" in out.read_text()

    def test_figure_creates_svg(self, tmp_path):
        out = tmp_path / "g.txt"
        result = self._run("-i", str(A_LOG), str(B_LOG), "--figure", "-o", str(out))
        assert result.returncode == 0, result.stderr
        svg = tmp_path / "g.svg"
        assert svg.exists()
        assert "<svg" in svg.read_text()
        assert "Font family 'Liberation Sans' not found" not in result.stderr

    def test_mutually_exclusive_input_and_inputfile(self):
        result = self._run("-i", str(A_LOG), "-f", str(LIST_TXT))
        assert result.returncode != 0
        assert "not allowed with argument" in result.stderr

    def test_requires_input(self):
        result = self._run("-o", "whatever.txt")
        assert result.returncode != 0

    def test_help(self):
        result = self._run("--help")
        assert result.returncode == 0
        assert "usage: oniomtools gtable" in result.stdout


def test_gtablerow_is_frozen():
    row = GtableRow("x.log", 1.0, 2.0, 3.0, 4.0, 5.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.oniom_total = 9.0  # type: ignore[misc]
