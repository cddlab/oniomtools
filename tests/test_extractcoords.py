"""Tests for the ``oniomtools extractcoords`` subcommand (oniomtools/extractcoords.py)."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from oniomtools.extractcoords import extract_coords, select_frame

TESTFILES = Path(__file__).parent.parent / "testfiles" / "extractcoords"
TEMPLATE = TESTFILES / "template.gjf"
MINI_LOG = TESTFILES / "mini.log"

# Expected coordinates injected into mini.log (step -> list of (x, y, z)).
STEP_COORDS = {
    1: [
        (10.1, 10.2, 10.3),
        (11.1, -11.2, 11.3),
        (-12.1, 12.2, 12.3),
        (13.1, 13.2, -13.3),
    ],
    2: [
        (20.1, 20.2, 20.3),
        (21.1, -21.2, 21.3),
        (-22.1, 22.2, 22.3),
        (23.1, 23.2, -23.3),
    ],
    3: [
        (30.1, 30.2, 30.3),
        (31.1, -31.2, 31.3),
        (-32.1, 32.2, 32.3),
        (33.1, 33.2, -33.3),
    ],
}


def _approx_coords(coords: list[tuple[float, float, float]]):
    """``pytest.approx`` for a list of (x, y, z); pytest>=9 rejects nested lists."""
    return pytest.approx(np.asarray(coords, dtype=float))


def _coord_lines(path: Path) -> list[str]:
    """Return the coordinate lines of a gjf (between charge/mult and blank)."""
    lines = path.read_text().splitlines()
    out: list[str] = []
    started = False
    for line in lines:
        if re.match(r"^-?\d+\s+\d+", line):
            started = True
            continue
        if started:
            if not line.strip():
                break
            out.append(line)
    return out


def _parse_xyz(coord_line: str) -> tuple[float, float, float]:
    m = re.match(
        r"^\s*\S+\s+\S+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", coord_line
    )
    assert m, f"could not parse coords from: {coord_line!r}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


class TestSelectFrame:
    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_returns_requested_block(self, number):
        frame = select_frame(str(MINI_LOG), number)
        assert [(x, y, z) for _, x, y, z in frame] == _approx_coords(
            STEP_COORDS[number]
        )
        # Elements: N, H, C, O
        assert [z for z, *_ in frame] == [7, 1, 6, 8]

    def test_zero_selects_last(self):
        assert select_frame(str(MINI_LOG), 0) == select_frame(str(MINI_LOG), 3)

    def test_out_of_range_raises(self):
        with pytest.raises(ValueError, match="only 3 orientation"):
            select_frame(str(MINI_LOG), 9)

    def test_negative_raises(self):
        with pytest.raises(ValueError, match=">= 0"):
            select_frame(str(MINI_LOG), -1)

    def test_empty_log_raises(self, tmp_path):
        empty = tmp_path / "empty.log"
        empty.write_text("")
        with pytest.raises(ValueError, match="No orientation block"):
            select_frame(str(empty), 0)


class TestExtractCoords:
    @pytest.mark.parametrize("number,expected_step", [(1, 1), (2, 2), (0, 3)])
    def test_coords_match_step(self, tmp_path, number, expected_step):
        out = tmp_path / "out.gjf"
        extract_coords(str(TEMPLATE), str(MINI_LOG), number, str(out))
        coord_lines = _coord_lines(out)
        assert len(coord_lines) == 4
        got = [_parse_xyz(line) for line in coord_lines]
        assert got == _approx_coords(STEP_COORDS[expected_step])

    def test_non_coordinate_lines_preserved(self, tmp_path):
        out = tmp_path / "out.gjf"
        extract_coords(str(TEMPLATE), str(MINI_LOG), 1, str(out))
        template_lines = TEMPLATE.read_text().splitlines()
        out_lines = out.read_text().splitlines()
        assert len(template_lines) == len(out_lines)
        # Identify coordinate-line indices in the template and skip them; every
        # other line must be byte-identical.
        coord_start = (
            next(
                i
                for i, ln in enumerate(template_lines)
                if re.match(r"^-?\d+\s+\d+", ln)
            )
            + 1
        )
        coord_idx = set(range(coord_start, coord_start + 4))
        for i, (t, o) in enumerate(zip(template_lines, out_lines, strict=True)):
            if i not in coord_idx:
                assert t == o, f"non-coord line {i} changed: {t!r} -> {o!r}"

    def test_layers_and_specs_preserved(self, tmp_path):
        out = tmp_path / "out.gjf"
        extract_coords(str(TEMPLATE), str(MINI_LOG), 1, str(out))
        coord_lines = _coord_lines(out)
        # Atom spec (token 0), freeze flag (token 1) and layer (last token) kept.
        assert coord_lines[0].split()[0] == "N-N3-0.159200"
        assert coord_lines[0].split()[1] == "-1"
        assert coord_lines[0].split()[-1] == "L"
        assert coord_lines[2].split()[0] == "C-CA--0.492300"
        assert coord_lines[2].split()[-1] == "H"

    def test_columns_are_aligned(self, tmp_path):
        """The x/y/z columns must line up regardless of the template's ragged
        input spacing (this is the deliberate divergence from the Perl tool).

        With right-justified fixed-width fields the decimal points align (a
        leading sign shifts the first digit but not the point)."""
        out = tmp_path / "out.gjf"
        extract_coords(str(TEMPLATE), str(MINI_LOG), 1, str(out))
        coord_lines = _coord_lines(out)

        def dot_columns(line: str) -> tuple[int, int, int]:
            # Absolute column of each coordinate's decimal point. The triple
            # regex starts at x (the atom-spec charge is followed by the integer
            # freeze flag, not another N.NNNNNN token, so it is not matched).
            m = re.search(r"(-?\d+\.\d{6})\s+(-?\d+\.\d{6})\s+(-?\d+\.\d{6})", line)
            assert m, line
            return tuple(m.start(g) + m.group(g).index(".") for g in (1, 2, 3))

        columns = {dot_columns(line) for line in coord_lines}
        assert len(columns) == 1, f"coordinate columns not aligned: {columns}"

    def test_atom_count_mismatch_raises(self, tmp_path):
        # Template with a different atom count than the log (log has 4 atoms).
        bad = tmp_path / "bad.gjf"
        bad.write_text(
            "%chk=x.chk\n#p opt\n\ntitle\n\n0 1 0 1 0 1\n"
            " N-N3-0.159200 -1 0.0 0.0 0.0 L\n"
            " H-H-0.198400 -1 1.0 1.0 1.0 L\n\n"
        )
        with pytest.raises(ValueError, match="Atom count mismatch"):
            extract_coords(str(bad), str(MINI_LOG), 1, str(tmp_path / "o.gjf"))


class TestDebugOutput:
    def _capture(self, template, log, number, out):
        from loguru import logger

        messages: list[str] = []
        sink_id = logger.add(messages.append, level="DEBUG", format="{message}")
        try:
            extract_coords(str(template), str(log), number, str(out))
        finally:
            logger.remove(sink_id)
        return "".join(messages)

    def test_last_structure_report(self, tmp_path):
        out = tmp_path / "out.gjf"
        text = self._capture(TEMPLATE, MINI_LOG, 0, out)
        assert f"Gaussian out file is {MINI_LOG}" in text
        assert (
            f"Gaussian oniom input file {TEMPLATE} is used as template input file."
            in text
        )
        assert f"Gaussian oniom new input file is {out}." in text
        assert "The last structure will be taken from log file." in text
        assert "There are 4 atoms in LOG file." in text
        assert f"There are 3 structures in {MINI_LOG}." in text

    def test_specific_structure_report(self, tmp_path):
        out = tmp_path / "out.gjf"
        text = self._capture(TEMPLATE, MINI_LOG, 2, out)
        assert "Structure No. 2 will be taken from log file." in text
        assert "The last structure" not in text


class TestCliEndToEnd:
    def test_extractcoords_writes_output(self, tmp_path):
        out = tmp_path / "out.gjf"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "extractcoords",
                "-t",
                str(TEMPLATE),
                "-i",
                str(MINI_LOG),
                "-n",
                "0",
                "-o",
                str(out),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert out.exists()
        got = [_parse_xyz(line) for line in _coord_lines(out)]
        assert got == _approx_coords(STEP_COORDS[3])

    def test_extractcoords_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "oniomtools", "extractcoords", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        for needle in ("--template", "--inputlog", "--number", "--output"):
            assert needle in result.stdout
