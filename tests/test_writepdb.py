"""Tests for the ``oniomtools writepdb`` subcommand (oniomtools/writepdb.py)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from oniomtools.utils import count_optimization_steps
from oniomtools.writepdb import extract_to_pdb, parse_omit_spec, parse_step_spec

TESTFILES = Path(__file__).parent.parent / "testfiles" / "writepdb"
TEMPLATE = TESTFILES / "mini.pdb"
MINI_LOG = TESTFILES / "mini.log"

# Full-precision coordinates injected into mini.log (step -> list of (x, y, z)).
STEP_COORDS = {
    1: [
        (10.123456, 10.234567, 10.345678),
        (11.111111, -11.222222, 11.333333),
        (-12.987654, 12.876543, 12.765432),
        (13.100000, 13.200000, -13.300000),
    ],
    2: [
        (20.123456, 20.234567, 20.345678),
        (21.111111, -21.222222, 21.333333),
        (-22.987654, 22.876543, 22.765432),
        (23.100000, 23.200000, -23.300000),
    ],
    3: [
        (30.123456, 30.234567, 30.345678),
        (31.111111, -31.222222, 31.333333),
        (-32.987654, 32.876543, 32.765432),
        (33.100000, 33.200000, -33.300000),
    ],
}


def _rounded(step: int) -> list[tuple[float, float, float]]:
    """Coordinates of ``step`` rounded exactly as ``%8.3f`` would render them."""
    return [tuple(float(f"{v:.3f}") for v in xyz) for xyz in STEP_COORDS[step]]


def _approx_coords(coords: list[tuple[float, float, float]]):
    """``pytest.approx`` for a list of (x, y, z); pytest>=9 rejects nested lists."""
    return pytest.approx(np.asarray(coords, dtype=float))


def _atom_lines(path: Path) -> list[str]:
    return [
        ln for ln in path.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))
    ]


def _parse_xyz(line: str) -> tuple[float, float, float]:
    """Parse coordinates from PDB columns 31-54 (0-indexed 30:54)."""
    return (
        float(line[30:38]),
        float(line[38:46]),
        float(line[46:54]),
    )


def _run_writepdb(
    out: Path, *extra: str, log: Path = MINI_LOG
) -> subprocess.CompletedProcess[str]:
    """Run ``oniomtools writepdb`` on the mini fixtures, adding ``extra`` args."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "oniomtools",
            "writepdb",
            "-i",
            str(log),
            "-t",
            str(TEMPLATE),
            "-o",
            str(out),
            *extra,
        ],
        capture_output=True,
        text=True,
    )


def _log_with_completed(tmp_path: Path) -> Path:
    """mini.log with an extra orientation block after ``Optimization completed.``

    Reproduces the Gaussian pattern where the converged geometry is re-printed
    once more after ``Optimization completed.`` (a duplicate of the last step).
    The 3 opt-step blocks precede the completion line; the 4th block follows it.
    """
    base = MINI_LOG.read_text().replace(" Normal termination of Gaussian 16.\n", "")
    trailer = (
        " Optimization completed.\n"
        "\n"
        "                         Input orientation:\n"
        " -----------------------------------------------------------------\n"
        " Center     Atomic      Atomic             Coordinates (Angstroms)\n"
        " Number     Number       Type             X           Y           Z\n"
        " -----------------------------------------------------------------\n"
        "      1          7        20001020       30.123456   30.234567   30.345678\n"
        "      2          1        20001029       31.111111  -31.222222   31.333333\n"
        "      3          6        20001030      -32.987654   32.876543   32.765432\n"
        "      4          8        20001040       33.100000   33.200000  -33.300000\n"
        " -----------------------------------------------------------------\n"
        " Normal termination of Gaussian 16.\n"
    )
    log = tmp_path / "completed.log"
    log.write_text(base + trailer)
    return log


def _model_serials(text: str) -> list[int]:
    return [int(ln.split()[1]) for ln in text.splitlines() if ln.startswith("MODEL")]


def _model_coords(text: str) -> list[list[tuple[float, float, float]]]:
    """Return per-model coordinate lists (splits on MODEL, drops preamble)."""
    coords = []
    for block in text.split("MODEL")[1:]:
        atom_lines = [
            ln for ln in block.splitlines() if ln.startswith(("ATOM", "HETATM"))
        ]
        coords.append([_parse_xyz(ln) for ln in atom_lines])
    return coords


class TestParseStepSpec:
    @pytest.mark.parametrize(
        "spec,expected",
        [("3", [3]), ("0", [0]), ("1-3", [1, 2, 3]), ("2-2", [2])],
    )
    def test_valid(self, spec, expected):
        assert parse_step_spec(spec) == expected

    @pytest.mark.parametrize("spec", ["3-1", "0-2", "abc", "", "1-"])
    def test_invalid(self, spec):
        with pytest.raises(ValueError):
            parse_step_spec(spec)


class TestParseOmitSpec:
    @pytest.mark.parametrize(
        "spec,expected",
        [("7,17", [7, 17]), (" 7 , 17 ", [7, 17]), ("5", [5]), ("1,1,2", [1, 1, 2])],
    )
    def test_valid(self, spec, expected):
        assert parse_omit_spec(spec) == expected

    @pytest.mark.parametrize("spec", ["", "7,", "a", "0", "-1", "7,,17", "1.5"])
    def test_invalid(self, spec):
        with pytest.raises(ValueError):
            parse_omit_spec(spec)


class TestSingleModel:
    @pytest.mark.parametrize("number,step", [(1, 1), (2, 2), (0, 3)])
    def test_coords_match_and_rounded(self, tmp_path, number, step):
        out = tmp_path / "out.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(out), [number])
        got = [_parse_xyz(ln) for ln in _atom_lines(out)]
        assert got == _approx_coords(_rounded(step))

    def test_non_coordinate_lines_preserved(self, tmp_path):
        out = tmp_path / "out.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(out), [1])
        out_lines = out.read_text().splitlines()
        template_lines = TEMPLATE.read_text().splitlines()
        assert out_lines[0] == template_lines[0]  # REMARK
        assert "TER" in out_lines
        assert out_lines[-1] == "END"
        # Non-coordinate columns of atom records are preserved verbatim.
        for t, o in zip(template_lines, out_lines, strict=True):
            if t.startswith(("ATOM", "HETATM")):
                assert t[:30] == o[:30]  # record/serial/name/residue
                assert t[54:] == o[54:]  # occupancy/B-factor/element

    def test_single_has_no_model_records(self, tmp_path):
        out = tmp_path / "out.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(out), [0])
        text = out.read_text()
        assert "MODEL" not in text
        assert "ENDMDL" not in text


class TestMultiModel:
    def test_range_writes_multimodel(self, tmp_path):
        out = tmp_path / "out.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(out), [1, 2, 3])
        lines = out.read_text().splitlines()
        assert sum(ln.startswith("MODEL") for ln in lines) == 3
        assert lines.count("ENDMDL") == 3
        # exactly one bare END, at the very end
        assert lines[-1] == "END"
        assert lines.count("END") == 1
        # TER appears inside each model
        assert lines.count("TER") == 3

    def test_model_serials_sequential(self, tmp_path):
        out = tmp_path / "out.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(out), [1, 2, 3])
        serials = [
            int(ln.split()[1])
            for ln in out.read_text().splitlines()
            if ln.startswith("MODEL")
        ]
        assert serials == [1, 2, 3]

    def test_each_model_has_its_step_coords(self, tmp_path):
        out = tmp_path / "out.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(out), [1, 2, 3])
        # Split into models and check coordinates per model.
        text = out.read_text()
        blocks = text.split("MODEL")[1:]  # drop preamble
        assert len(blocks) == 3
        for step, block in zip((1, 2, 3), blocks, strict=True):
            atom_lines = [
                ln for ln in block.splitlines() if ln.startswith(("ATOM", "HETATM"))
            ]
            got = [_parse_xyz(ln) for ln in atom_lines]
            assert got == _approx_coords(_rounded(step))


class TestReverse:
    """`-r`/`--reverse` writes the selected steps in reverse order while the
    MODEL serials still count up from 1 (only the coordinates are reversed).
    """

    def test_reversed_steps_via_cli(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "writepdb",
                "-i",
                str(MINI_LOG),
                "-t",
                str(TEMPLATE),
                "-o",
                str(out),
                "-n",
                "1-3",
                "-r",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        # MODEL serials still ascend 1, 2, 3.
        serials = [
            int(ln.split()[1]) for ln in text.splitlines() if ln.startswith("MODEL")
        ]
        assert serials == [1, 2, 3]
        # But the coordinates come from steps 3, 2, 1 in that order.
        blocks = text.split("MODEL")[1:]
        for step, block in zip((3, 2, 1), blocks, strict=True):
            atom_lines = [
                ln for ln in block.splitlines() if ln.startswith(("ATOM", "HETATM"))
            ]
            got = [_parse_xyz(ln) for ln in atom_lines]
            assert got == _approx_coords(_rounded(step))

    def test_reverse_matches_manual_reversed_steps(self, tmp_path):
        """`-n 1-3 -r` must equal calling extract_to_pdb with [3, 2, 1]."""
        forward = tmp_path / "rev.pdb"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "writepdb",
                "-i",
                str(MINI_LOG),
                "-t",
                str(TEMPLATE),
                "-o",
                str(forward),
                "-n",
                "1-3",
                "-r",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        manual = tmp_path / "manual.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(manual), [3, 2, 1])
        assert forward.read_text() == manual.read_text()

    def test_reverse_single_step_is_noop(self, tmp_path):
        """Reversing a single step (e.g. -n 0) changes nothing."""
        plain = tmp_path / "plain.pdb"
        rev = tmp_path / "rev.pdb"
        extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(plain), [0])
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "writepdb",
                "-i",
                str(MINI_LOG),
                "-t",
                str(TEMPLATE),
                "-o",
                str(rev),
                "-n",
                "0",
                "-r",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert rev.read_text() == plain.read_text()


class TestDefaultAllSteps:
    """Omitting ``-n`` writes every optimization step in the log (1..N)."""

    def test_default_writes_all_steps(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = _run_writepdb(out)  # no -n
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        assert _model_serials(text) == [1, 2, 3]
        for step, got in zip((1, 2, 3), _model_coords(text), strict=True):
            assert got == _approx_coords(_rounded(step))


class TestOptimizationCompleted:
    """The orientation block re-printed after ``Optimization completed.`` (a
    duplicate of the last step) is excluded from the default selection.
    """

    def test_count_excludes_post_completed_block(self, tmp_path):
        log = _log_with_completed(tmp_path)
        # 4 orientation blocks total, but only 3 precede "Optimization completed."
        assert count_optimization_steps(str(log)) == 3

    def test_count_without_completed_counts_all(self):
        # mini.log has no completion line -> every block counts.
        assert count_optimization_steps(str(MINI_LOG)) == 3

    def test_default_excludes_post_completed_block(self, tmp_path):
        out = tmp_path / "out.pdb"
        log = _log_with_completed(tmp_path)
        result = _run_writepdb(out, log=log)  # no -n -> all opt steps
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        # Only the 3 opt-step blocks are written; the trailing duplicate is gone.
        assert _model_serials(text) == [1, 2, 3]
        for step, got in zip((1, 2, 3), _model_coords(text), strict=True):
            assert got == _approx_coords(_rounded(step))

    def test_debug_reports_optimization_steps(self, tmp_path):
        out = tmp_path / "out.pdb"
        log = _log_with_completed(tmp_path)
        result = _run_writepdb(out, "-d", log=log)
        assert result.returncode == 0, result.stderr
        # DEBUG (via -d) reports the excluded count, not the raw 4 blocks.
        assert "There are 3 optimization steps" in result.stderr


class TestOmit:
    """`-m`/`--omit` drops the named steps; the rest keep sequential serials."""

    def test_omit_middle_step_via_range(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = _run_writepdb(out, "-n", "1-3", "-m", "2")
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        # step 2 dropped -> two models, serials renumbered 1, 2.
        assert _model_serials(text) == [1, 2]
        got = _model_coords(text)
        assert got[0] == _approx_coords(_rounded(1))
        assert got[1] == _approx_coords(_rounded(3))

    def test_omit_with_default_range(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = _run_writepdb(out, "-m", "2")  # default -n covers 1..3
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        assert _model_serials(text) == [1, 2]
        got = _model_coords(text)
        assert got[0] == _approx_coords(_rounded(1))
        assert got[1] == _approx_coords(_rounded(3))

    def test_omit_out_of_range_step_errors_early(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = _run_writepdb(out, "-n", "1-3", "-m", "5")
        assert result.returncode != 0
        assert not out.exists()
        assert "Cannot omit" in result.stderr

    def test_omit_all_steps_errors(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = _run_writepdb(out, "-n", "1-3", "-m", "1,2,3")
        assert result.returncode != 0
        assert not out.exists()

    def test_omit_combined_with_reverse(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = _run_writepdb(out, "-n", "1-3", "-m", "2", "-r")
        assert result.returncode == 0, result.stderr
        text = out.read_text()
        # remaining steps 1,3 -> reversed to 3,1; serials still 1,2.
        assert _model_serials(text) == [1, 2]
        got = _model_coords(text)
        assert got[0] == _approx_coords(_rounded(3))
        assert got[1] == _approx_coords(_rounded(1))


class TestErrors:
    def test_atom_count_mismatch_raises(self, tmp_path):
        bad = tmp_path / "bad.pdb"
        bad.write_text(
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00"
            "           N\n"
            "ATOM      2  H   ALA A   1       1.000   1.000   1.000  1.00  0.00"
            "           H\nEND\n"
        )
        with pytest.raises(ValueError, match="Atom count mismatch"):
            extract_to_pdb(str(MINI_LOG), str(bad), str(tmp_path / "o.pdb"), [1])

    def test_no_atom_records_raises(self, tmp_path):
        empty = tmp_path / "empty.pdb"
        empty.write_text("REMARK only\nEND\n")
        with pytest.raises(ValueError, match="No ATOM/HETATM"):
            extract_to_pdb(str(MINI_LOG), str(empty), str(tmp_path / "o.pdb"), [1])

    def test_out_of_range_step_raises(self, tmp_path):
        with pytest.raises(ValueError, match="only 3 orientation"):
            extract_to_pdb(str(MINI_LOG), str(TEMPLATE), str(tmp_path / "o.pdb"), [9])


class TestCliEndToEnd:
    def test_writes_multimodel_output(self, tmp_path):
        out = tmp_path / "out.pdb"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "writepdb",
                "-i",
                str(MINI_LOG),
                "-t",
                str(TEMPLATE),
                "-o",
                str(out),
                "-n",
                "1-3",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert out.exists()
        assert out.read_text().count("ENDMDL") == 3

    def test_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "oniomtools", "writepdb", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        for needle in ("--inputlog", "--template", "--output", "--number"):
            assert needle in result.stdout
