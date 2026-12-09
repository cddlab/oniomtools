import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from oniomtools.monitor import (
    extract_energies_and_dipole,
    extract_log_summary,
    print_optimization_table,
    report_status_message,
)

TESTFILES = Path(__file__).parent.parent / "testfiles"
LOGFILE = TESTFILES / "ts3_d73.log"


class TestExtractEnergiesAndDipole:
    def test_two_layer_final_values(self):
        values, is_three_layer, is_normal = extract_energies_and_dipole(str(LOGFILE))
        assert is_three_layer is False
        assert is_normal is True
        assert values.lowmodel[-1] == pytest.approx(8.302224173733)
        assert values.highmodel[-1] == pytest.approx(-1472.705214349984)
        assert values.lowreal[-1] == pytest.approx(-19.167132596922)
        assert values.lowreal_model[-1] == pytest.approx(-27.469356770655)

    def test_step_count(self):
        values, _, _ = extract_energies_and_dipole(str(LOGFILE))
        assert len(values.extrapolated_energies) == 6

    def test_dipole_last_value_only(self):
        values, _, _ = extract_energies_and_dipole(str(LOGFILE))
        np.testing.assert_allclose(
            values.dipole_moments, [-1977.7451, -1992.7681, -1985.3100, 3438.6126]
        )

    def test_three_layer_synthetic(self, tmp_path):
        # No real 3-layer fixture exists in testfiles/; this exercises the
        # gridpoint-extraction/layer-detection logic against a synthetic
        # excerpt matching the documented ESPT::Oniom.pm gridpoint 1-6
        # sequence. The 3-layer *output formatting* is not covered here.
        text = (
            " ONIOM: gridpoint  1 method:  low   system:  model energy:     1.000000\n"
            " ONIOM: gridpoint  2 method:  med   system:  model energy:     2.000000\n"
            " ONIOM: gridpoint  3 method:  low   system:  mid   energy:     3.000000\n"
            " ONIOM: gridpoint  4 method:  high  system:  model energy:     4.000000\n"
            " ONIOM: gridpoint  5 method:  med   system:  mid   energy:     5.000000\n"
            " ONIOM: gridpoint  6 method:  low   system:  real  energy:     6.000000\n"
            " ONIOM: extrapolated energy =   -10.000000\n"
        )
        f = tmp_path / "synthetic_three_layer.log"
        f.write_text(text)
        values, is_three_layer, is_normal = extract_energies_and_dipole(str(f))
        assert is_three_layer is True
        assert is_normal is False
        assert values.highmodel[-1] == 4.0
        assert values.medmid[-1] == 5.0
        assert values.medmodel[-1] == 2.0
        assert values.lowmid[-1] == 3.0

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.log"
        f.write_text("")
        values, is_three_layer, is_normal = extract_energies_and_dipole(str(f))
        assert len(values.extrapolated_energies) == 0
        assert is_three_layer is False
        assert is_normal is False


class TestChunkedReading:
    @pytest.mark.parametrize("chunk_size", [100, 1000, 4096, 65537])
    def test_chunk_boundaries_do_not_change_results(self, chunk_size):
        ref, ref_three, ref_normal = extract_energies_and_dipole(str(LOGFILE))
        values, is_three_layer, is_normal = extract_energies_and_dipole(
            str(LOGFILE), chunk_size=chunk_size
        )
        assert is_three_layer == ref_three
        assert is_normal == ref_normal
        for field in (
            "extrapolated_energies",
            "dipole_moments",
            "lowmodel",
            "highmodel",
            "lowreal",
            "lowreal_model",
        ):
            np.testing.assert_array_equal(
                getattr(values, field), getattr(ref, field), err_msg=field
            )

    @pytest.mark.parametrize("split", range(1, 19))
    def test_normal_termination_across_chunk_boundary(self, tmp_path, split):
        f = tmp_path / "term.log"
        prefix = "x" * (64 - split)
        f.write_text(prefix + " Normal termination of Gaussian 16\n")
        _, _, is_normal = extract_energies_and_dipole(str(f), chunk_size=64)
        assert is_normal is True

    def test_long_tail_without_oniom_lines(self, tmp_path):
        # A long stretch with no "ONIOM:" after the last match must neither be
        # carried over indefinitely nor drop the final match.
        text = (
            " ONIOM: gridpoint  1 method:  low   system:  model energy:     1.500000\n"
            " ONIOM: gridpoint  2 method:  high  system:  model energy:     2.500000\n"
            " ONIOM: gridpoint  3 method:  low   system:  real  energy:     3.500000\n"
            " ONIOM: extrapolated energy =   -10.250000\n" + "filler line\n" * 5000
        )
        f = tmp_path / "tail.log"
        f.write_text(text)
        values, _, _ = extract_energies_and_dipole(str(f), chunk_size=97)
        assert values.extrapolated_energies.tolist() == [-10.25]
        assert values.lowreal_model.tolist() == [2.0]


class TestOptimizationTable:
    def test_last_step_is_zero(self, capsys):
        values, is_three_layer, _ = extract_energies_and_dipole(str(LOGFILE))
        print_optimization_table(values, is_three_layer)
        out = capsys.readouterr().out
        lines = [line for line in out.splitlines() if line.strip().startswith("6")]
        assert lines
        assert "0.000000" in lines[0]

    def test_first_step_matches_expected(self, capsys):
        values, is_three_layer, _ = extract_energies_and_dipole(str(LOGFILE))
        print_optimization_table(values, is_three_layer)
        out = capsys.readouterr().out
        assert "2.872687" in out
        assert "2.759118" in out
        assert "0.113569" in out


class TestCliEndToEnd:
    def test_monitor_o_d(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "monitor",
                "-o",
                "-d",
                "-i",
                str(LOGFILE),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        out = result.stdout
        assert "oniomtools monitor" in out
        assert (
            "Final ONIOM energy report for a two-layer ONIOM calculation (Hartree):"
            in out
        )
        assert "ONIOM Energy :" in out
        assert "3438.6126" in out
        assert "There are 6 steps" in out

    def test_monitor_without_flags_omits_dipole_and_table(self):
        result = subprocess.run(
            [sys.executable, "-m", "oniomtools", "monitor", "-i", str(LOGFILE)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "Dipole moment" not in result.stdout
        assert "OPT flag -o" not in result.stdout

    def test_monitor_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "oniomtools", "monitor", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "--inputlog" in result.stdout


class TestConvergenceStatus:
    def test_converged_log_is_detected(self):
        summary = extract_log_summary(str(LOGFILE))
        assert summary.is_normal_terminated is True
        assert summary.is_converged is True

    def test_log_without_stationary_point_is_not_converged(self, tmp_path):
        f = tmp_path / "sp.log"
        f.write_text(" SCF Done\n Normal termination of Gaussian 16\n")
        summary = extract_log_summary(str(f))
        assert summary.is_normal_terminated is True
        assert summary.is_converged is False

    @pytest.mark.parametrize("split", range(1, 22))
    def test_stationary_point_across_chunk_boundary(self, tmp_path, split):
        f = tmp_path / "conv.log"
        prefix = "x" * (64 - split)
        f.write_text(prefix + "    -- Stationary point found.\n")
        summary = extract_log_summary(str(f), chunk_size=64)
        assert summary.is_converged is True

    def test_legacy_tuple_api_is_unchanged(self):
        values, is_three_layer, is_normal = extract_energies_and_dipole(str(LOGFILE))
        summary = extract_log_summary(str(LOGFILE))
        assert is_three_layer == summary.is_three_layer
        assert is_normal == summary.is_normal_terminated
        np.testing.assert_array_equal(
            values.extrapolated_energies, summary.values.extrapolated_energies
        )

    @pytest.mark.parametrize(
        ("is_converged", "is_normal", "expected"),
        [
            (True, True, "final converged structure"),
            (False, True, "last step recorded in the log"),
            (False, False, "unfinished geometry optimization"),
        ],
    )
    def test_report_status_message(self, is_converged, is_normal, expected):
        assert expected in report_status_message(is_converged, is_normal)

    def test_cli_does_not_call_converged_job_unfinished(self):
        result = subprocess.run(
            [sys.executable, "-m", "oniomtools", "monitor", "-i", str(LOGFILE)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "unfinished" not in result.stdout
        assert "final converged structure" in result.stdout
