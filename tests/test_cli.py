"""Tests for the unified ``oniomtools`` CLI dispatcher (oniomtools/cli.py)."""

import subprocess
import sys
from pathlib import Path

import pytest

from oniomtools import cli

TRANSGEOM_FILES = Path(__file__).parent.parent / "testfiles" / "transgeom"


@pytest.fixture(autouse=True)
def _restore_argv():
    """cli.main() rewrites sys.argv to delegate; restore it after each test."""
    saved = sys.argv[:]
    yield
    sys.argv = saved


class TestTopLevel:
    def test_no_args_prints_help_and_returns_1(self, capsys):
        rc = cli.main([])
        captured = capsys.readouterr()
        assert rc == 1
        # usage hint goes to stderr (git-like behaviour)
        combined = captured.out + captured.err
        assert "<command>" in combined
        for name in (
            "pdb2oniom",
            "atomfit",
            "transgeom",
            "monitor",
            "extractcoords",
            "writepdb",
            "gtable",
        ):
            assert name in combined

    def test_help_lists_all_subcommands(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        for name in ("pdb2oniom", "atomfit", "transgeom"):
            assert name in out

    def test_version(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--version"])
        assert exc.value.code == 0
        assert "oniomtools" in capsys.readouterr().out

    def test_unknown_command_exits_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["bogus"])
        assert exc.value.code == 2
        assert "invalid choice" in capsys.readouterr().err


class TestSubcommandHelpDelegation:
    """`oniomtools <sub> --help` must show the sub-tool's own full help,
    with prog rewritten to 'oniomtools <sub>' (proves the argv rewrite works).
    """

    @pytest.mark.parametrize(
        "sub,needle",
        [
            ("transgeom", "--partgjf"),
            ("atomfit", "--refatoms"),
            ("monitor", "--inputlog"),
            ("extractcoords", "--template"),
            ("writepdb", "--template"),
            ("gtable", "--inputfile"),
        ],
    )
    def test_help_shows_subcommand_args(self, sub, needle, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main([sub, "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert out.startswith(f"usage: oniomtools {sub}")
        assert needle in out


class TestArgNamespaceIsolation:
    """-i/-o/-d mean different things per tool; confirm each subcommand routes
    to its own parser rather than a shared global one (no cross-contamination).
    """

    def test_atomfit_namespace(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["atomfit", "--help"])
        out = capsys.readouterr().out
        assert "--input" in out
        assert "--reverse" in out
        assert "--last" in out

    def test_transgeom_namespace(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["transgeom", "--help"])
        out = capsys.readouterr().out
        assert "--partgjf" in out
        assert "--fullgjf" in out

    def test_monitor_namespace(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["monitor", "--help"])
        out = capsys.readouterr().out
        assert "--inputlog" in out
        assert "--opt" in out
        assert "--dipole" in out

    def test_extractcoords_namespace(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["extractcoords", "--help"])
        out = capsys.readouterr().out
        assert "--template" in out
        assert "--inputlog" in out
        assert "--number" in out
        assert "--output" in out

    def test_writepdb_namespace(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["writepdb", "--help"])
        out = capsys.readouterr().out
        assert "--template" in out
        assert "--inputlog" in out
        assert "--number" in out
        assert "--output" in out

    def test_gtable_namespace(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["gtable", "--help"])
        out = capsys.readouterr().out
        assert "--input" in out
        assert "--inputfile" in out
        assert "--json" in out
        assert "--figure" in out


class TestEndToEnd:
    """Run the real entry point as a subprocess. transgeom is dependency-light
    (no rdkit/parmed), so it is a fast, reliable end-to-end smoke test.
    """

    def test_python_m_transgeom(self, tmp_path):
        output = tmp_path / "out.gjf"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "oniomtools",
                "transgeom",
                "-pg",
                str(TRANSGEOM_FILES / "val_part_newinput.gjf"),
                "-po",
                str(TRANSGEOM_FILES / "val_part_newinput.gjf.onb"),
                "-fg",
                str(TRANSGEOM_FILES / "val_newinput.gjf"),
                "-fo",
                str(TRANSGEOM_FILES / "val_newinput.gjf.onb"),
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert output.exists()
