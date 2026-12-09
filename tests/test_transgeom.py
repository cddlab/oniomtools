import re
from pathlib import Path

import pytest

from oniomtools.transgeom import (
    _AtomKey,
    _parse_onb,
    _update_line_coords,
    transgeom,
)

TESTFILES = Path(__file__).parent.parent / "testfiles" / "transgeom"

PART_GJF = TESTFILES / "val_part_newinput.gjf"
PART_ONB = TESTFILES / "val_part_newinput.gjf.onb"
FULL_GJF = TESTFILES / "val_newinput.gjf"
FULL_ONB = TESTFILES / "val_newinput.gjf.onb"
EXPECTED_GJF = TESTFILES / "expected_newinput.gjf"


def _extract_coord_block(filepath: Path) -> list[str]:
    """Return stripped coordinate lines from the coordinate block of a gjf file."""
    lines = filepath.read_text().splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if re.match(r"^-?\d+\s+\d+", line):
            start = i + 1
            break
    assert start is not None, f"charge/multiplicity line not found in {filepath}"
    coord_lines = []
    for line in lines[start:]:
        if not line.strip():
            break
        coord_lines.append(line.strip())
    return coord_lines


class TestParseOnb:
    def test_basic(self, tmp_path: Path) -> None:
        onb = tmp_path / "test.onb"
        onb.write_text(
            "N-N--0.382100    -1      48.196000     73.105000     43.396000  L    N  VAL    12\n"
            "O-OW--0.834000   -1      54.778000     52.085000     40.734000  L    O  WAT   546\n"
        )
        atoms = _parse_onb(onb)
        assert len(atoms) == 2
        assert atoms[0].key == _AtomKey(resname="VAL", resid=12, atomname="N")
        assert atoms[0].x == pytest.approx(48.196000)
        assert atoms[0].y == pytest.approx(73.105000)
        assert atoms[0].z == pytest.approx(43.396000)
        assert atoms[1].key == _AtomKey(resname="WAT", resid=546, atomname="O")

    def test_short_lines_skipped(self, tmp_path: Path) -> None:
        onb = tmp_path / "test.onb"
        onb.write_text(
            "# comment\n\nN-N--0.382100 -1 48.196 73.105 43.396 L N VAL 12\n"
        )
        atoms = _parse_onb(onb)
        assert len(atoms) == 1

    def test_real_partonb(self) -> None:
        atoms = _parse_onb(PART_ONB)
        assert len(atoms) == 92
        assert atoms[0].key == _AtomKey(resname="VAL", resid=12, atomname="N")

    def test_real_fullonb_contains_changed_atoms(self) -> None:
        atoms = _parse_onb(FULL_ONB)
        keys = {a.key for a in atoms}
        assert _AtomKey(resname="ILE", resid=113, atomname="N") in keys
        assert _AtomKey(resname="WAT", resid=546, atomname="O") in keys
        assert _AtomKey(resname="WAT", resid=548, atomname="O") in keys


class TestUpdateLineCoords:
    def test_basic_replacement(self) -> None:
        line = "N-N--0.415700     0      56.219000     46.739000     34.714000 L\n"
        result = _update_line_coords(line, 56.219111, 46.739111, 34.714111)
        assert "56.219111" in result
        assert "46.739111" in result
        assert "34.714111" in result

    def test_preserves_prefix_and_suffix(self) -> None:
        line = "N-N--0.415700     0      56.219000     46.739000     34.714000 L\n"
        result = _update_line_coords(line, 1.0, 2.0, 3.0)
        assert result.startswith("N-N--0.415700")
        assert result.endswith("L\n")

    def test_column_width_preserved(self) -> None:
        line = "N-N--0.415700     0      56.219000     46.739000     34.714000 L\n"
        result = _update_line_coords(line, 56.219111, 46.739111, 34.714111)
        assert len(result) == len(line)

    def test_no_match_returns_original(self) -> None:
        line = "not a coordinate line\n"
        assert _update_line_coords(line, 1.0, 2.0, 3.0) == line

    def test_preserves_line_without_newline(self) -> None:
        line = "N-N--0.415700     0      56.219000     46.739000     34.714000 L"
        result = _update_line_coords(line, 1.0, 2.0, 3.0)
        assert not result.endswith("\n")


class TestTransgeom:
    def test_coord_block_matches_expected(self, tmp_path: Path) -> None:
        output = tmp_path / "updated.gjf"
        transgeom(
            partgjf=PART_GJF,
            partonb=PART_ONB,
            fullgjf=FULL_GJF,
            fullonb=FULL_ONB,
            output=output,
        )
        result_coords = _extract_coord_block(output)
        expected_coords = _extract_coord_block(EXPECTED_GJF)

        assert len(result_coords) == len(expected_coords)
        for i, (r, e) in enumerate(zip(result_coords, expected_coords, strict=True)):
            assert r == e, (
                f"Coordinate line {i + 1} differs:\n"
                f"  got:      {r!r}\n"
                f"  expected: {e!r}"
            )

    def test_changed_atoms_updated(self, tmp_path: Path) -> None:
        output = tmp_path / "updated.gjf"
        transgeom(
            partgjf=PART_GJF,
            partonb=PART_ONB,
            fullgjf=FULL_GJF,
            fullonb=FULL_ONB,
            output=output,
        )
        result_coords = _extract_coord_block(output)
        ile_n = next(
            (
                line
                for line in result_coords
                if "56.219111" in line and "46.739111" in line
            ),
            None,
        )
        assert ile_n is not None, "ILE 113 N coordinate not updated"

        wat_o = next((line for line in result_coords if "56.863222" in line), None)
        assert wat_o is not None, "WAT 548 O coordinate not updated"

    def test_unchanged_atoms_preserved(self, tmp_path: Path) -> None:
        output = tmp_path / "updated.gjf"
        transgeom(
            partgjf=PART_GJF,
            partonb=PART_ONB,
            fullgjf=FULL_GJF,
            fullonb=FULL_ONB,
            output=output,
        )
        full_coords = _extract_coord_block(FULL_GJF)
        result_coords = _extract_coord_block(output)
        assert len(result_coords) == len(full_coords)
        assert result_coords[0] == full_coords[0], (
            "First atom (MET 1 N) should be unchanged"
        )

    def test_header_preserved(self, tmp_path: Path) -> None:
        output = tmp_path / "updated.gjf"
        transgeom(
            partgjf=PART_GJF,
            partonb=PART_ONB,
            fullgjf=FULL_GJF,
            fullonb=FULL_ONB,
            output=output,
        )
        full_lines = FULL_GJF.read_text().splitlines()
        result_lines = output.read_text().splitlines()
        header_end = next(
            i for i, line in enumerate(full_lines) if re.match(r"^-?\d+\s+\d+", line)
        )
        for i in range(header_end):
            assert result_lines[i] == full_lines[i], f"Header line {i} changed"
