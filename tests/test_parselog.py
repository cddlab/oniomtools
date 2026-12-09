#!/usr/bin/env python3
import pytest

from oniomtools.utils import AtomCoordinate, LogParseResult, parse_logfile

# ---------------------------------------------------------------------------
# Fixtures (session-scoped to avoid re-parsing the large Gaussian log each test)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def log_file_path():
    """Provide path to Gaussian log file (session scope)."""
    yield "testfiles/R_lig_reactant.log"


@pytest.fixture(scope="session")
def parsed_log(log_file_path):
    """Parse the full log file once (all frames & energies)."""
    result = parse_logfile(log_file_path)
    yield result


class TestParseInputOrientation:
    """Tests for parse_input_orientation function."""

    def test_parse_r_lig_reactant(self, parsed_log):
        """Test parsing first Input orientation block."""
        coords = parsed_log.inputorientations[0]

        # Should parse 26 atoms
        assert len(coords) == 26

        # Check first atom (Sulfur)
        first_atom = coords[0]
        assert first_atom.index == 1
        assert first_atom.atomnumber == 16
        assert first_atom.atomictype == 0
        assert first_atom.coordinates == pytest.approx(
            (-2.412678, -0.097103, 0.519688), rel=1e-6
        )

        # Check second atom (Carbon)
        second_atom = coords[1]
        assert second_atom.index == 2
        assert second_atom.atomnumber == 6
        assert second_atom.atomictype == 0
        assert second_atom.coordinates == pytest.approx(
            (-2.996527, -0.792464, -1.045988), rel=1e-6
        )

    def test_atom_coordinate(self):
        """Test AtomCoordinate properties."""
        coord = AtomCoordinate(
            index=1, atomnumber=6, atomictype=0, coordinates=(1.0, 2.0, 3.0)
        )

        assert coord.index == 1
        assert coord.atomnumber == 6
        assert coord.atomictype == 0
        assert coord.coordinates == (1.0, 2.0, 3.0)

        # Test unpacking
        x, y, z = coord.coordinates
        assert x == 1.0
        assert y == 2.0
        assert z == 3.0

    def test_returns_list_of_atom_coordinates(self, parsed_log):
        """Test that function returns correct type."""
        coords = parsed_log.inputorientations[0]

        assert isinstance(coords, list)
        assert all(isinstance(coord, AtomCoordinate) for coord in coords)


class TestParseLogfile:
    """Tests for parse_logfile collecting frames and energies."""

    def test_collects_frames_and_energies(self, parsed_log):
        result = parsed_log

        assert isinstance(result, LogParseResult)

        # Input orientation frames
        assert len(result.inputorientations) >= 1
        assert len(result.inputorientations[0]) == 26

        # Standard orientation frames
        assert len(result.standardorientations) >= 1
        assert len(result.standardorientations[0]) == 26

        # Energies
        assert len(result.energies) >= 1
        # Specific energy known to exist in the file
        assert any(
            pytest.approx(-878.841015400, rel=1e-12) == e for e in result.energies
        )

    def test_first_input_frame_first_atom(self, parsed_log):
        first_frame = parsed_log.inputorientations[0]
        first_atom = first_frame[0]
        assert first_atom.index == 1
        assert first_atom.atomnumber == 16
        assert first_atom.atomictype == 0
        assert first_atom.coordinates == pytest.approx(
            (-2.412678, -0.097103, 0.519688), rel=1e-6
        )

    def test_first_standard_frame_first_atom(self, parsed_log):
        first_atom = parsed_log.standardorientations[0][0]
        assert first_atom.index == 1
        assert first_atom.atomnumber == 16
        assert first_atom.atomictype == 0
        assert first_atom.coordinates == pytest.approx(
            (-2.413247, -0.096192, 0.519187), rel=1e-6
        )

    def test_last_standard_frame_first_atom(self, parsed_log):
        last_frame = parsed_log.standardorientations[-1]
        last_atom = last_frame[0]
        assert last_atom.index == 1
        assert last_atom.atomnumber == 16
        assert last_atom.atomictype == 0
        assert last_atom.coordinates == pytest.approx(
            (-2.200592, -0.014431, 0.500209), rel=1e-6
        )


class TestParseLogfileOnlyLast:
    """Tests for parse_logfile with only_last=True."""

    def test_only_last_frames_and_energies(self, log_file_path):
        result = parse_logfile(log_file_path, only_last=True)

        assert isinstance(result, LogParseResult)

        # Input orientation frames
        assert len(result.inputorientations) == 1
        assert len(result.inputorientations[0]) == 26

        # Standard orientation frames
        assert len(result.standardorientations) == 1
        assert len(result.standardorientations[0]) == 26

        # Energies
        assert len(result.energies) >= 1
        # Specific energy known to exist in the file
        assert any(
            pytest.approx(-878.862293638, rel=1e-12) == e for e in result.energies
        )
