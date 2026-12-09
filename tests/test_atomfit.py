#!/usr/bin/env python3
import pytest

from oniomtools.atomfit import fitting
from oniomtools.utils import AtomCoordinate

# ---------------------------------------------------------------------------
# Fixtures (session-scoped to avoid re-parsing the large Gaussian log each test)
# ---------------------------------------------------------------------------


class TestFitting:
    """Tests for the fitting function."""

    def test_fitting_preserves_first_frame(self):
        """First frame should remain unchanged (it's the reference)."""
        # Create simple test frames
        frame1 = [
            AtomCoordinate(1, 6, 0, (0.0, 0.0, 0.0)),
            AtomCoordinate(2, 6, 0, (1.0, 0.0, 0.0)),
            AtomCoordinate(3, 6, 0, (0.0, 1.0, 0.0)),
            AtomCoordinate(4, 6, 0, (0.0, 0.0, 1.0)),
        ]

        # Rotated version
        frame2 = [
            AtomCoordinate(1, 6, 0, (1.0, 1.0, 1.0)),
            AtomCoordinate(2, 6, 0, (2.0, 1.0, 1.0)),
            AtomCoordinate(3, 6, 0, (1.0, 2.0, 1.0)),
            AtomCoordinate(4, 6, 0, (1.0, 1.0, 2.0)),
        ]

        frames = [frame1, frame2]
        aligned = fitting(frames, [1, 2, 3, 4])

        # First frame should be identical
        for i in range(4):
            assert aligned[0][i].index == frame1[i].index
            assert aligned[0][i].atomnumber == frame1[i].atomnumber
            assert aligned[0][i].coordinates == pytest.approx(
                frame1[i].coordinates, abs=1e-10
            )

    def test_fitting_aligns_translated_frame(self):
        """Test that pure translation is corrected."""
        frame1 = [
            AtomCoordinate(1, 6, 0, (0.0, 0.0, 0.0)),
            AtomCoordinate(2, 6, 0, (1.0, 0.0, 0.0)),
            AtomCoordinate(3, 6, 0, (0.0, 1.0, 0.0)),
            AtomCoordinate(4, 6, 0, (0.0, 0.0, 1.0)),
        ]

        # Translated by (5, 5, 5)
        frame2 = [
            AtomCoordinate(1, 6, 0, (5.0, 5.0, 5.0)),
            AtomCoordinate(2, 6, 0, (6.0, 5.0, 5.0)),
            AtomCoordinate(3, 6, 0, (5.0, 6.0, 5.0)),
            AtomCoordinate(4, 6, 0, (5.0, 5.0, 6.0)),
        ]

        frames = [frame1, frame2]
        aligned = fitting(frames, [1, 2, 3, 4])

        # After alignment, frame2 should match frame1
        for i in range(4):
            assert aligned[1][i].coordinates == pytest.approx(
                frame1[i].coordinates, abs=1e-6
            )

    def test_fitting_with_subset_of_atoms(self):
        """Test fitting using only a subset of atoms as reference."""
        frame1 = [
            AtomCoordinate(1, 6, 0, (0.0, 0.0, 0.0)),
            AtomCoordinate(2, 6, 0, (1.0, 0.0, 0.0)),
            AtomCoordinate(3, 6, 0, (0.0, 1.0, 0.0)),
            AtomCoordinate(4, 1, 0, (2.0, 2.0, 2.0)),  # This one moves independently
        ]

        frame2 = [
            AtomCoordinate(1, 6, 0, (1.0, 1.0, 1.0)),
            AtomCoordinate(2, 6, 0, (2.0, 1.0, 1.0)),
            AtomCoordinate(3, 6, 0, (1.0, 2.0, 1.0)),
            AtomCoordinate(4, 1, 0, (3.0, 3.0, 3.0)),
        ]

        frames = [frame1, frame2]
        # Only use first 3 atoms for alignment
        aligned = fitting(frames, [1, 2, 3])

        # First 3 atoms should be well aligned
        for i in range(3):
            assert aligned[1][i].coordinates == pytest.approx(
                frame1[i].coordinates, abs=1e-6
            )

    def test_fitting_validates_indices(self):
        """Test that invalid indices raise ValueError."""
        frame1 = [
            AtomCoordinate(1, 6, 0, (0.0, 0.0, 0.0)),
            AtomCoordinate(2, 6, 0, (1.0, 0.0, 0.0)),
        ]

        frames = [frame1]

        # Index out of range
        with pytest.raises(ValueError, match="out of range"):
            fitting(frames, [1, 5])

        with pytest.raises(ValueError, match="out of range"):
            fitting(frames, [0, 1])

    def test_fitting_empty_frames(self):
        """Test behavior with empty frame list."""
        aligned = fitting([], [1, 2, 3])
        assert aligned == []

    def test_fitting_preserves_atom_properties(self):
        """Test that atom properties other than coordinates are preserved."""
        frame1 = [
            AtomCoordinate(1, 16, 0, (0.0, 0.0, 0.0)),
            AtomCoordinate(2, 6, 1, (1.0, 0.0, 0.0)),
            AtomCoordinate(3, 7, 0, (0.0, 1.0, 0.0)),
        ]

        frame2 = [
            AtomCoordinate(1, 16, 0, (1.0, 1.0, 1.0)),
            AtomCoordinate(2, 6, 1, (2.0, 1.0, 1.0)),
            AtomCoordinate(3, 7, 0, (1.0, 2.0, 1.0)),
        ]

        frames = [frame1, frame2]
        aligned = fitting(frames, [1, 2, 3])

        # Check that atom properties are preserved
        for frame_idx in [0, 1]:
            for atom_idx in range(3):
                assert (
                    aligned[frame_idx][atom_idx].index
                    == frames[frame_idx][atom_idx].index
                )
                assert (
                    aligned[frame_idx][atom_idx].atomnumber
                    == frames[frame_idx][atom_idx].atomnumber
                )
                assert (
                    aligned[frame_idx][atom_idx].atomictype
                    == frames[frame_idx][atom_idx].atomictype
                )

    def test_fitting_rotation_around_z_axis(self):
        """Test fitting with a 90-degree rotation around z-axis."""
        # Square in xy-plane
        frame1 = [
            AtomCoordinate(1, 6, 0, (1.0, 0.0, 0.0)),
            AtomCoordinate(2, 6, 0, (0.0, 1.0, 0.0)),
            AtomCoordinate(3, 6, 0, (-1.0, 0.0, 0.0)),
            AtomCoordinate(4, 6, 0, (0.0, -1.0, 0.0)),
        ]

        # Rotated 90 degrees counterclockwise around z
        frame2 = [
            AtomCoordinate(1, 6, 0, (0.0, 1.0, 0.0)),
            AtomCoordinate(2, 6, 0, (-1.0, 0.0, 0.0)),
            AtomCoordinate(3, 6, 0, (0.0, -1.0, 0.0)),
            AtomCoordinate(4, 6, 0, (1.0, 0.0, 0.0)),
        ]

        frames = [frame1, frame2]
        aligned = fitting(frames, [1, 2, 3, 4])

        # After alignment, coordinates should match
        for i in range(4):
            assert aligned[1][i].coordinates == pytest.approx(
                frame1[i].coordinates, abs=1e-6
            )
