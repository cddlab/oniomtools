#!/usr/bin/env python3
import tempfile
import textwrap
from pathlib import Path

import parmed as pmd
import pytest
from parmed.amber import AmberParm

from oniomtools.pdb2oniom import (
    CoreResidue,
    _fill_residue_gaps,
    _format_residue_mask,
    _is_valid_coreresidues,
    _parse_residue_mapping_tmp,
    get_totalcharge,
    parse_residfile,
    writeheader,
)


def test_get_totalcharge():
    parmfile = "testfiles/pdb2oniom/leap.parm7"
    # Test case 1: Simple case with known charges
    parm = pmd.load_file(parmfile)
    total_charge = get_totalcharge(parm)
    assert total_charge == 0


class TestCoreResidue:
    """Test CoreResidue dataclass validation."""

    def test_valid_residue_3_chars(self):
        """Test creating CoreResidue with valid 3-character residue name."""
        residue = CoreResidue(resname="ALA", resid=10)
        assert residue.resname == "ALA"
        assert residue.resid == 10

    def test_valid_residue_2_chars(self):
        """Test creating CoreResidue with valid 2-character residue name."""
        residue = CoreResidue(resname="CU", resid=5)
        assert residue.resname == "CU"
        assert residue.resid == 5

    def test_valid_residue_1_char(self):
        """Test creating CoreResidue with valid 1-character residue name."""
        residue = CoreResidue(resname="A", resid=1)
        assert residue.resname == "A"
        assert residue.resid == 1

    def test_invalid_residue_empty(self):
        """Test that empty residue name raises ValueError."""
        with pytest.raises(ValueError, match="must be 1-3 characters"):
            CoreResidue(resname="", resid=10)

    def test_invalid_residue_too_long(self):
        """Test that residue name longer than 3 characters raises ValueError."""
        with pytest.raises(ValueError, match="must be 1-3 characters"):
            CoreResidue(resname="ALAN", resid=10)


class TestParseResidfile:
    """Test parse_residfile function."""

    def test_parse_single_residue(self):
        """Test parsing a single valid residue."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA] "10"\n')
            f.flush()
            temp_path = f.name

        try:
            result = parse_residfile(temp_path)
            assert len(result) == 1
            assert result[0].resname == "ALA"
            assert result[0].resid == 10
        finally:
            Path(temp_path).unlink()


class TestIsValidCoreResidues:
    """Test _is_valid_coreresidues function."""

    def test_valid_coreresidues_from_file(self):
        parmfile = "testfiles/pdb2oniom/leap.parm7"
        corelist = "testfiles/pdb2oniom/corelist.txt"
        coreresidues = parse_residfile(corelist)

        assert coreresidues == [
            CoreResidue(resname="TYR", resid=201),
            CoreResidue(resname="TYR", resid=385),
            CoreResidue(resname="FAP", resid=395),
            CoreResidue(resname="PHA", resid=396),
        ]
        _is_valid_coreresidues(coreresidues, parmfile)

    def test_invalid_coreresidues_raise_error(self):
        """Residue 201 of leap.parm7 is TYR, so ALA-201 must be rejected."""
        parmfile = "testfiles/pdb2oniom/leap.parm7"
        coreresidues = [CoreResidue(resname="ALA", resid=201)]

        with pytest.raises(ValueError, match="parmfile residue 'TYR-201'"):
            _is_valid_coreresidues(coreresidues, parmfile)

    def test_parse_multiple_residues(self):
        """Test parsing multiple valid residues."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA] "10"\n')
            f.write('[GLY] "25"\n')
            f.write('[VAL] "100"\n')
            f.flush()
            temp_path = f.name

        try:
            result = parse_residfile(temp_path)
            assert len(result) == 3
            assert result[0] == CoreResidue(resname="ALA", resid=10)
            assert result[1] == CoreResidue(resname="GLY", resid=25)
            assert result[2] == CoreResidue(resname="VAL", resid=100)
        finally:
            Path(temp_path).unlink()

    def test_parse_alphanumeric_residue_names(self):
        """Test that residue names containing digits (e.g., ligands) are accepted."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ASN] "23"\n')
            f.write('[IM5] "112"\n')
            f.write('[0A1] "200"\n')
            f.flush()
            temp_path = f.name

        try:
            result = parse_residfile(temp_path)
            assert len(result) == 3
            assert result[0] == CoreResidue(resname="ASN", resid=23)
            assert result[1] == CoreResidue(resname="IM5", resid=112)
            assert result[2] == CoreResidue(resname="0A1", resid=200)
        finally:
            Path(temp_path).unlink()

    def test_parse_invalid_alphanumeric_residue_name_too_long(self):
        """Test that alphanumeric residue name longer than 3 characters raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[IM55] "112"\n')
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="must be exactly 3 characters"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_with_empty_lines(self):
        """Test that empty lines are properly ignored."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA] "10"\n')
            f.write("\n")
            f.write('[GLY] "25"\n')
            f.write("   \n")
            f.write('[VAL] "100"\n')
            f.flush()
            temp_path = f.name

        try:
            result = parse_residfile(temp_path)
            assert len(result) == 3
            assert result[0].resname == "ALA"
            assert result[1].resname == "GLY"
            assert result[2].resname == "VAL"
        finally:
            Path(temp_path).unlink()

    def test_parse_invalid_format_no_quotes(self):
        """Test that invalid format without quotes raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write("[ALA] 10\n")
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Format error on line 1"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_invalid_format_no_brackets(self):
        """Test that invalid format without brackets raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('ALA "10"\n')
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Format error on line 1"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_invalid_format_wrong_spacing(self):
        """Test that invalid format with wrong spacing raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA]"10"\n')  # No space between ] and "
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Format error on line 1"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_invalid_residue_name_too_long(self):
        """Test that residue name longer than 3 characters raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALAN] "10"\n')
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="must be exactly 3 characters"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_invalid_residue_id_non_numeric(self):
        """Test that non-numeric residue ID raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA] "abc"\n')
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Format error on line 1"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_with_trailing_content(self):
        """Test that trailing content after valid format raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA] "10" extra\n')
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Format error on line 1"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_parse_error_shows_line_number(self):
        """Test that error messages include line numbers."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write('[ALA] "10"\n')
            f.write('[GLY] "20"\n')
            f.write("INVALID LINE\n")
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Format error on line 3"):
                parse_residfile(temp_path)
        finally:
            Path(temp_path).unlink()


def test_writeheader():
    parmfile = "testfiles/pdb2oniom/leap.parm7"
    rst7file = "testfiles/pdb2oniom/leap.rst7"
    outputfile = "output.gjf"
    parm: AmberParm = pmd.load_file(parmfile)
    yaml_path = "oniomtools/params/config.yaml"

    header: str = writeheader(parmfile, rst7file, outputfile, parm, yaml_path)
    expected_header: str = textwrap.dedent("""\
        %chk=output.chk
        #p opt=(quadmac,calcfc,maxstep=5) oniom(m062x/6-31g(d,p):amber=softonly)
        scf=(xqc,intrep,maxconventionalcyc=80) geom=connectivity nosymm iop=(2/15=3)
        Amber=(FirstEquiv)

        ONIOM inputfile generated by pdb2oniom.py from leap.parm7 and leap.rst7.
        Please use GaussView 6 to modify the qm region and add the link atom info.

        0 1 0 1 0 1
    """)
    assert expected_header == header


# Verbatim rows of `cpptraj resinfo` output for the testfiles/pdb2oniom system.
# Protein rows come from leap.parm7 (where #Res == #Orig); the WAT and ligand
# rows come from the core-region selection
# "(:201,385,395,396<:18.0)&!(:Na+,Cl-)" on stripped_5.0.parm7 / .rst7, which
# pdb2oniom writes for `-s 5.0 -n 8 --pdbcore --core_distance 10.0` with
# corelist.txt.  The trailing blanks are the empty "C I" columns.
RESINFO_HEADER = "#Res  Name First  Last Natom #Orig  #Mol C I\n"
RESINFO_MET1 = "    1 MET      1    19    19     1     1    \n"
RESINFO_LYS2 = "    2 LYS     20    41    22     2     1    \n"
RESINFO_ILE8 = "    8 ILE    118   136    19     8     1    \n"
RESINFO_ILE393 = "  393 ILE   6211  6229    19   393     1    \n"
RESINFO_FAP395 = "  395 FAP   6246  6333    88   395     2    \n"
RESINFO_PHA396 = "  396 PHA   6334  6347    14   396     3    \n"
RESINFO_WAT398 = "  398 WAT   6351  6353     3   572     5    \n"


class TestParseResidueMappingTmp:
    """Test _parse_residue_mapping_tmp function.

    The function parses cpptraj resinfo output and returns
    (res_id, orig_resid, mol_id, resname) tuples.
    Test data are verbatim cpptraj resinfo rows for
    testfiles/pdb2oniom/leap.parm7 and stripped_5.0.parm7.
    """

    def _write_tmp(self, content: str) -> str:
        """Write content to a temp file and return its path."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as f:
            f.write(content)
            return f.name

    def test_empty_file_returns_empty_list(self):
        """Empty file yields an empty list."""
        path = self._write_tmp("")
        try:
            assert _parse_residue_mapping_tmp(path) == []
        finally:
            Path(path).unlink()

    def test_header_only_returns_empty_list(self):
        """A file containing only the cpptraj header line yields an empty list."""
        path = self._write_tmp(RESINFO_HEADER)
        try:
            assert _parse_residue_mapping_tmp(path) == []
        finally:
            Path(path).unlink()

    def test_parses_protein_residues(self):
        """Protein residues (#Res == #Orig) are parsed correctly.

        Uses the first residues of testfiles/pdb2oniom/leap.parm7:
        residues 1 (MET) and 8 (ILE), both in molecule 1.
        """
        content = RESINFO_HEADER + RESINFO_MET1 + RESINFO_ILE8
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result == [(1, 1, 1, "MET"), (8, 8, 1, "ILE")]
        finally:
            Path(path).unlink()

    def test_parses_wat_with_different_orig(self):
        """WAT residues (#Res != #Orig after stripping) are parsed correctly.

        After stripping leap.parm7/rst7 to a 5-Å shell (stripped_5.0.parm7),
        the water that was residue 572 of leap.parm7 sits at sequential
        position 398 in the stripped topology (mol 5).
        """
        content = RESINFO_HEADER + RESINFO_WAT398
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result == [(398, 572, 5, "WAT")]
        finally:
            Path(path).unlink()

    def test_parses_mixed_protein_ligand_and_wat(self):
        """Protein, ligand and WAT entries are parsed in file order.

        A contiguous excerpt of the stripped_5.0.parm7 core-region output:
        ILE-393 (protein, mol 1), the ligands FAP-395 (mol 2) and PHA-396
        (mol 3), and the water at res_id=398 (orig=572, mol 5).
        """
        content = (
            RESINFO_HEADER
            + RESINFO_ILE393
            + RESINFO_FAP395
            + RESINFO_PHA396
            + RESINFO_WAT398
        )
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result == [
                (393, 393, 1, "ILE"),
                (395, 395, 2, "FAP"),
                (396, 396, 3, "PHA"),
                (398, 572, 5, "WAT"),
            ]
        finally:
            Path(path).unlink()

    def test_skips_empty_lines(self):
        """Empty lines in the file are silently skipped."""
        content = RESINFO_HEADER + "\n" + RESINFO_MET1 + "\n" + RESINFO_LYS2
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result == [(1, 1, 1, "MET"), (2, 2, 1, "LYS")]
        finally:
            Path(path).unlink()

    def test_skips_lines_with_too_few_fields(self):
        """Lines with fewer than 7 whitespace-separated fields are skipped."""
        content = (
            RESINFO_HEADER
            + "    1 MET      1    19    19\n"  # only 5 fields → skipped
            + RESINFO_LYS2
        )
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result == [(2, 2, 1, "LYS")]
        finally:
            Path(path).unlink()

    def test_skips_lines_with_non_integer_fields(self):
        """Lines where res_id, orig_resid, or mol_id cannot be cast to int are skipped."""
        content = (
            RESINFO_HEADER
            + "  ABC MET      1    19    19     1     1\n"  # res_id not int → skipped
            + RESINFO_LYS2
        )
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result == [(2, 2, 1, "LYS")]
        finally:
            Path(path).unlink()

    def test_result_order_matches_file_order(self):
        """Tuples are returned in the same order as they appear in the file."""
        content = RESINFO_HEADER + RESINFO_WAT398 + RESINFO_ILE8
        path = self._write_tmp(content)
        try:
            result = _parse_residue_mapping_tmp(path)
            assert result[0] == (398, 572, 5, "WAT")
            assert result[1] == (8, 8, 1, "ILE")
        finally:
            Path(path).unlink()


class TestFillResidueGaps:
    """Test _fill_residue_gaps function.

    The function expands a list of (res_id, orig_resid, mol_id, resname)
    tuples by filling small intra-molecule gaps between consecutive
    non-WAT residues.  WAT residues contribute their res_id; non-WAT
    residues contribute their orig_resid.
    Test entries are constructed from the residue structure of
    testfiles/pdb2oniom/leap.parm7: 394 protein residues (mol 1), the
    ligands FAP-395 (mol 2) and PHA-396 (mol 3), seven Na+ at 397-403,
    and 10 317 WAT molecules starting at sequential position 404.
    """

    def test_empty_entries_returns_empty(self):
        """Empty input list yields an empty result."""
        assert _fill_residue_gaps([]) == []

    def test_single_protein_residue(self):
        """A single non-WAT entry yields its orig_resid."""
        entries = [(1, 1, 1, "MET")]
        assert _fill_residue_gaps(entries) == [1]

    def test_single_wat_residue(self):
        """A single WAT entry yields its res_id (not orig_resid)."""
        # After stripping leap.parm7/rst7, the water originally at 572 sits
        # at sequential position 398 in stripped_5.0.parm7.
        entries = [(398, 572, 5, "WAT")]
        assert _fill_residue_gaps(entries) == [398]

    def test_non_wat_uses_orig_resid(self):
        """Non-WAT residues are keyed by orig_resid, not res_id."""
        # In leap.parm7 the first two residues have res_id == orig_resid,
        # so use an artificial mismatch to verify the correct column is used.
        entries = [(100, 1, 1, "MET"), (101, 2, 1, "LYS")]
        result = _fill_residue_gaps(entries)
        assert 1 in result
        assert 2 in result
        assert 100 not in result  # res_id is NOT used for non-WAT

    def test_wat_uses_res_id(self):
        """WAT residues are keyed by res_id, not orig_resid."""
        entries = [(398, 572, 5, "WAT")]
        result = _fill_residue_gaps(entries)
        assert 398 in result
        assert 572 not in result  # orig_resid is NOT used for WAT

    def test_fills_gap_smaller_than_threshold(self):
        """Gaps strictly less than gap_threshold (default 6) are filled.

        MET(orig=1) → THR(orig=3): gap = 2 < 6 → residue 2 is inserted.
        THR(orig=3) → ILE(orig=8): gap = 5 < 6 → residues 4-7 are inserted.
        """
        entries = [
            (1, 1, 1, "MET"),
            (3, 3, 1, "THR"),
            (8, 8, 1, "ILE"),
        ]
        result = _fill_residue_gaps(entries)
        assert result == [1, 2, 3, 4, 5, 6, 7, 8]

    def test_does_not_fill_gap_equal_to_threshold(self):
        """A gap exactly equal to gap_threshold is not filled.

        MET(orig=1) → ILE(orig=7): gap = 6 == threshold → not filled.
        """
        entries = [(1, 1, 1, "MET"), (7, 7, 1, "ILE")]
        result = _fill_residue_gaps(entries)
        assert result == [1, 7]
        assert 2 not in result

    def test_does_not_fill_gap_larger_than_threshold(self):
        """Gaps larger than gap_threshold are not filled.

        Using leap.parm7 residues: MET(1) and residue 10 (ALA) — gap = 9 >= 6.
        """
        entries = [(1, 1, 1, "MET"), (10, 10, 1, "ALA")]
        result = _fill_residue_gaps(entries)
        assert result == [1, 10]

    def test_gap_not_filled_across_different_molecules(self):
        """Gaps between residues from different molecules are never filled.

        In the stripped_5.0.parm7 core-region resinfo, GLU-394 is outside the
        selection, so ILE-393 (protein, mol 1) is directly followed by the
        ligand FAP-395 (mol 2).  The gap of 2 is below the threshold, but
        residue 394 must not be filled because the molecules differ.
        """
        entries = [
            (393, 393, 1, "ILE"),
            (395, 395, 2, "FAP"),
        ]
        result = _fill_residue_gaps(entries)
        assert result == [393, 395]
        assert 394 not in result

    def test_result_is_sorted(self):
        """Output is always returned in ascending sorted order."""
        entries = [
            (8, 8, 1, "ILE"),
            (1, 1, 1, "MET"),
            (398, 572, 5, "WAT"),
        ]
        result = _fill_residue_gaps(entries)
        assert result == sorted(result)

    def test_custom_gap_threshold(self):
        """A custom gap_threshold changes the boundary for gap-filling.

        With gap_threshold=3, only gaps strictly less than 3 are filled
        (i.e., gaps of 1 or 2).
        """
        entries = [
            (1, 1, 1, "MET"),
            (3, 3, 1, "THR"),  # gap=2 < 3 → fill resid 2
            (6, 6, 1, "ALA"),  # gap=3 == threshold → NOT filled
        ]
        result = _fill_residue_gaps(entries, gap_threshold=3)
        assert 2 in result
        assert 4 not in result
        assert 5 not in result

    def test_wat_entries_do_not_participate_in_gap_filling(self):
        """WAT residues between two protein residues do not trigger gap-fill.

        Gap-filling only considers consecutive non-WAT pairs within the same
        molecule; WAT entries are always included as-is via their res_id.
        """
        # Protein residue 8 (ILE, mol 1), WAT at seq pos 398 (mol 5),
        # protein residue 10 (ALA, mol 1).
        # The non-WAT pair (8, 10) has gap 2 < 6 → resid 9 is filled.
        # WAT (398) is included via res_id.
        entries = [
            (8, 8, 1, "ILE"),
            (398, 572, 5, "WAT"),
            (10, 10, 1, "ALA"),
        ]
        result = _fill_residue_gaps(entries)
        assert 398 in result  # WAT included
        assert 9 in result  # gap between protein 8 and 10 filled
        assert 8 in result
        assert 10 in result


class TestFormatResidueMask:
    """Test _format_residue_mask helper."""

    def test_empty_list(self):
        assert _format_residue_mask([]) == ":"

    def test_single_value(self):
        assert _format_residue_mask([8]) == ":8"

    def test_compresses_consecutive_ranges(self):
        resids = [1, 2, 3, 4, 5, 26, 27, 28, 29, 30, 31, 33, 34, 36, 37, 38]
        assert _format_residue_mask(resids) == ":1-5,26-31,33-34,36-38"

    def test_keeps_non_consecutive_blocks_separate(self):
        resids = [1, 2, 3, 4, 5, 26, 27, 28, 30, 31, 33, 34, 36, 37, 38]
        assert _format_residue_mask(resids) == ":1-5,26-28,30-31,33-34,36-38"

    def test_sorts_and_deduplicates(self):
        assert _format_residue_mask([5, 3, 4, 4, 2]) == ":2-5"
