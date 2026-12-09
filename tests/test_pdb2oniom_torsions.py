"""Regression tests for the torsion (AmbTrs/ImpTrs) sections written by pdb2oniom."""

from collections import defaultdict
from types import SimpleNamespace
from typing import cast

import parmed as pmd
import pytest
from parmed.amber import AmberParm

from oniomtools.pdb2oniom import fixatomtype, writeff14sbtorsions, writetorsionsection

TEST_PARM7 = "testfiles/pdb2oniom/leap.parm7"
WILDCARD = "*"
ZERO_TOLERANCE = 1e-9
VALUE_TOLERANCE = 2e-3

TorsionKey = tuple[str, str, str, str]
TorsionTerms = dict[int, tuple[int, float]]  # periodicity -> (phase, barrier)


def _torsion_lines(text: str, keyword: str) -> list[list[str]]:
    return [line.split() for line in text.splitlines() if line.startswith(keyword)]


def _ambtrs_terms(fields: list[str]) -> TorsionTerms:
    """Effective terms of an AmbTrs line (Mag_n / NPaths), skipping zero terms."""
    phases = [int(x) for x in fields[5:9]]
    mags = [float(x) for x in fields[9:13]]
    npaths = float(fields[13])
    return {
        n + 1: (phases[n] % 360, mags[n] / npaths)
        for n in range(4)
        if abs(mags[n]) > ZERO_TOLERANCE
    }


def _ambtrs_table(text: str) -> dict[TorsionKey, TorsionTerms]:
    """First AmbTrs entry for each atom-type quadruple, as Gaussian reads it."""
    table: dict[TorsionKey, TorsionTerms] = {}
    for fields in _torsion_lines(text, "AmbTrs"):
        key: TorsionKey = (fields[1], fields[2], fields[3], fields[4])
        table.setdefault(key, _ambtrs_terms(fields))
    return table


def _lookup(
    table: dict[TorsionKey, TorsionTerms], key: TorsionKey
) -> TorsionTerms | None:
    """Exact match in either direction first, then the X-B-C-X wildcard."""
    a, b, c, d = key
    candidates = [
        key,
        (d, c, b, a),
        (WILDCARD, b, c, WILDCARD),
        (WILDCARD, c, b, WILDCARD),
    ]
    for candidate in candidates:
        if candidate in table:
            return table[candidate]
    return None


def _same_terms(found: TorsionTerms, expected: TorsionTerms) -> bool:
    if set(found) != set(expected):
        return False
    return all(
        abs(found[n][1] - expected[n][1]) < VALUE_TOLERANCE
        and (found[n][0] - expected[n][0]) % 360 == 0
        for n in expected
    )


def _fake_dihedral(types: TorsionKey, per: int, phi_k: float, phase: float = 0.0):
    atoms = [SimpleNamespace(atom_type=t) for t in types]
    return SimpleNamespace(
        atom1=atoms[0],
        atom2=atoms[1],
        atom3=atoms[2],
        atom4=atoms[3],
        type=SimpleNamespace(phase=phase, phi_k=phi_k, per=per),
        improper=False,
    )


@pytest.fixture(scope="module")
def test_parm():
    return pmd.load_file(TEST_PARM7)


class TestPresetTorsions:
    def test_preset_atom_types_are_already_gaussian_safe(self):
        """Preset types must equal fixatomtype() output, e.g. C9 instead of C*."""
        preset = writeff14sbtorsions()
        bad_types = sorted(
            {
                atom_type
                for keyword in ("AmbTrs", "ImpTrs")
                for fields in _torsion_lines(preset, keyword)
                for atom_type in fields[1:5]
                if atom_type != WILDCARD
                and (WILDCARD in atom_type or fixatomtype(atom_type) != atom_type)
            }
        )
        assert bad_types == []

    def test_preset_hc_2c_c_o_matches_ff14sb(self):
        """ff14SB HC-2C-C-O: V1 = 0.80 (phase 0), V3 = 0.08 (phase 180)."""
        table = _ambtrs_table(writeff14sbtorsions())
        terms = _lookup(table, ("HC", "C2C", "C", "O"))
        assert terms == {1: (0, pytest.approx(0.80)), 3: (180, pytest.approx(0.08))}


class TestLigandTorsions:
    def test_reversed_terms_of_one_torsion_are_written_on_one_line(self):
        """Terms listed under both orientations must not be split across two lines."""
        forward: TorsionKey = ("h1", "c3", "s4", "c3")
        backward: TorsionKey = ("c3", "s4", "c3", "h1")
        parm = SimpleNamespace(
            dihedrals=[
                _fake_dihedral(forward, per=1, phi_k=0.0),
                _fake_dihedral(backward, per=1, phi_k=0.0),
                _fake_dihedral(backward, per=3, phi_k=0.2),
                _fake_dihedral(forward, per=3, phi_k=0.2),
            ]
        )

        text = writetorsionsection(cast(AmberParm, parm), improper=False)

        gaussian_forward = tuple(fixatomtype(t) for t in forward)
        lines = [
            fields
            for fields in _torsion_lines(text, "AmbTrs")
            if tuple(fields[1:5]) in (gaussian_forward, gaussian_forward[::-1])
        ]
        assert len(lines) == 1
        assert _ambtrs_terms(lines[0]) == {3: (0, pytest.approx(0.2))}


def _topology_torsion_classes(parm) -> dict[TorsionKey, list[TorsionTerms]]:
    """Distinct proper-torsion term sets per atom-type class (canonical orientation)."""
    terms_by_torsion: dict[tuple[int, ...], TorsionTerms] = defaultdict(dict)
    class_of_torsion: dict[tuple[int, ...], TorsionKey] = {}
    for dihedral in parm.dihedrals:
        if dihedral.improper:
            continue
        atoms = (dihedral.atom1, dihedral.atom2, dihedral.atom3, dihedral.atom4)
        # i-j-k-l and l-k-j-i are the same torsion; topologies may list its
        # Fourier terms under both atom orders.
        indices = tuple(atom.idx for atom in atoms)
        key = min(indices, indices[::-1])
        types: TorsionKey = (
            fixatomtype(atoms[0].type),
            fixatomtype(atoms[1].type),
            fixatomtype(atoms[2].type),
            fixatomtype(atoms[3].type),
        )
        reversed_types: TorsionKey = (types[3], types[2], types[1], types[0])
        class_of_torsion[key] = min(types, reversed_types)
        if abs(dihedral.type.phi_k) > ZERO_TOLERANCE:
            terms_by_torsion[key][int(round(dihedral.type.per))] = (
                int(round(dihedral.type.phase)) % 360,
                round(dihedral.type.phi_k, 4),
            )
    classes: dict[TorsionKey, list[TorsionTerms]] = defaultdict(list)
    for key, torsion_class in class_of_torsion.items():
        terms = terms_by_torsion[key]
        if terms not in classes[torsion_class]:
            classes[torsion_class].append(terms)
    return classes


@pytest.fixture(scope="module")
def generated(test_parm):
    return writetorsionsection(test_parm, improper=False)


class TestTopologyConsistency:
    def test_unambiguous_torsion_classes_reproduce_topology(self, test_parm, generated):
        """Gaussian must see the topology's terms for every class AMBER defines once."""
        table = _ambtrs_table(generated)
        mismatches = sorted(
            torsion_class
            for torsion_class, term_sets in _topology_torsion_classes(test_parm).items()
            if len(term_sets) == 1
            and (
                (found := _lookup(table, torsion_class)) is None
                or not _same_terms(found, term_sets[0])
            )
        )
        assert mismatches == []

    def test_each_ligand_torsion_class_is_written_once(self, generated):
        """No GAFF torsion class may appear in both orientations."""
        keys = [tuple(f[1:5]) for f in _torsion_lines(generated, "AmbTrs")]
        ligand_keys = [k for k in keys if any(t.startswith("L") for t in k)]
        canonical = [min(k, k[::-1]) for k in ligand_keys]
        assert len(canonical) == len(set(canonical))
