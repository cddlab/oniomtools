import sys
from collections.abc import Mapping

N = sys.intern("N")
CA = sys.intern("CA")
C = sys.intern("C")
CB = sys.intern("CB")
O = sys.intern("O")  # noqa: E741
CG = sys.intern("CG")
CG1 = sys.intern("CG1")
CG2 = sys.intern("CG2")
OG = sys.intern("OG")
OG1 = sys.intern("OG1")
SG = sys.intern("SG")
CD = sys.intern("CD")
CD1 = sys.intern("CD1")
CD2 = sys.intern("CD2")
ND1 = sys.intern("ND1")
ND2 = sys.intern("ND2")
OD1 = sys.intern("OD1")
OD2 = sys.intern("OD2")
SD = sys.intern("SD")
CE = sys.intern("CE")
CE1 = sys.intern("CE1")
CE2 = sys.intern("CE2")
CE3 = sys.intern("CE3")
NE = sys.intern("NE")
NE1 = sys.intern("NE1")
NE2 = sys.intern("NE2")
OE1 = sys.intern("OE1")
OE2 = sys.intern("OE2")
CH2 = sys.intern("CH2")
NH1 = sys.intern("NH1")
NH2 = sys.intern("NH2")
OH = sys.intern("OH")
CZ = sys.intern("CZ")
CZ2 = sys.intern("CZ2")
CZ3 = sys.intern("CZ3")
NZ = sys.intern("NZ")
OXT = sys.intern("OXT")
H = sys.intern("H")
H1 = sys.intern("H1")
H2 = sys.intern("H2")
H3 = sys.intern("H3")
HA = sys.intern("HA")
HB = sys.intern("HB")
HB1 = sys.intern("HB1")
HB2 = sys.intern("HB2")
HB3 = sys.intern("HB3")
HG2 = sys.intern("HG2")
HG3 = sys.intern("HG3")
HD1 = sys.intern("HD1")
HD2 = sys.intern("HD2")
HD3 = sys.intern("HD3")
HD11 = sys.intern("HD11")
HD12 = sys.intern("HD12")
HD13 = sys.intern("HD13")
HD21 = sys.intern("HD21")
HD22 = sys.intern("HD22")
HD23 = sys.intern("HD23")
HE = sys.intern("HE")
HE1 = sys.intern("HE1")
HE2 = sys.intern("HE2")
HE3 = sys.intern("HE3")
HE21 = sys.intern("HE21")
HE22 = sys.intern("HE22")
HG11 = sys.intern("HG11")
HG12 = sys.intern("HG12")
HG13 = sys.intern("HG13")
HG21 = sys.intern("HG21")
HG22 = sys.intern("HG22")
HG23 = sys.intern("HG23")
HG = sys.intern("HG")
HG1 = sys.intern("HG1")
HH = sys.intern("HH")
HH11 = sys.intern("HH11")
HH12 = sys.intern("HH12")
HH21 = sys.intern("HH21")
HH22 = sys.intern("HH22")
HH2 = sys.intern("HH2")
HZ = sys.intern("HZ")
HZ1 = sys.intern("HZ1")
HZ2 = sys.intern("HZ2")
HZ3 = sys.intern("HZ3")

QM_RESIDUE_SIDECHAIN_ATOMS: Mapping[str, tuple[str, ...]] = {
    "ALA": (CB, HB1, HB2, HB3),
    "ARG": (CD, HD2, HD3, NE, HE, CZ, NH1, HH11, HH12, NH2, HH21, HH22),
    "ASN": (CB, HB2, HB3, CG, ND2, OD1, HD21, HD22),
    "ASP": (CB, HB2, HB3, CG, OD1, OD2),
    "CYS": (CB, HB2, HB3, SG, HG),
    "CYX": (CB, HB2, HB3, SG),
    "GLN": (CB, HB2, HB3, CG, HG2, HG3, CD, OE1, NE2, HE21, HE22),
    "GLU": (CB, HB2, HB3, CG, HG2, HG3, CD, OE1, OE2),
    "GLY": (),
    "HID": (CB, HB2, HB3, CG, ND1, HD1, CE1, HE1, NE2, CD2, HD2),
    "HIE": (CB, HB2, HB3, CG, ND1, CE1, HE1, NE2, HE2, CD2, HD2),
    "ILE": (CB, HB, CG2, HG21, HG22, HG23, CG1, HG12, HG13, CD1, HD11, HD12, HD13),
    "LEU": (CB, HB2, HB3, CG, HG, CD1, HD11, HD12, HD13, CD2, HD21, HD22, HD23),
    "LYS": (CD, HD2, HD3, CE, HE2, HE3, NZ, HZ1, HZ2, HZ3),
    "MET": (CG, HG2, HG3, SD, CE, HE1, HE2, HE3),
    "PHE": (CB, HB2, HB3, CG, CD1, HD1, CE1, HE1, CZ, HZ, CE2, HE2, CD2, HD2),
    "PRO": (N, CD, HD2, HD3, CG, HG2, HG3, CB, HB2, HB3, CA, HA, C, O),
    "SER": (CB, HB2, HB3, OG, HG),
    "THR": (CB, HB, CG2, HG21, HG22, HG23, OG1, HG1),
    "TRP": (
        CB,
        HB2,
        HB3,
        CG,
        CD1,
        HD1,
        NE1,
        HE1,
        CE2,
        CZ2,
        HZ2,
        CH2,
        HH2,
        CZ3,
        HZ3,
        CE3,
        HE3,
        CD2,
    ),
    "TYR": (CB, HB2, HB3, CG, CD1, HD1, CE1, HE1, CZ, OH, HH, CE2, HE2, CD2, HD2),
    "VAL": (),
}
PROTEIN_BACKBONE_ATOMS: tuple[str, ...] = (N, H, H1, H2, H3, CA, HA, C, O, OXT)
