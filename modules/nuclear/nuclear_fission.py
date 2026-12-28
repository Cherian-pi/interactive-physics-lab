# modules/nuclear_fission.py
"""
Nuclear Fission Interactive Module
===================================
Choose any element from the periodic table, select an isotope, and put it
in a fission reactor. The module runs four sequential physics gates to
determine what happens, then either runs a live chain-reaction simulation
or explains precisely why the element can't sustain fission.

Physics engine
--------------
- Fissility parameter:  x = Z² / A  (liquid-drop spontaneous fission threshold ~47)
- Q-value via SEMF:     Q = BE(products) − BE(parent+n)
- Neutron economy:      simplified ν·σ_f / σ_total classification
- Chain reaction:       stochastic branching ensemble reusing decay-engine pattern

Integrates with binding_energy.py (shared SEMF functions) and
radioactive_decay.py (shared visual / state patterns).
"""

import time
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# ── shared SEMF from binding_energy ──────────────────────────────────────────
AMU_TO_MEV = 931.49410242
PROTON_MASS_U = 1.007276466621
NEUTRON_MASS_U = 1.00866491595

A_V = 15.75   # volume
A_S = 17.8    # surface
A_C = 0.711   # Coulomb
A_A = 23.7    # asymmetry
A_P = 34.0    # pairing

MODULE_PREFIX = "fis"

# ── Neutron energy states and colours ────────────────────────────────────────
# Three-band model: fast (>1 keV), epithermal (1 eV–1 keV), thermal (<1 eV)
NEUTRON_ENERGY_BANDS = {
    "fast":        {"label": "Fast (>1 keV)",       "color": "#ef4444", "eV": 1e6},
    "epithermal":  {"label": "Epithermal (1 eV–1 keV)", "color": "#f59e0b", "eV": 1e3},
    "thermal":     {"label": "Thermal (<1 eV)",     "color": "#38bdf8", "eV": 0.025},
}

# ── Moderator presets ─────────────────────────────────────────────────────────
# slowing_rate: fraction of fast→thermal conversion per sim step (higher = faster thermalisation)
# absorption_penalty: fraction of neutrons absorbed by moderator per step (parasitic capture)
# sigma_f_multiplier: how much thermal cross-section improves relative to bare fast value
# description: shown in the info card
MODERATOR_PRESETS = {
    "None (bare core)": {
        "slowing_rate":       0.0,
        "absorption_penalty": 0.0,
        "sigma_f_multiplier": 1.0,
        "color":              "#6b7280",
        "description":
            "No moderator — all neutrons remain fast. Only isotopes with high fast-neutron "
            "cross-sections (U-235, Pu-239) fission efficiently. U-238 can fission but poorly. "
            "This is the fast-reactor configuration.",
    },
    "Light water (H₂O)": {
        "slowing_rate":       0.28,
        "absorption_penalty": 0.015,
        "sigma_f_multiplier": 16.0,
        "color":              "#38bdf8",
        "description":
            "Light water is the most common reactor moderator (PWR, BWR). Hydrogen atoms are "
            "nearly the same mass as neutrons — very efficient energy transfer per collision. "
            "High slowing power but also absorbs neutrons (σ_abs = 0.33 barn for H). "
            "Requires enriched uranium (~3–5% U-235).",
    },
    "Heavy water (D₂O)": {
        "slowing_rate":       0.18,
        "absorption_penalty": 0.002,
        "sigma_f_multiplier": 18.0,
        "color":              "#818cf8",
        "description":
            "Deuterium has almost zero neutron absorption (σ_abs = 0.0005 barn). "
            "Slower thermalisation than H₂O but far fewer parasitic captures. "
            "Allows natural uranium fuel (no enrichment needed) — the CANDU reactor principle. "
            "Expensive to produce.",
    },
    "Graphite (C)": {
        "slowing_rate":       0.08,
        "absorption_penalty": 0.004,
        "sigma_f_multiplier": 14.0,
        "color":              "#94a3b8",
        "description":
            "Carbon slows neutrons less efficiently than water (heavier nucleus) but has very "
            "low absorption. Used in Fermi's Chicago Pile-1 (1942), the RBMK (Chernobyl), and "
            "gas-cooled reactors. Enables natural uranium but requires very pure graphite "
            "(impurities absorb neutrons).",
    },
    "Beryllium (Be)": {
        "slowing_rate":       0.12,
        "absorption_penalty": 0.001,
        "sigma_f_multiplier": 15.0,
        "color":              "#4ade80",
        "description":
            "Excellent moderator — low mass, extremely low absorption, and also a neutron "
            "reflector (neutron-n reactions produce extra neutrons). Used in research reactors "
            "and SNAP space reactors. Toxic and expensive, so rare in power reactors.",
    },
}

ELEMENT_SYMBOLS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]

ELEMENT_NAMES = [
    "", "Hydrogen", "Helium", "Lithium", "Beryllium", "Boron", "Carbon",
    "Nitrogen", "Oxygen", "Fluorine", "Neon", "Sodium", "Magnesium",
    "Aluminium", "Silicon", "Phosphorus", "Sulfur", "Chlorine", "Argon",
    "Potassium", "Calcium", "Scandium", "Titanium", "Vanadium", "Chromium",
    "Manganese", "Iron", "Cobalt", "Nickel", "Copper", "Zinc", "Gallium",
    "Germanium", "Arsenic", "Selenium", "Bromine", "Krypton", "Rubidium",
    "Strontium", "Yttrium", "Zirconium", "Niobium", "Molybdenum",
    "Technetium", "Ruthenium", "Rhodium", "Palladium", "Silver", "Cadmium",
    "Indium", "Tin", "Antimony", "Tellurium", "Iodine", "Xenon", "Caesium",
    "Barium", "Lanthanum", "Cerium", "Praseodymium", "Neodymium",
    "Promethium", "Samarium", "Europium", "Gadolinium", "Terbium",
    "Dysprosium", "Holmium", "Erbium", "Thulium", "Ytterbium", "Lutetium",
    "Hafnium", "Tantalum", "Tungsten", "Rhenium", "Osmium", "Iridium",
    "Platinum", "Gold", "Mercury", "Thallium", "Lead", "Bismuth",
    "Polonium", "Astatine", "Radon", "Francium", "Radium", "Actinium",
    "Thorium", "Protactinium", "Uranium", "Neptunium", "Plutonium",
    "Americium", "Curium", "Berkelium", "Californium", "Einsteinium",
    "Fermium", "Mendelevium", "Nobelium", "Lawrencium",
]

# Periodic table layout: (symbol, Z, period, group)
# group 0 = lanthanide/actinide row
PERIODIC_TABLE_LAYOUT = [
    ("H",1,1,1),("He",2,1,18),
    ("Li",3,2,1),("Be",4,2,2),("B",5,2,13),("C",6,2,14),("N",7,2,15),
    ("O",8,2,16),("F",9,2,17),("Ne",10,2,18),
    ("Na",11,3,1),("Mg",12,3,2),("Al",13,3,13),("Si",14,3,14),("P",15,3,15),
    ("S",16,3,16),("Cl",17,3,17),("Ar",18,3,18),
    ("K",19,4,1),("Ca",20,4,2),("Sc",21,4,3),("Ti",22,4,4),("V",23,4,5),
    ("Cr",24,4,6),("Mn",25,4,7),("Fe",26,4,8),("Co",27,4,9),("Ni",28,4,10),
    ("Cu",29,4,11),("Zn",30,4,12),("Ga",31,4,13),("Ge",32,4,14),("As",33,4,15),
    ("Se",34,4,16),("Br",35,4,17),("Kr",36,4,18),
    ("Rb",37,5,1),("Sr",38,5,2),("Y",39,5,3),("Zr",40,5,4),("Nb",41,5,5),
    ("Mo",42,5,6),("Tc",43,5,7),("Ru",44,5,8),("Rh",45,5,9),("Pd",46,5,10),
    ("Ag",47,5,11),("Cd",48,5,12),("In",49,5,13),("Sn",50,5,14),("Sb",51,5,15),
    ("Te",52,5,16),("I",53,5,17),("Xe",54,5,18),
    ("Cs",55,6,1),("Ba",56,6,2),("La",57,6,3),("Hf",72,6,4),("Ta",73,6,5),
    ("W",74,6,6),("Re",75,6,7),("Os",76,6,8),("Ir",77,6,9),("Pt",78,6,10),
    ("Au",79,6,11),("Hg",80,6,12),("Tl",81,6,13),("Pb",82,6,14),("Bi",83,6,15),
    ("Po",84,6,16),("At",85,6,17),("Rn",86,6,18),
    ("Fr",87,7,1),("Ra",88,7,2),("Ac",89,7,3),("Rf",104,7,4),("Db",105,7,5),
    ("Sg",106,7,6),("Bh",107,7,7),("Hs",108,7,8),("Mt",109,7,9),("Ds",110,7,10),
    ("Rg",111,7,11),("Cn",112,7,12),("Nh",113,7,13),("Fl",114,7,14),
    ("Mc",115,7,15),("Lv",116,7,16),("Ts",117,7,17),("Og",118,7,18),
    # Lanthanides (period 8 = visual row for lanthanides)
    ("Ce",58,8,4),("Pr",59,8,5),("Nd",60,8,6),("Pm",61,8,7),("Sm",62,8,8),
    ("Eu",63,8,9),("Gd",64,8,10),("Tb",65,8,11),("Dy",66,8,12),("Ho",67,8,13),
    ("Er",68,8,14),("Tm",69,8,15),("Yb",70,8,16),("Lu",71,8,17),
    # Actinides (period 9)
    ("Th",90,9,4),("Pa",91,9,5),("U",92,9,6),("Np",93,9,7),("Pu",94,9,8),
    ("Am",95,9,9),("Cm",96,9,10),("Bk",97,9,11),("Cf",98,9,12),("Es",99,9,13),
    ("Fm",100,9,14),("Md",101,9,15),("No",102,9,16),("Lr",103,9,17),
]

# ── Fission classification database ─────────────────────────────────────────
# Category: "fissile" | "fissionable" | "possible" | "too_light" | "too_stable"
KNOWN_FISSION_DATA: Dict[str, Dict] = {
    # Fissile: sustain thermal neutron chain reaction
    "U-235":  {"category": "fissile",      "nu": 2.43, "sigma_f_barn": 585,  "fragments": ("Ba-141", "Kr-92"),  "note": "The primary fuel of thermal nuclear reactors and the Little Boy weapon design."},
    "U-233":  {"category": "fissile",      "nu": 2.50, "sigma_f_barn": 531,  "fragments": ("I-131",  "Nb-100"), "note": "Bred from Th-232. Thorium fuel cycle. Exceptional neutron economy."},
    "Pu-239": {"category": "fissile",      "nu": 2.89, "sigma_f_barn": 748,  "fragments": ("Ba-144", "Sr-94"),  "note": "Bred from U-238. Used in Fat Man and modern weapons. Higher ν than U-235."},
    "Pu-241": {"category": "fissile",      "nu": 2.94, "sigma_f_barn": 1011, "fragments": ("Cs-137", "Rb-104"), "note": "Fissile isotope that builds up in reactor-grade plutonium."},
    "Am-242": {"category": "fissile",      "nu": 3.26, "sigma_f_barn": 2100, "fragments": ("Mo-99",  "Cs-140"), "note": "Metastable Am-242m has one of the highest known fission cross-sections."},
    "Cf-251": {"category": "fissile",      "nu": 4.06, "sigma_f_barn": 4898, "fragments": ("Pd-117", "In-131"), "note": "Highest known fission cross-section. Used as a portable neutron source."},
    # Fissionable: fission possible with fast neutrons, won't sustain thermal chain
    "U-238":  {"category": "fissionable",  "nu": 2.30, "sigma_f_barn": 0.3,  "fragments": ("Xe-140", "Sr-94"),  "note": "Fertile material — absorbs neutrons to breed Pu-239. Threshold ~1 MeV neutrons needed."},
    "Th-232": {"category": "fissionable",  "nu": 1.90, "sigma_f_barn": 0.08, "fragments": ("Ru-106", "Te-123"), "note": "Fertile material for the thorium cycle. Breeds U-233. Fast-neutron fission only."},
    "Np-237": {"category": "fissionable",  "nu": 2.10, "sigma_f_barn": 0.02, "fragments": ("Cs-137", "Mo-97"),  "note": "Long-lived minor actinide waste product. Fast-spectrum fission only."},
    "Pa-231": {"category": "fissionable",  "nu": 2.00, "sigma_f_barn": 0.01, "fragments": ("Te-130", "Nb-99"),  "note": "Intermediate in thorium cycle. Not a practical fuel."},
    "Pu-240": {"category": "fissionable",  "nu": 2.80, "sigma_f_barn": 0.06, "fragments": ("Xe-140", "Ru-97"),  "note": "High spontaneous fission rate makes it problematic for weapon design."},
    "Am-241": {"category": "fissionable",  "nu": 3.20, "sigma_f_barn": 3.2,  "fragments": ("La-139", "Mo-99"),  "note": "Minor actinide. Present in smoke detectors at µg level."},
    "Cm-244": {"category": "fissionable",  "nu": 2.80, "sigma_f_barn": 1.0,  "fragments": ("Pd-112", "Te-129"), "note": "Used in radioisotope thermoelectric generators. High neutron emission from spontaneous fission."},
}

# ── SEMF physics functions ───────────────────────────────────────────────────
def _pairing(a: int, z: int) -> float:
    n = a - z
    if a % 2 == 1:
        return 0.0
    if z % 2 == 0 and n % 2 == 0:
        return A_P / (a ** 0.75)
    return -A_P / (a ** 0.75)


def semf_be(a: int, z: int) -> float:
    """Total binding energy in MeV via SEMF."""
    if a <= 0 or z < 0 or z > a:
        return 0.0
    be = (A_V * a
          - A_S * a ** (2 / 3)
          - A_C * z * (z - 1) / a ** (1 / 3)
          - A_A * (a - 2 * z) ** 2 / a
          + _pairing(a, z))
    return max(be, 0.0)


def semf_bea(a: int, z: int) -> float:
    return semf_be(a, z) / a if a > 0 else 0.0


def fissility(z: int, a: int) -> float:
    """Z²/A — liquid-drop fissility parameter. Spontaneous fission threshold ≈ 47."""
    if a <= 0:
        return 0.0
    return z * z / a


def approx_stable_z(a: int) -> float:
    if a <= 0:
        return 0.0
    return a / (2.0 + 0.015 * a ** (2 / 3))


def most_probable_fragments(a_parent: int, z_parent: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    Return (Z1,A1), (Z2,A2) for the most energetically favourable asymmetric split.
    Uses SEMF maximisation: search over heavy fragment A in [0.55A, 0.65A],
    then fix light fragment by conservation, pick the split with highest Q.
    Neutrons released = ν (approximated as 2.5, rounded to nearest int for display).
    """
    a_total = a_parent + 1   # compound nucleus (parent + 1 thermal neutron)
    z_total = z_parent

    best_q = -1e9
    best_pair: Tuple[Tuple[int,int], Tuple[int,int]] = ((0, 0), (0, 0))

    nu_prompt = 2  # prompt neutrons released

    for a_h in range(int(0.55 * a_total), int(0.65 * a_total) + 1):
        a_l = a_total - a_h - nu_prompt
        if a_l < 10 or a_h <= a_l:
            continue
        z_h = max(1, round(approx_stable_z(a_h)))
        z_l = z_total - z_h
        if z_l < 1 or z_l >= a_l:
            continue

        be_parent = semf_be(a_parent, z_parent) + 0.0   # neutron has ~0 BE
        be_products = semf_be(a_h, z_h) + semf_be(a_l, z_l)
        q = be_products - be_parent
        if q > best_q:
            best_q = q
            best_pair = ((z_h, a_h), (z_l, a_l))

    return best_pair


def compute_q_value(a_parent: int, z_parent: int) -> float:
    """Q-value for most-probable fission in MeV."""
    (z_h, a_h), (z_l, a_l) = most_probable_fragments(a_parent, z_parent)
    be_in = semf_be(a_parent, z_parent)
    be_out = semf_be(a_h, z_h) + semf_be(a_l, z_l)
    return be_out - be_in   # positive = energy released


def build_fragment_yield_distribution(a_parent: int, z_parent: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a realistic fission fragment mass yield distribution Y(A).

    The distribution is modelled as a sum of two Gaussians (the characteristic
    double hump) plus a small symmetric component for symmetric fission.

    Real U-235 thermal fission peaks near A ≈ 95 (light peak) and A ≈ 139 (heavy peak).
    The peak positions scale approximately with the parent compound nucleus mass.

    Returns
    -------
    a_vals   : np.ndarray of fragment mass numbers (integer range)
    yield_pct: np.ndarray of relative yield in % (sums to ~200%, i.e. two fragments per fission)
    """
    a_compound = a_parent + 1          # compound nucleus after neutron capture
    nu_prompt = 2                       # prompt neutrons released (subtracted from total)
    a_total_frags = a_compound - nu_prompt  # total mass in fragments

    # Heavy peak: ~59–62% of a_compound for actinides, shifts slightly with Z
    # Empirical scaling from known data (U-235 heavy peak ≈ 139, Pu-239 ≈ 140)
    a_heavy_center = round(0.590 * a_compound + 0.5 * (z_parent - 92) * 0.3)
    a_light_center = a_total_frags - a_heavy_center

    # Width of each peak — heavy peak slightly wider than light
    sigma_heavy = 5.5 + 0.01 * (a_parent - 235)
    sigma_light = 5.0 + 0.01 * (a_parent - 235)

    # Symmetric fission component — small Gaussian centred at A/2
    a_sym = a_total_frags / 2.0
    sigma_sym = 3.5

    a_min = max(60, a_light_center - 35)
    a_max = min(a_heavy_center + 35, a_parent - 10)
    a_vals = np.arange(a_min, a_max + 1, dtype=float)

    # Two asymmetric humps + symmetric component
    y_heavy = np.exp(-0.5 * ((a_vals - a_heavy_center) / sigma_heavy) ** 2)
    y_light = np.exp(-0.5 * ((a_vals - a_light_center) / sigma_light) ** 2)
    y_sym   = 0.08 * np.exp(-0.5 * ((a_vals - a_sym) / sigma_sym) ** 2)

    raw = y_heavy + y_light + y_sym
    # Normalise so total yield integrates to 200% (two fragments per fission)
    if raw.sum() > 0:
        yield_pct = 200.0 * raw / raw.sum()
    else:
        yield_pct = raw

    return a_vals, yield_pct


def get_fragment_element_labels(
    a_vals: np.ndarray, z_parent: int, a_parent: int
) -> List[str]:
    """
    For each mass number in a_vals, compute the approximate Z of the most-stable
    fragment and return its element symbol for annotation.
    Only annotate peaks (local maxima above 4% yield) to avoid clutter.
    """
    labels = [""] * len(a_vals)
    a_compound = a_parent + 1
    nu = 2
    a_total = a_compound - nu

    # Find local maxima above threshold
    _, yield_pct = build_fragment_yield_distribution(a_parent, z_parent)
    threshold = 4.0

    for i in range(1, len(a_vals) - 1):
        if (yield_pct[i] > threshold
                and yield_pct[i] >= yield_pct[i - 1]
                and yield_pct[i] >= yield_pct[i + 1]):
            a = int(a_vals[i])
            z_frag = max(1, round(approx_stable_z(a)))
            labels[i] = f"{sym(z_frag)}-{a}"

    return labels
    """Q-value for most-probable fission in MeV."""
    (z_h, a_h), (z_l, a_l) = most_probable_fragments(a_parent, z_parent)
    nu = 2
    be_in = semf_be(a_parent, z_parent)
    be_out = semf_be(a_h, z_h) + semf_be(a_l, z_l)
    return be_out - be_in   # positive = energy released


def sym(z: int) -> str:
    if 0 < z < len(ELEMENT_SYMBOLS):
        return ELEMENT_SYMBOLS[z]
    return f"Z{z}"


def name(z: int) -> str:
    if 0 < z < len(ELEMENT_NAMES):
        return ELEMENT_NAMES[z]
    return f"Element {z}"


# ── Physics gate: four-stage assessment ─────────────────────────────────────
def assess_fission(z: int, a: int) -> Dict:
    """
    Run four sequential physics gates and return a structured assessment dict.

    Keys
    ----
    gate          : which gate failed ("light"|"fissility"|"qvalue"|"chain") or "pass"
    category      : "fissile"|"fissionable"|"possible"|"too_light"|"too_stable"
    bea           : BE/A of parent (MeV)
    fissility     : Z²/A
    q_value       : Q (MeV) — None if not computed
    fragments     : ((Z1,A1),(Z2,A2)) or None
    sym_fragments : ("X-A","Y-B") string pair
    known         : known database entry or None
    """
    isotope_key = f"{sym(z)}-{a}"
    known = KNOWN_FISSION_DATA.get(isotope_key)

    bea = semf_bea(a, z)
    x = fissility(z, a)
    n = a - z

    result: Dict = {
        "isotope": isotope_key,
        "z": z, "a": a, "n": n,
        "bea": bea,
        "fissility": x,
        "q_value": None,
        "fragments": None,
        "sym_fragments": None,
        "known": known,
        "gate": "pass",
        "category": known["category"] if known else None,
    }

    # ── Gate 1: mass number too small ────────────────────────────────────────
    if a < 90:
        result["gate"] = "light"
        result["category"] = "too_light"
        return result

    # ── Gate 2: fissility parameter ──────────────────────────────────────────
    # Neutron-induced fission threshold ≈ x > 33 (practical) or x > 47 (spontaneous)
    if x < 33.0:
        result["gate"] = "fissility"
        result["category"] = "too_stable"
        return result

    # ── Gate 3: Q-value ──────────────────────────────────────────────────────
    q = compute_q_value(a, z)
    result["q_value"] = q
    frags = most_probable_fragments(a, z)
    result["fragments"] = frags
    (z_h, a_h), (z_l, a_l) = frags
    result["sym_fragments"] = (f"{sym(z_h)}-{a_h}", f"{sym(z_l)}-{a_l}")

    if q < 0:
        result["gate"] = "qvalue"
        result["category"] = "too_stable"
        return result

    # ── Gate 4: neutron chain sustainability ─────────────────────────────────
    if known:
        result["category"] = known["category"]
    else:
        # Heuristic: x > 36 and Q > 150 MeV and Z ≥ 88 → probable fissionable
        if x > 36 and q > 150 and z >= 88:
            result["category"] = "fissionable"
        else:
            result["category"] = "possible"   # energetically possible but won't chain

    return result


# ── Session state helpers ────────────────────────────────────────────────────
def sk(name: str) -> str:
    return f"{MODULE_PREFIX}_{name}"


def init_state() -> None:
    defaults: Dict = {
        "selected_z": 92,           # Uranium default
        "selected_isotope_a": 235,
        "assessment": None,
        "sim_running": False,
        "sim_state": None,
        "k_eff": 0.95,
        "show_gate_detail": False,
        "sim_step": 0,
        "reactor_triggered": False,
        "moderator": "Light water (H₂O)",   # default moderator
    }
    for k, v in defaults.items():
        if sk(k) not in st.session_state:
            st.session_state[sk(k)] = v


# ── Chain reaction simulation state ─────────────────────────────────────────
def _default_sim_state(n_nuclei: int, assessment: Dict) -> Dict:
    rng = np.random.default_rng(42)
    r = np.sqrt(rng.random(n_nuclei)) * 0.88
    theta = rng.random(n_nuclei) * 2 * np.pi
    positions = np.column_stack((r * np.cos(theta), r * np.sin(theta)))

    return {
        "alive": np.ones(n_nuclei, dtype=bool),
        "positions": positions,
        "fission_events": [],
        "neutron_particles": [],
        "fragment_particles": [],
        "history_time": [0.0],
        "history_intact": [n_nuclei],
        "history_fissioned": [0],
        "history_neutrons": [0],
        "history_thermal_frac": [0.0],   # fraction of neutrons that are thermal
        "sim_time": 0.0,
        "total_fissioned": 0,
        "total_energy_mev": 0.0,
        "n0": n_nuclei,
        "assessment": assessment,
        "moderator": st.session_state.get(sk("moderator"), "None (bare core)"),
    }


def sim_state() -> Optional[Dict]:
    return st.session_state.get(sk("sim_state"))


def _make_neutron(origin: np.ndarray, rng: np.random.Generator, seed_offset: int,
                  moderator_name: str = "None (bare core)") -> Dict:
    """Create an in-flight neutron. Energy band starts as 'fast' (born from fission).
    The moderator will thermalize it over subsequent steps."""
    angle = rng.uniform(0, 2 * np.pi)
    speed = rng.uniform(0.06, 0.14)
    # Moderators slow neutrons, so thermal neutrons move visually slower
    mod = MODERATOR_PRESETS.get(moderator_name, MODERATOR_PRESETS["None (bare core)"])
    speed_scale = 1.0 - 0.45 * mod["slowing_rate"]   # thermal neutrons drift slower
    return {
        "x": float(origin[0]), "y": float(origin[1]),
        "vx": speed * speed_scale * np.cos(angle),
        "vy": speed * speed_scale * np.sin(angle),
        "age": 0.0,
        "life": rng.uniform(0.6, 2.2),
        "trail_x": [float(origin[0])],
        "trail_y": [float(origin[1])],
        "energy_band": "fast",   # "fast" | "epithermal" | "thermal"
        "thermalisation_progress": 0.0,   # 0.0 = fast, 1.0 = fully thermal
    }


def _make_fragment(origin: np.ndarray, angle: float, sym1: str, sym2: str) -> Tuple[Dict, Dict]:
    speed = 0.09
    f1 = {"x": float(origin[0]), "y": float(origin[1]),
          "vx": speed * np.cos(angle), "vy": speed * np.sin(angle),
          "age": 0.0, "life": 1.2, "label": sym1,
          "trail_x": [float(origin[0])], "trail_y": [float(origin[1])]}
    f2 = {"x": float(origin[0]), "y": float(origin[1]),
          "vx": -speed * np.cos(angle), "vy": -speed * np.sin(angle),
          "age": 0.0, "life": 1.2, "label": sym2,
          "trail_x": [float(origin[0])], "trail_y": [float(origin[1])]}
    return f1, f2


def advance_sim(dt: float, k_eff: float) -> None:
    ss = sim_state()
    if ss is None:
        return

    assessment = ss["assessment"]
    cat = assessment["category"]
    q_per_event = max(0.0, assessment.get("q_value") or 0.0)
    sym_f = assessment.get("sym_fragments") or ("X", "Y")
    rng = np.random.default_rng(int(ss["sim_time"] * 10000 + ss["total_fissioned"] + 37))

    # ── Moderator physics ─────────────────────────────────────────────────────
    moderator_name = ss.get("moderator", "None (bare core)")
    mod = MODERATOR_PRESETS.get(moderator_name, MODERATOR_PRESETS["None (bare core)"])
    slowing_rate = mod["slowing_rate"]
    absorption_penalty = mod["absorption_penalty"]
    sigma_multiplier = mod["sigma_f_multiplier"]

    alive = ss["alive"]
    positions = ss["positions"]
    alive_idx = np.flatnonzero(alive)

    # ── Fission rate: base × moderator cross-section boost ────────────────────
    # Thermal neutrons interact with U-235 ~580× more than fast neutrons.
    # We approximate this by computing the average thermalisation of current neutrons
    # and blending base_rate with a thermally-boosted rate.
    n_neutrons = len(ss["neutron_particles"])
    if n_neutrons > 0:
        thermal_frac = np.mean([
            n["thermalisation_progress"] for n in ss["neutron_particles"]
        ])
    else:
        thermal_frac = 0.0

    # Effective cross-section multiplier: interpolate between 1.0 (fast) and sigma_multiplier (thermal)
    eff_multiplier = 1.0 + (sigma_multiplier - 1.0) * thermal_frac

    if cat == "fissile":
        base_rate = 0.18 * k_eff * eff_multiplier / max(1.0, sigma_multiplier * 0.5)
    elif cat == "fissionable":
        # Fissionable isotopes need fast neutrons — thermal neutrons actually HURT them
        # (absorbed without fission). Penalise by thermal fraction.
        base_rate = 0.04 * (1.0 - 0.7 * thermal_frac)
    else:
        base_rate = 0.0

    if len(alive_idx) > 0 and base_rate > 0:
        p_fission = 1.0 - np.exp(-base_rate * dt)
        rolls = rng.random(len(alive_idx))
        newly_fissioned = alive_idx[rolls < p_fission]

        for idx in newly_fissioned:
            alive[idx] = False
            origin = positions[idx]

            if cat == "fissile":
                nu = max(1, int(rng.normal(2.5 * k_eff, 0.5)))
            else:
                nu = 2
            nu = min(nu, 4)

            for _ in range(nu):
                ss["neutron_particles"].append(
                    _make_neutron(origin, rng, int(ss["sim_time"] * 1000), moderator_name)
                )

            frag_angle = rng.uniform(0, 2 * np.pi)
            f1, f2 = _make_fragment(origin, frag_angle, sym_f[0], sym_f[1])
            ss["fragment_particles"].extend([f1, f2])

            ss["total_fissioned"] += 1
            ss["total_energy_mev"] += q_per_event

    # ── Advance neutrons + apply thermalisation + moderator absorption ────────
    live_neutrons = []
    for n in ss["neutron_particles"]:
        # Thermalisation: progress increases per step at slowing_rate
        prev_progress = n["thermalisation_progress"]
        n["thermalisation_progress"] = min(1.0, prev_progress + slowing_rate * dt * 3.5)

        # Update energy band from thermalisation progress
        p = n["thermalisation_progress"]
        if p < 0.35:
            n["energy_band"] = "fast"
        elif p < 0.75:
            n["energy_band"] = "epithermal"
        else:
            n["energy_band"] = "thermal"

        # Moderator parasitic absorption — thermal neutrons have higher capture rate in moderator
        abs_prob = absorption_penalty * dt * (1.0 + 2.0 * p)
        if rng.random() < abs_prob:
            continue   # neutron absorbed by moderator — lost

        n["x"] += n["vx"] * dt
        n["y"] += n["vy"] * dt
        n["age"] += dt
        n["trail_x"].append(n["x"])
        n["trail_y"].append(n["y"])
        if len(n["trail_x"]) > 14:
            n["trail_x"] = n["trail_x"][-14:]
            n["trail_y"] = n["trail_y"][-14:]
        if n["age"] < n["life"] and (abs(n["x"]) < 2.5 and abs(n["y"]) < 2.5):
            live_neutrons.append(n)
    ss["neutron_particles"] = live_neutrons

    # ── Advance fragment particles (unchanged) ────────────────────────────────
    live_frags = []
    for f in ss["fragment_particles"]:
        f["x"] += f["vx"] * dt
        f["y"] += f["vy"] * dt
        f["age"] += dt
        f["trail_x"].append(f["x"])
        f["trail_y"].append(f["y"])
        if len(f["trail_x"]) > 8:
            f["trail_x"] = f["trail_x"][-8:]
            f["trail_y"] = f["trail_y"][-8:]
        if f["age"] < f["life"]:
            live_frags.append(f)
    ss["fragment_particles"] = live_frags

    ss["sim_time"] += dt
    fissioned_count = int(np.sum(~alive))
    n_live = len(ss["neutron_particles"])
    thermal_frac_now = (
        np.mean([n["thermalisation_progress"] for n in ss["neutron_particles"]])
        if n_live > 0 else 0.0
    )
    ss["history_time"].append(ss["sim_time"])
    ss["history_intact"].append(int(np.sum(alive)))
    ss["history_fissioned"].append(fissioned_count)
    ss["history_neutrons"].append(n_live)
    ss["history_thermal_frac"].append(thermal_frac_now)

# ── CSS injection ─────────────────────────────────────────────────────────────
def inject_style() -> None:
    if st.session_state.get(sk("style_loaded")):
        return
    st.session_state[sk("style_loaded")] = True
    st.markdown("""
<style>
div[data-testid="stMetric"] {
    background: linear-gradient(160deg,#0f172a,#1e293b);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 16px;
    padding: 0.5rem 0.8rem;
}
.fis-card {
    background: linear-gradient(160deg,#0f172a,#111827);
    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 18px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
}
.fis-card h4 { margin:0 0 0.5rem 0; color:#f8fafc; font-size:1rem; }
.fis-note { color:#cbd5e1; font-size:0.93rem; line-height:1.5; margin:0; }
.fis-gate-fail {
    background: linear-gradient(160deg,#1c0a0a,#2d0f0f);
    border: 1px solid #ef4444;
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
}
.fis-gate-warn {
    background: linear-gradient(160deg,#1a1200,#2a1e00);
    border: 1px solid #f59e0b;
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
}
.fis-gate-pass {
    background: linear-gradient(160deg,#051a0a,#0a2e14);
    border: 1px solid #22c55e;
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
}
.fis-mini { color:#94a3b8; font-size:0.86rem; margin-top:0.3rem; }
</style>
""", unsafe_allow_html=True)


def fis_card(title: str, body: str, style: str = "") -> None:
    css_class = {"fail": "fis-gate-fail", "warn": "fis-gate-warn",
                 "pass": "fis-gate-pass"}.get(style, "fis-card")
    st.markdown(
        f"<div class='{css_class}'><h4>{title}</h4><p class='fis-note'>{body}</p></div>",
        unsafe_allow_html=True,
    )


# ── Periodic table renderer ───────────────────────────────────────────────────
def draw_periodic_table(selected_z: int, assessment: Optional[Dict]) -> None:
    """Render a matplotlib periodic table. Colour by fission category of the selected element."""
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.set_facecolor("#060d1a")
    fig.patch.set_facecolor("#060d1a")
    ax.set_xlim(0, 19)
    ax.set_ylim(-1.2, 10.5)
    ax.axis("off")

    def cell_color(z: int) -> Tuple[str, str]:
        """Return (facecolor, textcolor) for a periodic table cell."""
        if z == selected_z:
            return "#f59e0b", "#0f172a"
        # Colour by fission category based on Z
        if z in {92, 94, 95, 98, 100}:   # known fissile Z
            return "#14532d", "#4ade80"
        if z in {90, 91, 93, 96, 97, 99}:  # fissionable
            return "#1e3a5f", "#7dd3fc"
        if z >= 82:                         # heavy, possibly fissionable
            return "#1a1a2e", "#a5b4fc"
        if z >= 56:                         # lanthanides/actinides/heavy metals
            return "#1a1200", "#fde68a"
        return "#111827", "#94a3b8"         # everything else

    for (symbol, z, period, group) in PERIODIC_TABLE_LAYOUT:
        row = period - 1
        col = group - 1
        # Lanthanide/actinide offset rows
        if period == 8:
            row = 8.5
            col = group  # already offset
        elif period == 9:
            row = 9.5
            col = group

        fc, tc = cell_color(z)
        rect = mpatches.FancyBboxPatch(
            (col + 0.04, 9.5 - row + 0.04), 0.90, 0.88,
            boxstyle="round,pad=0.04",
            facecolor=fc, edgecolor="#374151" if z != selected_z else "#f59e0b",
            linewidth=1.5 if z == selected_z else 0.5,
            zorder=2,
        )
        ax.add_patch(rect)

        # Symbol
        ax.text(col + 0.49, 9.5 - row + 0.54, symbol,
                color=tc, fontsize=5.8, ha="center", va="center",
                fontweight="bold" if z == selected_z else "normal", zorder=3)
        # Atomic number
        ax.text(col + 0.49, 9.5 - row + 0.82, str(z),
                color=tc, fontsize=3.8, ha="center", va="center", zorder=3)

    # Gap marker between main block and lanthanide/actinide rows
    ax.text(2.8, 0.85, "57–71", color="#475569", fontsize=5.5, ha="center", va="center")
    ax.text(2.8, -0.15, "89–103", color="#475569", fontsize=5.5, ha="center", va="center")

    # Legend
    legend_items = [
        ("#f59e0b", "#0f172a", "Selected"),
        ("#14532d", "#4ade80", "Fissile"),
        ("#1e3a5f", "#7dd3fc", "Fissionable"),
        ("#1a1a2e", "#a5b4fc", "Heavy (possible)"),
        ("#111827", "#94a3b8", "Other"),
    ]
    for i, (fc, tc, label) in enumerate(legend_items):
        rect = mpatches.FancyBboxPatch(
            (0.1 + i * 3.7, -0.95), 1.2, 0.7,
            boxstyle="round,pad=0.05", facecolor=fc, edgecolor="#374151", linewidth=0.5,
        )
        ax.add_patch(rect)
        ax.text(0.70 + i * 3.7, -0.60, label, color=tc, fontsize=5.5, va="center")

    ax.set_title("Click an element below → select isotope → launch reactor",
                 color="#cbd5e1", fontsize=10, pad=4)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── Assessment gate display ───────────────────────────────────────────────────
def render_gate_1_fail(r: Dict) -> None:
    z, a = r["z"], r["a"]
    bea = r["bea"]
    fis_card(
        "❌ Gate 1 failed — Mass number too small (A < 90)",
        f"{sym(z)}-{a} has A = {a}, far below the minimum mass (~90) needed for fission to release energy.<br><br>"
        f"BE/A for {sym(z)}-{a} = <strong>{bea:.3f} MeV</strong>. "
        "The binding energy per nucleon curve peaks near iron (A ≈ 56). For nuclei lighter than roughly A ≈ 90, "
        "splitting the nucleus would produce fragments with <em>lower</em> binding energy per nucleon — "
        "energy would need to be <em>supplied</em>, not released. "
        "Light nuclei gain energy through <strong>fusion</strong>, not fission.",
        style="fail",
    )
    st.latex(r"Q = \mathrm{BE(fragments)} - \mathrm{BE(parent)} < 0 \quad \text{for } A < 90")
    _draw_bea_curve_with_marker(z, a, "wrong side of curve — fusion territory")


def render_gate_2_fail(r: Dict) -> None:
    z, a = r["z"], r["a"]
    x = r["fissility"]
    fis_card(
        f"❌ Gate 2 failed — Fissility parameter too low (Z²/A = {x:.2f} < 33)",
        f"The liquid-drop model fissility parameter x = Z²/A = {z}²/{a} = <strong>{x:.3f}</strong>.<br><br>"
        "For neutron-induced fission to occur, x must exceed roughly 33. "
        "Below this threshold, the Coulomb repulsion between the two emerging fragments is not strong enough "
        "to overcome the surface energy cost of deforming the nucleus — the nucleus simply restores its "
        "spherical shape after any deformation. "
        f"{sym(z)}-{a} is too tightly held together by the nuclear force relative to its electrostatic energy. "
        "The spontaneous fission threshold is even higher at x ≈ 47.",
        style="fail",
    )
    st.latex(r"x = \frac{Z^2}{A} \qquad \text{neutron-induced threshold} \approx 33, \quad \text{spontaneous} \approx 47")
    _draw_fissility_gauge(x)


def render_gate_3_fail(r: Dict) -> None:
    z, a = r["z"], r["a"]
    q = r["q_value"]
    fis_card(
        f"❌ Gate 3 failed — Q-value is negative (Q = {q:.1f} MeV)",
        f"SEMF calculation for {sym(z)}-{a} fission gives Q = <strong>{q:.1f} MeV</strong>. "
        "A negative Q means the total binding energy of the products is <em>less</em> than the parent — "
        "the reaction would consume energy rather than release it. "
        "This nucleus lies in a region where the SEMF predicts unfavourable fragment binding.",
        style="fail",
    )
    st.latex(r"Q = \mathrm{BE}(F_1) + \mathrm{BE}(F_2) + \nu \cdot E_n - \mathrm{BE}(\text{compound nucleus})")


def render_fissionable_warning(r: Dict) -> None:
    z, a = r["z"], r["a"]
    known = r["known"]
    q = r["q_value"]
    sf = r["sym_fragments"]
    fis_card(
        f"⚠️ {sym(z)}-{a} is fissionable — but NOT fissile",
        f"Fission is energetically possible (Q ≈ {q:.0f} MeV). "
        f"Most probable fragments: <strong>{sf[0]} + {sf[1]}</strong>.<br><br>"
        "However, this isotope cannot sustain a thermal-neutron chain reaction. "
        "It requires <strong>fast neutrons</strong> (E > ~1 MeV) and has a very small fission cross-section "
        f"compared to neutron absorption (σ_f ≈ {known['sigma_f_barn'] if known else '~0.1'} barn). "
        "One fission event can be triggered, but the chain will not propagate.<br><br>"
        f"{known['note'] if known else 'This nucleus is fertile: it may absorb neutrons to breed a fissile isotope.'}",
        style="warn",
    )


def render_fissile_pass(r: Dict) -> None:
    z, a = r["z"], r["a"]
    known = r["known"]
    q = r["q_value"]
    sf = r["sym_fragments"]
    nu = known["nu"] if known else 2.5
    sigma = known["sigma_f_barn"] if known else "?"
    fis_card(
        f"✅ {sym(z)}-{a} is fissile — chain reaction possible",
        f"All four physics gates passed.<br>"
        f"Q ≈ <strong>{q:.0f} MeV</strong> per fission event. "
        f"Most probable fragments: <strong>{sf[0]} + {sf[1]}</strong>.<br>"
        f"Prompt neutrons per fission ν = <strong>{nu}</strong>. "
        f"Thermal fission cross-section σ_f = <strong>{sigma} barn</strong>.<br><br>"
        f"{known['note'] if known else 'A sustained chain reaction is theoretically possible.'}",
        style="pass",
    )


def render_possible_note(r: Dict) -> None:
    z, a = r["z"], r["a"]
    q = r["q_value"]
    sf = r["sym_fragments"]
    fis_card(
        f"⚠️ {sym(z)}-{a} — fission energetically possible but chain reaction unlikely",
        f"Q ≈ {q:.0f} MeV. Most probable fragments: {sf[0]} + {sf[1]}.<br><br>"
        "Fissility x > 33 and Q > 0, so the reaction is not thermodynamically forbidden. "
        "However, this isotope does not appear in known fission databases, "
        "likely because its neutron cross-section is too small to sustain a chain. "
        "A single fission event is shown.",
        style="warn",
    )


# ── Helper plots ──────────────────────────────────────────────────────────────
def style_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("#060d1a")
    ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel, color="#94a3b8", fontsize=9)
    ax.set_ylabel(ylabel, color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor("#374151")


def _draw_bea_curve_with_marker(z: int, a: int, label_suffix: str) -> None:
    a_vals = np.arange(2, 251)
    bea_vals = [semf_bea(int(av), int(round(approx_stable_z(int(av))))) for av in a_vals]
    selected_bea = semf_bea(a, z)

    fig, ax = plt.subplots(figsize=(12, 3.2))
    style_ax(ax, "Binding energy per nucleon — where does your nucleus sit?", "Mass number A", "BE/A (MeV)")
    ax.plot(a_vals, bea_vals, color="#60a5fa", linewidth=2.0, label="Most-bound trend")
    ax.axvline(56, linestyle="--", linewidth=1.0, color="#6b7280", alpha=0.6)
    ax.text(57, 7.8, "Fe-56\n(peak)", color="#9ca3af", fontsize=8)
    ax.scatter([a], [selected_bea], s=120, color="#ef4444", zorder=5,
               label=f"{sym(z)}-{a}  ({label_suffix})")
    ax.axvspan(0, 90, alpha=0.07, color="#3b82f6", label="Fusion favoured (A<90)")
    ax.axvspan(90, 250, alpha=0.04, color="#ef4444", label="Fission favoured (A>90)")
    ax.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white", fontsize=8)
    fig.tight_layout(pad=1.0)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _draw_fissility_gauge(x: float) -> None:
    fig, ax = plt.subplots(figsize=(10, 1.8))
    style_ax(ax, f"Fissility parameter gauge  (Z²/A = {x:.2f})", "Z²/A")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 55)
    ax.barh(0.5, x, height=0.55, color="#3b82f6", alpha=0.85)
    ax.axvline(33, color="#f59e0b", linewidth=2, label="Neutron-induced threshold (33)")
    ax.axvline(47, color="#ef4444", linewidth=2, label="Spontaneous fission threshold (47)")
    ax.text(x + 0.4, 0.5, f"{x:.1f}", color="white", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks([])
    ax.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white", fontsize=8, loc="upper left")
    fig.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def draw_single_fission_event(assessment: Dict) -> None:
    """Static diagram showing one fission event — used for fissionable/possible."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set_facecolor("#060d1a")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("#060d1a")

    # Parent nucleus
    ax.add_patch(plt.Circle((0, 0), 0.35, color="#fb923c", alpha=0.9, zorder=3))
    ax.text(0, 0, sym(assessment["z"]), color="black", ha="center", va="center",
            fontsize=9, fontweight="bold", zorder=4)

    # Incoming neutron
    ax.annotate("", xy=(-0.38, 0), xytext=(-1.4, 0),
                arrowprops=dict(arrowstyle="->", color="#7dd3fc", lw=2))
    ax.text(-0.9, 0.18, "n", color="#7dd3fc", fontsize=9)

    # Fragments flying apart
    sf = assessment.get("sym_fragments") or ("X", "Y")
    for dx, label, col in [(1.8, sf[0], "#4ade80"), (-1.8, sf[1], "#f472b6")]:
        ax.annotate("", xy=(dx * 0.7, 0), xytext=(0.4 * np.sign(dx), 0),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.add_patch(plt.Circle((dx, 0), 0.28, color=col, alpha=0.85, zorder=3))
        ax.text(dx, 0, label, color="black", ha="center", va="center",
                fontsize=7.5, fontweight="bold", zorder=4)

    # Neutrons emitted
    for angle, lab in [(55, "n"), (-55, "n"), (125, "n")]:
        rad = np.radians(angle)
        x2, y2 = 1.7 * np.cos(rad), 1.7 * np.sin(rad)
        ax.annotate("", xy=(x2, y2), xytext=(0.1 * np.cos(rad), 0.1 * np.sin(rad)),
                    arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.5))
        ax.text(x2 * 1.12, y2 * 1.12, lab, color="#fbbf24", fontsize=8, ha="center")

    q_val = assessment.get("q_value") or 0
    ax.text(0, -1.7, f"Single fission event  ·  Q ≈ {q_val:.0f} MeV  ·  No sustained chain",
            color="#94a3b8", ha="center", fontsize=9)

    fig.tight_layout(pad=0.5)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── Live chain reaction scene ─────────────────────────────────────────────────
def draw_chain_scene(assessment: Dict) -> None:
    ss = sim_state()
    if ss is None:
        return

    fig, ax = plt.subplots(figsize=(14, 9))   # full-width, tall
    ax.set_facecolor("#060d1a")
    fig.patch.set_facecolor("#060d1a")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")

    alive = ss["alive"]
    positions = ss["positions"]
    moderator_name = ss.get("moderator", "None (bare core)")
    mod = MODERATOR_PRESETS.get(moderator_name, MODERATOR_PRESETS["None (bare core)"])

    # ── intact nuclei ─────────────────────────────────────────────────────────
    if np.any(alive):
        ax.scatter(positions[alive, 0], positions[alive, 1],
                   s=55, c="#fb923c", edgecolors="#fdba74", linewidths=0.5,
                   alpha=0.92, zorder=4)
    # ── fissioned sites ───────────────────────────────────────────────────────
    if np.any(~alive):
        ax.scatter(positions[~alive, 0], positions[~alive, 1],
                   s=30, c="#1e293b", edgecolors="#374151", linewidths=0.5,
                   alpha=0.6, zorder=3)

    # ── neutron particles — colour by energy band ─────────────────────────────
    for n in ss["neutron_particles"]:
        age_frac = n["age"] / max(n["life"], 1e-9)
        alpha = max(0.0, 1.0 - age_frac)
        band = n.get("energy_band", "fast")
        neutron_col = NEUTRON_ENERGY_BANDS[band]["color"]

        tx, ty = n["trail_x"], n["trail_y"]
        for i in range(1, len(tx)):
            frac = i / max(1, len(tx) - 1)
            ax.plot(tx[i-1:i+1], ty[i-1:i+1], color=neutron_col,
                    linewidth=2.0 * frac, alpha=alpha * frac * 0.75, zorder=6)
        ax.scatter([n["x"]], [n["y"]], s=28, c=neutron_col,
                   edgecolors="white", linewidths=0.4, alpha=alpha, zorder=7)

    # ── fragment particles ────────────────────────────────────────────────────
    for f in ss["fragment_particles"]:
        age_frac = f["age"] / max(f["life"], 1e-9)
        alpha = max(0.0, 1.0 - age_frac)
        tx, ty = f["trail_x"], f["trail_y"]
        col = "#4ade80" if f["label"] == (assessment.get("sym_fragments") or ("X", ""))[0] else "#f472b6"
        for i in range(1, len(tx)):
            frac = i / max(1, len(tx) - 1)
            ax.plot(tx[i-1:i+1], ty[i-1:i+1], color=col,
                    linewidth=2.2 * frac, alpha=alpha * frac * 0.6, zorder=6)
        ax.scatter([f["x"]], [f["y"]], s=45, c=col,
                   edgecolors="white", linewidths=0.5, alpha=alpha * 0.92, zorder=7)
        if alpha > 0.3:
            ax.text(f["x"], f["y"], f["label"],
                    color="black", ha="center", va="center",
                    fontsize=5.5, fontweight="bold", zorder=8)

    # ── neutron energy legend ─────────────────────────────────────────────────
    legend_y = -1.05
    for i, (band, info) in enumerate(NEUTRON_ENERGY_BANDS.items()):
        ax.add_patch(mpatches.FancyBboxPatch(
            (-1.42 + i * 0.98, legend_y - 0.10), 0.92, 0.20,
            boxstyle="round,pad=0.03",
            facecolor=info["color"], alpha=0.25, edgecolor=info["color"], linewidth=1.0,
        ))
        ax.text(-0.96 + i * 0.98, legend_y,
                info["label"], color=info["color"],
                fontsize=6.0, ha="center", va="center")

    # ── status readout ────────────────────────────────────────────────────────
    n_intact = int(np.sum(alive))
    n_total = ss["n0"]
    ax.text(-1.45, 1.30, f"Intact: {n_intact}/{n_total}",
            color="#f8fafc", fontsize=9.5, fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.75))
    ax.text(1.45, 1.30, f"Energy: {ss['total_energy_mev']:.0f} MeV",
            color="#fbbf24", fontsize=9.5, fontweight="bold", va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.75))

    # Moderator badge
    ax.text(0, 1.30,
            f"Moderator: {moderator_name}",
            color=mod["color"], fontsize=8.5, fontweight="bold",
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.75))

    ax.text(0, -1.28,
            f"{assessment['isotope']}  ·  t = {ss['sim_time']:.2f}s  ·  "
            f"{ss['total_fissioned']} fissions",
            color="#94a3b8", ha="center", fontsize=9)

    fig.tight_layout(pad=0.5)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def draw_energy_breakdown(assessment: Dict) -> None:
    """
    Three full-width stacked panels:
    1 — Pie chart: where the ~200 MeV per fission event goes
    2 — Bar chart: per-channel energy with cumulative total
    3 — Timeline: cumulative energy released in each channel as simulation runs
    """
    ss = sim_state()
    total_fissioned = ss["total_fissioned"] if ss else 0
    q_total = assessment.get("q_value") or 170.0

    # ── Energy channel data ───────────────────────────────────────────────────
    # Standard fission energy breakdown (MeV per fission, approximate)
    # Values scale with Q; we use fixed fractions derived from U-235 thermal fission
    frac_fragment_ke = 0.840   # ~168 MeV — heats coolant
    frac_prompt_gamma = 0.035  # ~7 MeV  — prompt γ from excited fragments
    frac_prompt_neutron = 0.025 # ~5 MeV — kinetic energy of prompt neutrons
    frac_beta_decay = 0.040    # ~8 MeV  — β decay of fission products (decay heat)
    frac_neutrino = 0.060      # ~12 MeV — lost forever (antineutrinos)

    channels = [
        ("Fragment KE",       frac_fragment_ke,    "#fb923c",
         "Kinetic energy of fission fragments.\nHeats the reactor coolant directly."),
        ("Beta decay heat",   frac_beta_decay,     "#f472b6",
         "β decay of radioactive fission products.\nContinues for days after shutdown\n(decay heat — why Fukushima needed cooling)."),
        ("Prompt γ rays",     frac_prompt_gamma,   "#facc15",
         "Gamma photons emitted within\n~10⁻¹⁴ s of fission. Heats shielding."),
        ("Neutron KE",        frac_prompt_neutron, "#4ade80",
         "Kinetic energy carried by\nprompt fission neutrons."),
        ("Antineutrinos",     frac_neutrino,       "#94a3b8",
         "Energy carried off by antineutrinos.\nEscapes reactor completely — lost.\nLimits theoretical efficiency."),
    ]

    mev_per_fission = [q_total * f for _, f, _, _ in channels]
    labels   = [c[0] for c in channels]
    fracs    = [c[1] for c in channels]
    colors   = [c[2] for c in channels]
    notes    = [c[3] for c in channels]

    # ── Panel 1: Pie chart — full width, generous height ──────────────────────
    fig1, ax1 = plt.subplots(figsize=(14, 7))
    ax1.set_facecolor("#060d1a")
    fig1.patch.set_facecolor("#060d1a")

    wedge_props = dict(width=0.52, edgecolor="#060d1a", linewidth=2.5)
    wedges, texts, autotexts = ax1.pie(
        fracs,
        labels=None,
        colors=colors,
        autopct=lambda p: f"{p:.1f}%\n({q_total * p / 100:.1f} MeV)",
        pctdistance=0.72,
        startangle=90,
        wedgeprops=wedge_props,
        textprops={"color": "white", "fontsize": 10},
    )
    for at in autotexts:
        at.set_fontsize(9.5)
        at.set_fontweight("bold")

    # Custom legend with notes
    legend_labels = [f"{lbl}  ({mev:.1f} MeV)\n{note}"
                     for lbl, mev, note in zip(labels, mev_per_fission, notes)]
    ax1.legend(wedges, legend_labels,
               loc="center left", bbox_to_anchor=(1.02, 0.5),
               facecolor="#0f172a", edgecolor="#374151", labelcolor="white",
               fontsize=9.5, framealpha=0.95,
               title="Energy channels", title_fontsize=10)

    ax1.set_title(
        f"Energy per fission event — {assessment['isotope']}  (Q ≈ {q_total:.0f} MeV total)",
        color="#f8fafc", fontsize=12, fontweight="bold", pad=14,
    )
    # Central label
    ax1.text(0, 0, f"~{q_total:.0f}\nMeV\ntotal",
             ha="center", va="center", color="white",
             fontsize=12, fontweight="bold")

    fig1.tight_layout(pad=1.4)
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    # ── Panel 2: Horizontal bar chart — full width ────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(14, 4.2))
    style_ax(ax2, "Energy per channel per fission event", "Energy (MeV)", "")

    y_pos = np.arange(len(channels))
    mev_vals = np.array(mev_per_fission)
    bars = ax2.barh(y_pos, mev_vals, height=0.62, color=colors, alpha=0.88,
                    edgecolor="#1e293b", linewidth=0.8)

    for i, (bar, val) in enumerate(zip(bars, mev_vals)):
        ax2.text(val + 0.8, i, f"{val:.1f} MeV  ({fracs[i]*100:.1f}%)",
                 va="center", color="white", fontsize=10)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=10, color="#cbd5e1")
    ax2.set_xlim(0, max(mev_vals) * 1.28)
    ax2.axvline(mev_vals[0], color="#fb923c", linewidth=1.2,
                linestyle=":", alpha=0.5)  # fragment KE reference

    # Recoverable vs lost annotation
    recoverable = sum(mev_per_fission[:4])   # all except neutrinos
    ax2.text(0.98, 0.06,
             f"Recoverable: {recoverable:.1f} MeV  ({recoverable/q_total*100:.0f}%)\n"
             f"Lost to neutrinos: {mev_per_fission[4]:.1f} MeV  ({fracs[4]*100:.0f}%)",
             transform=ax2.transAxes, color="#94a3b8", fontsize=9.5,
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#111827", alpha=0.85))

    fig2.tight_layout(pad=1.2)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    # ── Panel 3: Cumulative energy timeline — full width ──────────────────────
    if ss is not None and len(ss["history_time"]) > 3:
        t_arr = np.array(ss["history_time"])
        fis_arr = np.array(ss["history_fissioned"], dtype=float)

        fig3, ax3 = plt.subplots(figsize=(14, 4.2))
        style_ax(ax3,
                 "Cumulative energy released by channel as simulation runs",
                 "Simulation time (s)", "Cumulative energy (MeV)")

        cum_total = fis_arr * q_total
        bottom = np.zeros_like(fis_arr)
        for lbl, frac, col, _ in channels:
            channel_energy = fis_arr * q_total * frac
            ax3.fill_between(t_arr, bottom, bottom + channel_energy,
                             alpha=0.75, color=col, label=lbl)
            bottom += channel_energy

        ax3.plot(t_arr, cum_total, color="white", linewidth=2.2,
                 linestyle="--", label="Total", alpha=0.85)
        ax3.set_ylim(bottom=0)
        ax3.legend(facecolor="#111827", edgecolor="#374151",
                   labelcolor="white", fontsize=9.5,
                   loc="upper left", ncol=2)

        if total_fissioned > 0:
            ax3.text(0.98, 0.97,
                     f"Total fissions: {total_fissioned}\n"
                     f"Total energy: {total_fissioned * q_total:.0f} MeV\n"
                     f"≈ {total_fissioned * q_total * 1.6e-13 * 1e9:.2f} nJ",
                     transform=ax3.transAxes, color="#fbbf24",
                     fontsize=10, ha="right", va="top",
                     bbox=dict(boxstyle="round,pad=0.4",
                               facecolor="#111827", alpha=0.85))

        fig3.tight_layout(pad=1.2)
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)


def draw_fragment_distribution(assessment: Dict) -> None:
    """
    Full-width panel showing the fission fragment mass yield distribution Y(A).
    Double-humped bar chart coloured by fragment region, with cumulative yield
    overlay, symmetric valley annotation, and peak element labels.
    """
    z, a = assessment["z"], assessment["a"]
    a_vals, yield_pct = build_fragment_yield_distribution(a, z)
    labels = get_fragment_element_labels(a_vals, z, a)

    a_compound = a + 1
    nu = 2
    a_total_frags = a_compound - nu
    a_sym = a_total_frags / 2.0
    a_heavy_center = round(0.590 * a_compound + 0.5 * (z - 92) * 0.3)
    a_light_center = a_total_frags - a_heavy_center
    valley_lo = a_light_center + 8
    valley_hi = a_heavy_center - 8

    fig, ax = plt.subplots(figsize=(14, 4.8))
    ax2 = ax.twinx()

    bar_colors = []
    for av in a_vals:
        if av < valley_lo:
            bar_colors.append("#38bdf8")
        elif av > valley_hi:
            bar_colors.append("#fb923c")
        else:
            bar_colors.append("#475569")

    ax.bar(a_vals, yield_pct, width=0.85, color=bar_colors, alpha=0.85, zorder=3)

    cumulative = np.cumsum(yield_pct)
    ax2.plot(a_vals, cumulative, color="#a78bfa", linewidth=1.8,
             linestyle="--", alpha=0.75, label="Cumulative yield (%)")
    ax2.set_ylabel("Cumulative yield (%)", color="#a78bfa", fontsize=9)
    ax2.tick_params(axis="y", colors="#a78bfa", labelsize=8)
    ax2.set_ylim(0, cumulative[-1] * 1.15)

    ax.axvspan(valley_lo, valley_hi, alpha=0.08, color="#94a3b8",
               label="Symmetric fission valley")
    ax.text((valley_lo + valley_hi) / 2, max(yield_pct) * 0.55,
            "Symmetric\nfission\nvalley\n(suppressed)",
            color="#94a3b8", fontsize=7.5, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", alpha=0.8))

    for i, lbl in enumerate(labels):
        if lbl:
            ax.text(a_vals[i], yield_pct[i] + max(yield_pct) * 0.03,
                    lbl, color="white", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#1e293b", alpha=0.85))

    if z == 92 and a == 235:
        for exp_a, exp_lbl, exp_col in [
            (95, "Kr-95\n(exp. light peak)", "#7dd3fc"),
            (139, "Ba-139\n(exp. heavy peak)", "#fde68a"),
        ]:
            ax.axvline(exp_a, linestyle=":", linewidth=1.5, color=exp_col, alpha=0.8)
            ax.text(exp_a + 0.5, max(yield_pct) * 0.92, exp_lbl,
                    color=exp_col, fontsize=7.5, va="top")

    legend_patches = [
        mpatches.Patch(color="#38bdf8", alpha=0.85, label="Light fragment group"),
        mpatches.Patch(color="#fb923c", alpha=0.85, label="Heavy fragment group"),
        mpatches.Patch(color="#475569", alpha=0.85, label="Symmetric valley"),
    ]
    ax.legend(handles=legend_patches, facecolor="#111827",
              edgecolor="#374151", labelcolor="white", fontsize=8, loc="upper left")

    style_ax(ax,
             f"Fission fragment mass yield distribution — {sym(z)}-{a}  "
             f"(compound nucleus {sym(z)}-{a_compound})",
             "Fragment mass number A", "Yield (%)")
    ax.set_xlim(a_vals[0] - 1, a_vals[-1] + 1)
    ax.set_ylim(bottom=0, top=max(yield_pct) * 1.22)

    ax.text(0.99, 0.97,
            f"Light peak: A ≈ {a_light_center}   ·   Heavy peak: A ≈ {a_heavy_center}\n"
            f"Valley: A ≈ {int(a_sym)}   ·   Prompt neutrons emitted: ν = {nu}\n"
            "Asymmetric split preferred — Coulomb + shell effects",
            transform=ax.transAxes, color="#cbd5e1", fontsize=8,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#111827", alpha=0.85))

    fig.tight_layout(pad=1.1)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def draw_moderator_panel(assessment: Dict) -> None:
    """
    Two full-width stacked plots:
    1 — σ_f vs neutron energy for U-235 and U-238 (log-log, schematic)
    2 — thermalisation progress histogram of current neutron population
    """
    ss = sim_state()
    moderator_name = ss.get("moderator", "None (bare core)") if ss else "None (bare core)"
    mod = MODERATOR_PRESETS.get(moderator_name, MODERATOR_PRESETS["None (bare core)"])

    # ── Plot 1: σ_f vs energy — full width ───────────────────────────────────
    e_vals = np.logspace(-3, 7, 800)

    def u235_sigma(e):
        sig = np.zeros_like(e)
        mask_th = e < 1.0
        sig[mask_th] = 580.0 / np.sqrt(e[mask_th] / 0.025)
        mask_ep = (e >= 1.0) & (e < 1e4)
        sig[mask_ep] = 15.0 + 50.0 * np.exp(-((np.log10(e[mask_ep]) - 1.2) ** 2) / 0.3)
        mask_f = e >= 1e4
        sig[mask_f] = 1.2 + 0.3 * np.exp(-e[mask_f] / 2e6)
        return sig

    def u238_sigma(e):
        sig = np.zeros_like(e)
        mask_th = e < 1e5
        sig[mask_th] = 0.00003
        mask_f = e >= 1e6
        sig[mask_f] = 0.55 * (1.0 - np.exp(-(e[mask_f] - 1e6) / 1e6))
        return sig

    s235 = u235_sigma(e_vals)
    s238 = u238_sigma(e_vals)

    fig1, ax1 = plt.subplots(figsize=(14, 5.5))
    style_ax(ax1, "Fission cross-section σ_f vs neutron energy  (schematic)",
             "Neutron energy (eV)", "σ_f (barn)")
    ax1.loglog(e_vals, s235, color="#fb923c", linewidth=2.8, label="U-235  (fissile)")
    ax1.loglog(e_vals, s238, color="#60a5fa", linewidth=2.4, label="U-238  (fissionable)")

    ax1.axvspan(1e-3, 1.0,  alpha=0.09, color="#38bdf8")
    ax1.axvspan(1.0,  1e3,  alpha=0.07, color="#f59e0b")
    ax1.axvspan(1e3,  1e7,  alpha=0.06, color="#ef4444")

    ax1.text(0.018,  600, "Thermal\nregion",    color="#38bdf8", fontsize=9, ha="center")
    ax1.text(35,     600, "Epithermal\nregion", color="#f59e0b", fontsize=9, ha="center")
    ax1.text(3e5,    600, "Fast\nregion",       color="#ef4444", fontsize=9, ha="center")

    if mod["slowing_rate"] > 0:
        op_e = 0.025 * (1.0 + 5.0 * (1.0 - mod["slowing_rate"]))
        ax1.axvline(op_e, color=mod["color"], linewidth=2.2, linestyle="--",
                    label=f"{moderator_name} — operating point")
        ax1.text(op_e * 1.6, 8.0, f"← {moderator_name.split('(')[0].strip()}",
                 color=mod["color"], fontsize=9)

    ax1.set_xlim(1e-3, 1e7)
    ax1.set_ylim(1e-5, 2e3)
    ax1.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white",
               fontsize=10, loc="lower left")
    fig1.tight_layout(pad=1.3)
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    # ── Plot 2: thermalisation histogram — full width ─────────────────────────
    fig2, ax2 = plt.subplots(figsize=(14, 4.5))
    style_ax(ax2, "Current neutron population — thermalisation state",
             "Thermalisation progress  (0 = fast  →  1 = fully thermal)", "Neutron count")

    if ss is not None and len(ss["neutron_particles"]) > 0:
        progresses = [n["thermalisation_progress"] for n in ss["neutron_particles"]]
        bins = np.linspace(0, 1, 20)
        counts, edges = np.histogram(progresses, bins=bins)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        bar_cols = ["#ef4444" if bc < 0.35 else "#f59e0b" if bc < 0.75 else "#38bdf8"
                    for bc in bin_centers]
        ax2.bar(bin_centers, counts, width=edges[1] - edges[0] - 0.01,
                color=bar_cols, alpha=0.88, edgecolor="#1e293b", linewidth=0.6)
        ax2.axvline(0.35, color="#f59e0b", linewidth=1.8, linestyle=":")
        ax2.axvline(0.75, color="#38bdf8", linewidth=1.8, linestyle=":")
        ymax = max(counts) if max(counts) > 0 else 1
        ax2.text(0.175, ymax * 0.92, "Fast", color="#ef4444", fontsize=11, ha="center", fontweight="bold")
        ax2.text(0.55,  ymax * 0.92, "Epithermal", color="#f59e0b", fontsize=11, ha="center", fontweight="bold")
        ax2.text(0.875, ymax * 0.92, "Thermal", color="#38bdf8", fontsize=11, ha="center", fontweight="bold")
        tf = np.mean([p >= 0.75 for p in progresses])
        ax2.text(0.98, 0.97,
                 f"Thermal fraction: {tf:.0%}\nModerator: {moderator_name}",
                 transform=ax2.transAxes, color=mod["color"], fontsize=10,
                 ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#111827", alpha=0.85))
    else:
        ax2.text(0.5, 0.5, "No neutrons in flight — press ▶ Play to start",
                 transform=ax2.transAxes, color="#94a3b8", fontsize=12,
                 ha="center", va="center")

    fig2.tight_layout(pad=1.3)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


def draw_population_graph(assessment: Dict) -> None:
    ss = sim_state()
    if ss is None or len(ss["history_time"]) < 3:
        return

    t = np.array(ss["history_time"])
    intact = np.array(ss["history_intact"])
    fissioned = np.array(ss["history_fissioned"])
    neutrons = np.array(ss["history_neutrons"])
    n0 = ss["n0"]

    # ── Panel 1: nucleus population — full-width ──────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(14, 4.5))
    style_ax(ax1, "Nucleus population over time", "Time (s)", "Count")
    ax1.plot(t, intact,   color="#fb923c", linewidth=2.5, label="Intact (fissile)")
    ax1.plot(t, fissioned, color="#4ade80", linewidth=2.5, label="Fissioned (products)")
    ax1.axhline(n0 / 2, linestyle=":", linewidth=1.4, color="#6b7280", alpha=0.7)
    ax1.text(t[-1] * 0.02, n0 / 2 + n0 * 0.02, "N₀ / 2", color="#9ca3af", fontsize=9)
    ax1.fill_between(t, intact,    alpha=0.12, color="#fb923c")
    ax1.fill_between(t, fissioned, alpha=0.10, color="#4ade80")
    ax1.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white", fontsize=10)
    ax1.set_ylim(bottom=0)

    cat = assessment["category"]
    if cat == "fissile":
        keff = st.session_state[sk("k_eff")]
        subtitle = (f"k_eff = {keff:.2f} — "
                    + ("SUPER-CRITICAL: exponential growth ↑" if keff > 1.01
                       else "CRITICAL: steady state →" if keff > 0.99
                       else "SUB-CRITICAL: reaction dying out ↓"))
        col = "#ef4444" if keff > 1.01 else "#22c55e" if keff > 0.99 else "#f59e0b"
        ax1.text(0.98, 0.97, subtitle, transform=ax1.transAxes, color=col,
                 fontsize=10, ha="right", va="top",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#111827", alpha=0.85))

    fig1.tight_layout(pad=1.2)
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    # ── Panel 2: free neutron count — full-width ──────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(14, 3.8))
    style_ax(ax2, "Free neutron count — chain reaction indicator", "Time (s)", "Neutron count")
    ax2.fill_between(t, neutrons, alpha=0.25, color="#7dd3fc")
    ax2.plot(t, neutrons, color="#7dd3fc", linewidth=2.5, label="Free neutrons")
    ax2.set_ylim(bottom=0)
    ax2.legend(facecolor="#111827", edgecolor="#374151", labelcolor="white", fontsize=10)
    ax2.text(0.98, 0.97,
             "Rising = chain growing · Flat = steady · Falling = dying out",
             transform=ax2.transAxes, color="#94a3b8", fontsize=9,
             ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", alpha=0.75))
    fig2.tight_layout(pad=1.2)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


# ── Controls and UI sections ──────────────────────────────────────────────────
def render_element_selector() -> Tuple[int, int]:
    """Sidebar: element Z selector + isotope A selector."""
    with st.sidebar:
        st.header("☢ Fission Reactor")
        st.caption("Select any element and isotope.")

        z = st.slider("Proton number Z (element)", 1, 103, key=sk("selected_z"))

        element_sym = sym(z)
        element_name = name(z)
        st.markdown(f"**{element_name}** ({element_sym}, Z = {z})")

        # Suggest mass number range around stability line
        a_stable = max(z, int(round(z * (2.0 + 0.015 * (2 * z) ** (2 / 3)))))
        a_min, a_max = max(z, a_stable - 30), min(260, a_stable + 40)

        # Override with known isotopes for well-known elements
        known_a = {
            92: [233, 234, 235, 236, 238],
            94: [238, 239, 240, 241, 242],
            90: [230, 232],
            88: [226],
            86: [222],
            84: [210],
            82: [204, 206, 207, 208],
            56: [134, 135, 136, 137, 138],
            36: [82, 83, 84, 85, 86],
        }
        if z in known_a:
            a_options = known_a[z]
            a_default = a_options[0] if st.session_state[sk("selected_isotope_a")] not in a_options else st.session_state[sk("selected_isotope_a")]
            a = st.selectbox(f"Isotope of {element_sym}", a_options,
                             index=a_options.index(a_default), key=sk("isotope_select_known"))
            st.session_state[sk("selected_isotope_a")] = a
        else:
            st.session_state[sk("selected_isotope_a")] = min(a_max, max(a_min, st.session_state[sk("selected_isotope_a")]))
            a = st.slider(f"Mass number A ({element_sym})", a_min, a_max, key=sk("selected_isotope_a"))

        st.markdown("---")
        st.markdown(f"**Isotope:** {element_sym}-{a}")
        st.markdown(f"**Fissility x = Z²/A:** `{fissility(z, a):.3f}`")
        st.markdown(f"**BE/A:** `{semf_bea(a, z):.3f} MeV`")

        st.markdown("---")
        if st.button("⚛ Launch Fission Reactor", key=sk("launch_btn"),
                     use_container_width=True, type="primary"):
            assessment = assess_fission(z, a)
            st.session_state[sk("assessment")] = assessment
            st.session_state[sk("reactor_triggered")] = True
            # Reset sim state
            n_nuclei = 120
            if assessment["category"] in ("fissile", "fissionable", "possible"):
                st.session_state[sk("sim_state")] = _default_sim_state(n_nuclei, assessment)
            st.session_state[sk("sim_running")] = False

        if st.session_state.get(sk("reactor_triggered")):
            assessment = st.session_state.get(sk("assessment"))
            if assessment and assessment["category"] == "fissile":
                st.markdown("---")
                st.subheader("Reactor controls")

                # Moderator selector
                mod_choice = st.selectbox(
                    "Moderator",
                    list(MODERATOR_PRESETS.keys()),
                    key=sk("moderator"),
                    help="Controls how fast neutrons are slowed to thermal energies",
                )
                mod_info = MODERATOR_PRESETS[mod_choice]
                st.caption(mod_info["description"])

                st.slider("k_eff (multiplication factor)", 0.50, 1.50, 0.95, 0.01,
                          key=sk("k_eff"),
                          help="< 1: sub-critical  |  = 1: critical  |  > 1: super-critical")

                c1, c2 = st.columns(2)
                if c1.button("▶ Play", use_container_width=True, key=sk("play")):
                    st.session_state[sk("sim_running")] = True
                if c2.button("⏸ Pause", use_container_width=True, key=sk("pause")):
                    st.session_state[sk("sim_running")] = False

                if st.button("↺ Reset reactor", use_container_width=True, key=sk("reset")):
                    n_nuclei = 120
                    st.session_state[sk("sim_state")] = _default_sim_state(n_nuclei, assessment)
                    st.session_state[sk("sim_running")] = False

    return z, st.session_state[sk("selected_isotope_a")]


# ── Main render ───────────────────────────────────────────────────────────────
def render_assessment(assessment: Dict) -> None:
    """Show the gate results for the current assessment."""
    gate = assessment["gate"]
    cat = assessment["category"]

    st.markdown("### ⚛ Physics gates")
    # Always show gate 1 result
    g1_pass = assessment["a"] >= 90
    st.markdown(
        f"{'✅' if g1_pass else '❌'} **Gate 1 — Mass number:**  A = {assessment['a']}  "
        f"{'≥ 90 ✓' if g1_pass else '< 90  — too light for fission'}"
    )
    if gate == "light":
        render_gate_1_fail(assessment)
        return

    # Gate 2
    x = assessment["fissility"]
    g2_pass = x >= 33
    st.markdown(
        f"{'✅' if g2_pass else '❌'} **Gate 2 — Fissility (Z²/A):**  x = {x:.3f}  "
        f"{'≥ 33 ✓' if g2_pass else '< 33  — Coulomb repulsion insufficient'}"
    )
    if gate == "fissility":
        render_gate_2_fail(assessment)
        return

    # Gate 3
    q = assessment["q_value"]
    g3_pass = q is not None and q >= 0
    sf = assessment["sym_fragments"] or ("?", "?")
    st.markdown(
        f"{'✅' if g3_pass else '❌'} **Gate 3 — Q-value:**  Q = {q:.1f} MeV  "
        f"{'> 0 — energy released ✓' if g3_pass else '< 0 — energy required'}"
    )
    st.markdown(f"   Most probable fragments: **{sf[0]}** + **{sf[1]}** + 2n")
    if gate == "qvalue":
        render_gate_3_fail(assessment)
        return

    # Gate 4
    g4_pass = cat in ("fissile",)
    g4_label = {
        "fissile": "✅ Fissile — sustains thermal chain reaction",
        "fissionable": "⚠️  Fissionable — fast neutrons only, no thermal chain",
        "possible": "⚠️  Energetically possible — no chain reaction expected",
    }.get(cat, "❌ Unknown")
    st.markdown(f"**Gate 4 — Neutron economy:** {g4_label}")

    # Final verdict
    st.markdown("---")
    if cat == "fissile":
        render_fissile_pass(assessment)
        _draw_bea_curve_with_marker(assessment["z"], assessment["a"], "fissile — launch reactor above")
        st.markdown("#### 📊 Fragment mass yield distribution")
        fis_card(
            "Why the double hump?",
            "Fission fragments are not split evenly. Quantum shell effects favour fragments near "
            "closed neutron shells (N = 50 and N = 82), producing a characteristic double-peaked "
            "yield distribution. The symmetric split (equal halves) is strongly suppressed. "
            "Light peak ≈ Kr/Rb region · Heavy peak ≈ Ba/Cs region for actinide fission.",
        )
        draw_fragment_distribution(assessment)
    elif cat == "fissionable":
        render_fissionable_warning(assessment)
        draw_single_fission_event(assessment)
        st.markdown("#### 📊 Fragment mass yield distribution")
        fis_card(
            "Fragment distribution for fast-neutron fission",
            "Even though this isotope requires fast neutrons, the fragment yield distribution "
            "still shows the characteristic double hump — the shell-effect suppression of "
            "symmetric fission is a general property of heavy nuclei.",
        )
        draw_fragment_distribution(assessment)
    else:
        render_possible_note(assessment)
        draw_single_fission_event(assessment)


@st.fragment(run_every="120ms")
def render_live_reactor(assessment: Dict) -> None:
    """Live chain reaction panel — only rendered for fissile/fissionable."""
    cat = assessment["category"]
    if cat not in ("fissile", "fissionable", "possible"):
        return

    ss = sim_state()
    if ss is None:
        return

    running = st.session_state.get(sk("sim_running"), False)
    if running:
        k_eff = st.session_state.get(sk("k_eff"), 0.95) if cat == "fissile" else 1.0
        advance_sim(0.12, k_eff)

    st.markdown("### 🔬 Live reactor simulation")

    # ── Metrics row ───────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Intact nuclei", int(np.sum(ss["alive"])))
    m2.metric("Total fissions", ss["total_fissioned"])
    m3.metric("Energy released", f"{ss['total_energy_mev']:.0f} MeV")
    m4.metric("Free neutrons", len(ss["neutron_particles"]))

    # ── Chain scene — full width, tall ───────────────────────────────────────
    st.markdown("#### ⚛ Reaction scene")
    fis_card(
        "Live chain reaction view",
        "Orange dots = intact fissile nuclei · Ghost circles = fissioned sites · "
        "Coloured trails = in-flight neutrons (red=fast, amber=epithermal, blue=thermal) · "
        "Green/pink = fission fragment pairs flying apart.",
    )
    draw_chain_scene(assessment)

    # ── Population graph — full width ─────────────────────────────────────────
    st.markdown("#### 📈 Population & neutron history")
    fis_card(
        "Nucleus population over time",
        "Left graph: intact vs fissioned nuclei. "
        "Right graph: free neutron count — the chain reaction indicator. "
        "Rising neutrons = super-critical; flat = critical; falling = sub-critical.",
    )
    draw_population_graph(assessment)

    # ── Moderator panel — full width, two rows ────────────────────────────────
    st.markdown("---")
    st.markdown("#### 🌡️ Neutron energy spectrum & moderator physics")
    moderator_name = ss.get("moderator", "None (bare core)")
    mod = MODERATOR_PRESETS.get(moderator_name, MODERATOR_PRESETS["None (bare core)"])
    fis_card(
        f"Moderator: {moderator_name}",
        mod["description"] + "<br><br>"
        "<strong>Trail colours:</strong> "
        "<span style='color:#ef4444'>■ Red = fast neutron</span> · "
        "<span style='color:#f59e0b'>■ Yellow = epithermal</span> · "
        "<span style='color:#38bdf8'>■ Blue = thermal</span>. "
        "Watch neutrons born red from fission gradually shift to blue as the moderator slows them. "
        "Thermal neutrons fission U-235 up to 580× more effectively than fast ones.",
    )
    draw_moderator_panel(assessment)

    # ── Energy breakdown — Step 3 ─────────────────────────────────────────────
    if ss["total_fissioned"] > 0:
        st.markdown("---")
        st.markdown("#### ⚡ Energy breakdown")
        fis_card(
            "Where does the 200 MeV go?",
            "Each fission event releases ~200 MeV distributed across five channels. "
            "The fragment kinetic energy (~168 MeV) is what heats the reactor coolant. "
            "Neutrinos (~12 MeV) escape the reactor entirely — that energy is permanently lost. "
            "Beta decay and gamma rays from fission products continue releasing energy "
            "for days after shutdown — this is decay heat, the reason Fukushima needed cooling "
            "even after the chain reaction stopped.",
        )
        draw_energy_breakdown(assessment)

    # ── Fragment distribution — full width ────────────────────────────────────
    if ss["total_fissioned"] > 0:
        st.markdown("---")
        st.markdown("#### 📊 Fragment yield distribution")
        fis_card(
            "Predicted fragment mass distribution",
            f"Based on SEMF + shell-model heuristics for {assessment['isotope']}. "
            f"Light peak ≈ A {int(round(0.41 * (assessment['a'] - 1)))} region · "
            f"Heavy peak ≈ A {int(round(0.59 * assessment['a']))} region. "
            "The valley at symmetric split (A/2) reflects quantum shell suppression.",
        )
        draw_fragment_distribution(assessment)


# ── Entry point ───────────────────────────────────────────────────────────────
def run() -> None:
    inject_style()
    st.title("☢ Nuclear Fission Reactor")
    st.caption(
        "Choose any element from the periodic table, select an isotope, and put it in the reactor. "
        "Four sequential physics gates determine whether fission is possible — "
        "and if so, how the chain reaction behaves."
    )

    init_state()
    z, a = render_element_selector()

    draw_periodic_table(z, st.session_state.get(sk("assessment")))

    assessment = st.session_state.get(sk("assessment"))
    if not st.session_state.get(sk("reactor_triggered")) or assessment is None:
        st.info(
            "👈 Select an element and isotope in the sidebar, "
            "then press **Launch Fission Reactor** to begin."
        )
        return

    render_assessment(assessment)

    cat = assessment["category"]
    if cat in ("fissile", "fissionable", "possible"):
        render_live_reactor(assessment)


if __name__ == "__main__":
    run()