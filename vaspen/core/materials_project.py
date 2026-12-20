"""Materials Project queries and strict, data-only structure decoding.

The public OPTIMADE and optional authenticated summary services have
different fields. No request contains a file, path, project or user ID.
Network I/O is injected by the desktop layer and runs off the UI thread.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
import re
from urllib.parse import urlencode, quote

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

PUBLIC = "https://optimade.materialsproject.org/v1/structures"
SUMMARY = "https://api.materialsproject.org/materials/summary/"
DASHBOARD = "https://next-gen.materialsproject.org/dashboard"
MATERIAL_URL = "https://next-gen.materialsproject.org/materials/"
PAGE_SIZE = 25
MAX_SITES = 4096
MAX_BYTES = 8 * 1024 * 1024
_ID = re.compile(r"mp-[0-9]{1,12}")
_FORMULA = re.compile(r"[A-Z][a-zA-Z0-9().]{0,79}")
_FIELDS = ("material_id", "formula_pretty", "nsites", "structure", "symmetry",
           "band_gap", "is_gap_direct", "is_metal", "is_stable", "density",
           "formation_energy_per_atom", "energy_above_hull", "theoretical",
           "ordering", "last_updated")


class MPError(Exception):
    """Only public error codes are allowed to cross the UI boundary."""


@dataclass(frozen=True)
class Thermodynamics:
    method: str
    formation: float | None
    hull: float | None


@dataclass(frozen=True)
class Material:
    material_id: str
    formula: str
    atoms: Atoms = field(repr=False, compare=False)
    thermo: tuple[Thermodynamics, ...] = ()
    group_symbol: str = ""
    group_number: int | None = None
    band_gap: float | None = None
    direct: bool | None = None
    metal: bool | None = None
    stable: bool | None = None
    theoretical: bool | None = None
    magnetic_order: str = ""
    updated: str = ""


@dataclass(frozen=True)
class SearchPage:
    results: tuple[Material, ...]
    offset: int
    total: int | None
    more: bool
    skipped: int
    authenticated: bool
    version: str = ""


def valid_id(value: str) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def valid_key(value: str) -> bool:
    return bool(re.fullmatch(r"[a-zA-Z0-9]{32}", value))


def _formula(value: str) -> tuple[str, str]:
    """Reduced, alphabetical OPTIMADE formula and conventional MP formula."""
    if not _FORMULA.fullmatch(value) or value.count("(") > 6 or valid_key(value):
        raise MPError("query")
    # Composition drops zero-occupancy tokens. Reject them before they
    # can turn a mistyped query into a different material.
    if any(float(n) == 0 for n in re.findall(r"\d+(?:\.\d*)?|\.\d+", value)):
        raise MPError("query")
    depth = 0
    for char in value:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            raise MPError("query")
    if depth or "()" in value:
        raise MPError("query")
    try:
        from pymatgen.core import Composition

        comp = Composition(value, strict=True)
        counts = comp.get_el_amt_dict()
        if not counts or len(counts) > 16 or any(
                e not in atomic_numbers or not 0 < n <= 100000 for e, n in counts.items()):
            raise ValueError
        parts = {e: Fraction(str(n)).limit_denominator(10000) for e, n in counts.items()}
        scale = math.lcm(*(v.denominator for v in parts.values()))
        nums = {e: int(v * scale) for e, v in parts.items()}
        common = math.gcd(*nums.values())
        if not common or any(not 0 < n // common <= 100000 for n in nums.values()):
            raise ValueError
        reduced = "".join(e + (str(n // common) if n != common else "")
                          for e, n in sorted(nums.items()))
        pretty = Composition({e: n // common for e, n in nums.items()}).reduced_formula
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError):
        raise MPError("query") from None
    return reduced, pretty


def search_url(text: str, offset: int = 0, *, authenticated: bool = False) -> str:
    """Build a GET for a fixed HTTPS host. Never put credentials in a URL."""
    value = text.strip()
    if type(offset) is not int or not 0 <= offset <= 100000 or offset % PAGE_SIZE:
        raise MPError("query")
    identifier = value.lower()
    if valid_id(identifier):
        if not authenticated:
            return PUBLIC + "/" + identifier
        selector = {"material_ids": identifier}
    else:
        reduced, pretty = _formula(value)
        if not authenticated:
            params = {"filter": f'chemical_formula_reduced="{reduced}"',
                      "page_limit": PAGE_SIZE, "page_offset": offset, "sort": "nsites"}
            return PUBLIC + "?" + urlencode(params, quote_via=quote)
        selector = {"formula": pretty}
    return SUMMARY + "?" + urlencode({
        **selector, "deprecated": "false", "_fields": ",".join(_FIELDS),
        "_all_fields": "false", "_skip": offset, "_limit": PAGE_SIZE,
        "_sort_fields": "energy_above_hull,material_id",
    }, quote_via=quote)


def _number(value) -> float | None:
    if type(value) in (int, float) and abs(value) <= 1e12 and math.isfinite(value):
        return float(value)
    return None


def _flag(value) -> bool | None:
    return value if type(value) is bool else None


def _date(value) -> str:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value[:10]):
        return value[:10]
    return ""


def _group(symbol, number) -> tuple[str, int | None]:
    if (isinstance(symbol, str) and re.fullmatch(r"[a-zA-Z0-9 /_.+-]{1,32}", symbol)
            and type(number) is int and 1 <= number <= 230):
        return symbol, number
    return "", None


def _array(value, n: int) -> np.ndarray:
    if (not isinstance(value, list) or len(value) != n or any(
            not isinstance(row, list) or len(row) != 3 or
            any(_number(x) is None or abs(x) > 1e5 for x in row) for row in value)):
        raise ValueError
    return np.asarray(value, dtype=float)


def _crystal(symbols: list, lattice, coordinates, *, direct: bool) -> tuple[Atoms, str]:
    if (not 0 < len(symbols) <= MAX_SITES or
            any(not isinstance(el, str) or not atomic_numbers.get(el) for el in symbols)):
        raise ValueError
    cell = _array(lattice, 3)
    if not 1e-5 < abs(np.linalg.det(cell)) < 1e10 or np.linalg.cond(cell) > 1e6:
        raise ValueError
    pos = _array(coordinates, len(symbols))
    from pymatgen.core import Composition

    formula = Composition(Counter(symbols)).reduced_formula
    atoms = Atoms(symbols, cell=cell, pbc=True,
                  **({"scaled_positions": pos} if direct else {"positions": pos}))
    return atoms, formula


def _thermo(doc: dict, label: str) -> Thermodynamics | None:
    if not isinstance(doc, dict):
        return None
    formation, hull = (_number(doc.get(key)) for key in
                       ("formation_energy_per_atom", "energy_above_hull"))
    if formation is None and hull is None:
        return None
    return Thermodynamics(label, formation, hull)


def _public_record(row: dict) -> Material:
    mid = row["id"]
    if not valid_id(mid) or row.get("type") != "structures":
        raise ValueError
    attr = row["attributes"]
    sites = attr["species_at_sites"]
    if (not isinstance(sites, list) or len(sites) > MAX_SITES or
            attr.get("nsites", len(sites)) != len(sites) or
            attr.get("dimension_types", [1, 1, 1]) != [1, 1, 1]):
        raise ValueError
    species = {}
    for spec in attr.get("species") or ():
        if len(spec["chemical_symbols"]) != 1 or spec.get("concentration") != [1]:
            raise ValueError  # never silently flatten a disordered site
        species[spec["name"]] = spec["chemical_symbols"][0]
    atoms, formula = _crystal([species[s] if species else s for s in sites],
                              attr["lattice_vectors"], attr["cartesian_site_positions"],
                              direct=False)
    stability = attr.get("_mp_stability") or {}
    thermo = []
    for key, label in (("gga_gga+u_r2scan", "GGA/GGA+U/r²SCAN"),
                       ("gga_gga+u", "GGA/GGA+U"), ("r2scan", "r²SCAN")):
        data = _thermo(stability.get(key), label)
        if data is not None:
            thermo.append(data)
    sym, number = _group(attr.get("space_group_symbol_hermann_mauguin"),
                         attr.get("space_group_it_number"))
    return Material(mid, formula, atoms, tuple(thermo), sym, number,
                    updated=_date(attr.get("last_modified")))


def _summary_record(row: dict) -> Material:
    mid = row["material_id"]
    if not valid_id(mid):
        raise ValueError
    # Read only the numeric lattice / site fields, never dynamic MSON classes.
    structure = row["structure"]
    sites = structure["sites"]
    if (not isinstance(sites, list) or len(sites) > MAX_SITES or
            row.get("nsites", len(sites)) != len(sites)):
        raise ValueError
    symbols = []
    for site in sites:
        sp = site["species"]
        if len(sp) != 1 or sp[0].get("occu", 1) != 1:
            raise ValueError
        symbols.append(sp[0]["element"])
    atoms, formula = _crystal(symbols, structure["lattice"]["matrix"],
                              [s["abc"] for s in sites], direct=True)
    symmetry = row.get("symmetry") or {}
    sym, number = _group(symmetry.get("symbol"), symmetry.get("number"))
    thermo = _thermo(row, "MP Summary")
    order = row.get("ordering")
    return Material(
        mid, formula, atoms, (thermo,) if thermo else (), sym, number,
        band_gap=_number(row.get("band_gap")), direct=_flag(row.get("is_gap_direct")),
        metal=_flag(row.get("is_metal")), stable=_flag(row.get("is_stable")),
        theoretical=_flag(row.get("theoretical")),
        magnetic_order=order if order in ("FM", "AFM", "FiM", "NM") else "",
        updated=_date(row.get("last_updated")))


def decode_page(payload: bytes, query: str, offset: int = 0, *,
                authenticated: bool = False) -> SearchPage:
    """Decode one response page. A bad record cannot poison valid neighbors."""
    if len(payload) > MAX_BYTES:
        raise MPError("size")
    try:
        doc = json.loads(payload)
    except (ValueError, RecursionError):
        raise MPError("response") from None
    if not isinstance(doc, dict) or "data" not in doc:
        raise MPError("response")
    rows = doc["data"]
    by_id = valid_id(query.strip().lower())
    if isinstance(rows, dict) and by_id:
        rows = [rows]
    if not isinstance(rows, list) or len(rows) > PAGE_SIZE:
        raise MPError("response")
    results = []
    seen = set()
    for row in rows:
        try:
            material = _summary_record(row) if authenticated else _public_record(row)
            if by_id and material.material_id != query.strip().lower():
                raise ValueError
            if material.material_id in seen:
                raise ValueError
            results.append(material)
            seen.add(material.material_id)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError,
                ArithmeticError, np.linalg.LinAlgError):
            continue
    if rows and not results:
        raise MPError("structure")
    meta = doc.get("meta") or {}
    if not isinstance(meta, dict):
        raise MPError("response")
    total = meta.get("total_doc" if authenticated else "data_returned")
    if type(total) is not int or not 0 <= total <= 10000000:
        total = None
    more = (offset + len(rows) < total if total is not None else len(rows) == PAGE_SIZE)
    if not authenticated and type(meta.get("more_data_available")) is bool:
        more = meta["more_data_available"]
    if by_id:
        total, more = len(results), False
    # Never follow pagination URLs supplied by a server.
    return SearchPage(tuple(results), offset, total, bool(rows and more),
                      len(rows) - len(results), authenticated, _date(meta.get("db_version")))
