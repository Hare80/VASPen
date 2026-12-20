"""No network or personal account is needed for the MP contract tests."""

from __future__ import annotations

import json
import logging
from threading import Event
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from vaspen.core import materials_project as mp
from vaspen.core.structure_info import inspect_structure
from vaspen.ui import mp_network
from vaspen.utils.logger import _PrivateFormatter


def public_record(mid="mp-101"):
    # Synthetic two-atom cell, no database payload copied into source control.
    return {
        "id": mid,
        "type": "structures",
        "attributes": {
            "nsites": 2,
            "species_at_sites": ["Si", "Si"],
            "species": [{"name": "Si", "chemical_symbols": ["Si"], "concentration": [1.0]}],
            "cartesian_site_positions": [[0, 0, 0], [1.3, 1.3, 1.3]],
            "lattice_vectors": [[0, 2.6, 2.6], [2.6, 0, 2.6], [2.6, 2.6, 0]],
            "dimension_types": [1, 1, 1],
            "last_modified": "2025-04-05T13:12:11Z",
            "_mp_stability": {
                "gga_gga+u": {"formation_energy_per_atom": -.7, "energy_above_hull": .014},
                "r2scan": {"formation_energy_per_atom": -.6},
                "gga_gga+u_r2scan": {"energy_above_hull": 0, "formation_energy_per_atom": 0},
            },
        },
    }


def encode(rows, **meta):
    return json.dumps({"data": rows, "meta": meta}).encode()


def test_official_hosts_and_query_forms():
    assert mp.search_url(" MP-149 ") == mp.PUBLIC + "/mp-149"
    parts = urlsplit(mp.search_url("SiO2", mp.PAGE_SIZE))
    params = parse_qs(parts.query)
    assert parts.hostname == "optimade.materialsproject.org" and parts.scheme == "https"
    assert params["filter"] == ['chemical_formula_reduced="O2Si"']
    assert params["page_limit"] == params["page_offset"] == [str(mp.PAGE_SIZE)]
    assert params["sort"] == ["nsites"]
    url = urlsplit(mp.search_url("mp-149", authenticated=True))
    auth = parse_qs(url.query)
    assert url.hostname == "api.materialsproject.org"
    assert auth["material_ids"] == ["mp-149"]
    assert "structure" in auth["_fields"][0] and "band_gap" in auth["_fields"][0]
    assert "_limit" in auth and "_skip" in auth


@pytest.mark.parametrize(("text", "expected"), [
    ("Al4O6", "Al2O3"), ("LiFePO4", "FeLiO4P"), ("Ca(OH)2", "CaH2O2"),
    ("Fe0.5O0.75", "Fe2O3"), ("Si", "Si"),
])
def test_formula_normalization(text, expected):
    query = parse_qs(urlsplit(mp.search_url(text)).query)
    assert query["filter"] == [f'chemical_formula_reduced="{expected}"']


@pytest.mark.parametrize("text", [
    "", "x", "../mp-149", "mp-1/2", "mp-１２", "mp-1\n&other=1", "123",
    'Si" OR id="mp-1', "Si+", "Xx2O", "H-1O", "Fe()2", "Li((O)", "Li3#O",
    "Fe0H2", "NaCl,Cu", "Fe" * 80,
])
def test_invalid_inputs_do_not_contact_a_service(text, monkeypatch):
    monkeypatch.setattr(mp_network, "_fetch", lambda *_: pytest.fail("unexpected traffic"))
    with pytest.raises(mp.MPError, match="query"):
        mp_network.search(text, 0, "", Event())


def test_public_record_preserves_structure_method_and_real_zero():
    page = mp.decode_page(encode(public_record()), "mp-101")
    item, = page.results
    assert not page.more and page.total == 1 and not page.authenticated
    assert (item.material_id, item.formula, len(item.atoms)) == ("mp-101", "Si", 2)
    assert item.thermo[0] == mp.Thermodynamics("GGA/GGA+U/r²SCAN", 0.0, 0.0)
    assert item.thermo[1].formation == -.7 and item.thermo[2].hull is None
    assert item.band_gap is None and item.stable is None
    assert item.updated == "2025-04-05"
    assert np.allclose(item.atoms.positions[1], [1.3] * 3)
    info = inspect_structure(item.atoms)
    assert info.group and info.number and info.density > 0 and info.volume > 0


def test_summary_records_are_decoded_as_pure_data():
    source = public_record()["attributes"]
    site = {"species": [{"element": "Si", "occu": 1.0}]}
    doc = {
        "material_id": "mp-101", "formula_pretty": "<img src=x>",
        "symmetry": {"symbol": "Fd-3m", "number": 227},
        "band_gap": 1.25, "is_gap_direct": False,
        "is_metal": False, "is_stable": True, "energy_above_hull": 0.0,
        "formation_energy_per_atom": -.8, "theoretical": False, "ordering": "NM",
        "structure": {
            "@module": "untrusted", "@class": "do_not_load",
            "lattice": {"matrix": source["lattice_vectors"]},
            "sites": [{**site, "abc": [0, 0, 0]}, {**site, "abc": [.25] * 3}],
        },
    }
    page = mp.decode_page(encode([doc], total_doc=1), "Si", authenticated=True)
    item, = page.results
    assert item.formula == "Si"
    assert item.group_number == 227 and item.group_symbol == "Fd-3m"
    assert item.band_gap == 1.25 and item.direct is False
    assert item.metal is False and item.stable is True and item.magnetic_order == "NM"
    assert np.allclose(item.atoms.positions[1], [1.3] * 3)
    assert item.thermo[0] == mp.Thermodynamics("MP Summary", -.8, 0.0)


def test_paging_uses_match_count_not_provider_size():
    rows = [public_record(), public_record("mp-102"), public_record("../sample")]
    page = mp.decode_page(encode(rows, data_returned=142, data_available=99999,
                                 more_data_available=True), "Si")
    assert len(page.results) == 2 and page.total == 142 and page.more and page.skipped == 1


@pytest.mark.parametrize("change", [
    {"lattice_vectors": [[0, 0, 0]] * 3},
    {"cartesian_site_positions": [[0, 0, 0], [0, float("nan"), 1]]},
    {"species": [{"name": "Si", "chemical_symbols": ["Si"], "concentration": [.5]}]},
    {"species_at_sites": ["Si", "unknown"]}, {"nsites": 0},
    {"dimension_types": [1, 0, 1]}, {"lattice_vectors": [["a", 0, 0]] * 3},
])
def test_corrupt_structure_is_never_imported(change):
    row = public_record()
    row["attributes"].update(change)
    with pytest.raises(mp.MPError, match="structure"):
        mp.decode_page(encode(row), "mp-101")


def test_response_bounds_and_id_consistency():
    with pytest.raises(mp.MPError, match="response"):
        mp.decode_page(b"<html>not json</html>", "Si")
    with pytest.raises(mp.MPError, match="size"):
        mp.decode_page(b" " * (mp.MAX_BYTES + 1), "Si")
    with pytest.raises(mp.MPError, match="structure"):
        mp.decode_page(encode(public_record()), "mp-202")
    assert mp.decode_page(encode([]), "Si").results == ()


def test_credentials_never_in_url_and_no_auth_fallback(monkeypatch):
    key = "V" * 32
    calls = []

    def reject(url, supplied_key, cancel):
        calls.append(url)
        assert supplied_key == key and key not in url
        raise mp.MPError("auth")

    monkeypatch.setattr(mp_network, "_fetch", reject)
    with pytest.raises(mp.MPError, match="auth"):
        mp_network.search("Si", 0, key, Event())
    assert len(calls) == 1 and calls[0].startswith(mp.SUMMARY)
    with pytest.raises(mp.MPError):
        mp_network.search("Si", 0, "bad", Event())
    assert len(calls) == 1


def test_http_transport_rejects_alternate_hosts_and_cancelled_operations():
    with pytest.raises(mp.MPError, match="request"):
        mp_network._fetch(mp.PUBLIC + "/mp-101", "V" * 32, Event())
    with pytest.raises(mp.MPError, match="request"):
        mp_network._fetch("http://api.materialsproject.org/", "V" * 32, Event())
    stop = Event()
    stop.set()
    with pytest.raises(mp.MPError, match="cancel"):
        mp_network._fetch(mp.PUBLIC + "/mp-101", "", stop)


def test_log_formatter_masks_keys_in_messages_and_exceptions():
    key = "K" * 32
    log = logging.LogRecord("vaspen", logging.INFO, __file__, 1, "X-API-KEY: %s", (key,), None)
    assert key not in _PrivateFormatter().format(log)
    try:
        raise RuntimeError(key)
    except RuntimeError as exc:
        log.exc_info = (type(exc), exc, exc.__traceback__)
        assert key not in _PrivateFormatter().format(log)
