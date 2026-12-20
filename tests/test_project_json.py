"""Portability, failure recovery and validation for the existing JSON schema."""

import json

import pytest
from ase.build import bulk

from vaspen.core.file_io import FileIO
from vaspen.core.project import Project
from vaspen.core.project_json import write_json


def test_chinese_names_and_windows_paths_survive_reload(tmp_path):
    source = tmp_path / "硅.vasp"
    bulk("Si").write(source, format="vasp")
    project = Project.create(tmp_path / "demo", "半导体")
    project.add_structure(source)
    entry = project.add_run("测试一", "scf", {}, "硅", "test", "gui")
    manifest = project.root / "project.json"
    assert "半导体" in manifest.read_text("utf-8")
    data = json.loads(manifest.read_text("utf-8"))
    data["structures"][0]["file"] = "structures\\硅.vasp"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    reloaded = Project.load(project.root)
    assert reloaded.structure_path("硅").read_bytes() == source.read_bytes()
    assert reloaded.run_dir(entry["id"]).name == "001-测试一"
    assert reloaded.structures[0]["file"] == "structures/硅.vasp"


@pytest.mark.parametrize("name", ["project.json", "run.json"])
def test_failed_replace_preserves_prior_json(tmp_path, monkeypatch, name):
    target = tmp_path / name
    write_json(target, {"old": True})
    original = target.read_bytes()

    def fail(*_args):
        raise PermissionError("locked")

    monkeypatch.setattr("vaspen.core.project_json.os.replace", fail)
    with pytest.raises(PermissionError):
        write_json(target, {"new": False})
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("entry", [
    {"runs": "bad"}, {"structures": [{}]},
    {"runs": [{"id": "x", "dir": ".."}]},
    {"runs": [{"id": "x", "dir": ".. "}]},
    {"runs": [{"id": "x", "dir": "../other"}]},
    {"runs": [{"id": "x", "dir": "x", "status": "unknown"}]},
    {"structures": [{"id": "x", "file": "structures/../unrelated"}]},
    {"structures": [{"id": "x", "file": "/external"}]},
    {"runs": [{"id": "x", "dir": "one"}, {"id": "x", "dir": "two"}]},
    {"runs": [{"id": "x", "dir": "one"}, {"id": "y", "dir": "one"}]},
    {"schema": True},
])
def test_invalid_project_rejected_before_creating_directories(tmp_path, entry):
    manifest = tmp_path / "project.json"
    manifest.write_text(json.dumps({"schema": 1, **entry}), encoding="utf-8")
    with pytest.raises(ValueError):
        Project.load(tmp_path)
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "structures").exists()


def test_endpoint_copies_are_distinct_and_readable(tmp_path, si_bulk):
    project = Project.create(tmp_path / "demo", "Endpoints")
    occupied = project.root / "structures" / "poscar-2.vasp"
    occupied.write_bytes(b"keep")
    for index in range(2):
        path = tmp_path / str(index) / "POSCAR"
        path.parent.mkdir()
        atoms = si_bulk.copy()
        atoms.positions[1, 0] += index * .1
        atoms.write(path, format="vasp")
        project.register_structure_file(path)
    reopened = Project.load(project.root)
    initial, final = (reopened.structure_path(e["id"]) for e in reopened.structures)
    assert initial.name == "POSCAR" and final.suffix == ".vasp"
    assert occupied.read_bytes() == b"keep"
    assert (FileIO.read(final).positions[1, 0] -
            FileIO.read(initial).positions[1, 0]) == pytest.approx(.1)


def test_registration_failure_leaves_no_stale_structure(tmp_path, si_bulk, monkeypatch):
    source = tmp_path / "si.vasp"
    si_bulk.write(source, format="vasp")
    project = Project.create(tmp_path / "demo", "Test")
    with pytest.raises(ValueError):
        project.add_structure(source, metadata={"file": "../bad"})
    with pytest.raises(ValueError):
        project.add_structure(source, metadata={"value": float("nan")})

    def fail():
        raise PermissionError("locked")

    monkeypatch.setattr(project, "_write_manifest", fail)
    with pytest.raises(PermissionError):
        project.add_structure(source)
    assert not project.structures
    assert not Project.load(project.root).structures
    assert not list((project.root / "structures").iterdir())
    assert source.exists()
