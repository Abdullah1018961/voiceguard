"""The installer, tested in temporary folders with small fake model files."""

import hashlib
import json
import zipfile

import pytest

import model_installer as mi


@pytest.fixture
def box(tmp_path):
    for name in ("downloads", "model", "backup"):
        (tmp_path / name).mkdir()
    (tmp_path / "model" / "voiceguard_model.keras").write_bytes(b"old network")
    (tmp_path / "model" / "config.json").write_text("{}")
    return tmp_path


def put_zip(box, files):
    path = box / "downloads" / "voiceguard_model.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def good_zip(box):
    return put_zip(box, {"voiceguard_model.keras": b"new network", "config.json": json.dumps({"labels": ["yes"]})})


def offer(box, answer):
    asked = []
    ok = mi.offer_new_model(box / "downloads", box / "model", box / "backup", lambda q: asked.append(q) or answer)
    return ok, len(asked), (box / "model" / "voiceguard_model.keras").read_bytes()


def test_nothing_to_install(box):
    assert offer(box, "x") == (False, 0, b"old network")


def test_right_hash_installs_and_backs_up_the_old_model(box):
    assert offer(box, good_zip(box).upper()) == (True, 1, b"new network")
    (backup,) = (box / "backup").iterdir()
    with zipfile.ZipFile(backup) as z:
        assert z.read("voiceguard_model.keras") == b"old network"


@pytest.mark.parametrize("answer", ["y", "yes", "0" * 64])
def test_anything_but_the_hash_does_not_install(box, answer):
    good_zip(box)
    assert offer(box, answer) == (False, 1, b"old network")


def test_enter_refuses_and_is_remembered(box):
    good_zip(box)
    assert offer(box, "") == (False, 1, b"old network")
    assert offer(box, "") == (False, 0, b"old network")


def test_installed_zip_is_not_offered_again(box):
    digest = good_zip(box)
    offer(box, digest)
    assert offer(box, digest)[:2] == (False, 0)


@pytest.mark.parametrize("files", [{"config.json": "{}"}, {"voiceguard_model.keras": b"x", "config.json": "not json"}])
def test_incomplete_or_damaged_zip_keeps_the_old_model(box, files):
    assert offer(box, put_zip(box, files)) == (False, 1, b"old network")
    assert not list((box / "backup").iterdir())
