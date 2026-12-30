import os
import pytest

from imgsearch import metadata as m
from imgsearch.finder_tags import MemoryXattr


def test_restore_and_cleanup(tmp_path, monkeypatch):
    source = tmp_path / "photo.ARW"
    source.write_bytes(b"original")
    attrs = MemoryXattr()
    name = m.PREFIX + m.FIELDS[0]
    attrs.set(source, name, b"existing")
    attrs.read_only.add(source)
    calls = []

    def search(folder, target, tokens, present, timeout):
        calls.append((len(tokens), present))
        if present:
            for field, token in tokens.items():
                assert token in m.plistlib.loads(attrs.get(target, m.PREFIX + field))
        else:
            assert attrs.get(target, name) == b"existing"
            assert attrs.get(target, m.PREFIX + m.FIELDS[1]) is None
        return dict.fromkeys(tokens, "pass")

    monkeypatch.setattr(m, "wait_search", search)
    m.probe(source, 1, attrs)
    assert calls == [(n, p) for n in (1, 1, 2) for p in (True, False)]
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == b"original"


@pytest.mark.parametrize("hit,status", [("control", "fail"), ("target", "pass"), ("", "pending")])
def test_search(tmp_path, monkeypatch, hit, status):
    (tmp_path / "control").touch()
    data = os.fsencode(tmp_path / hit) + b"\0" if hit else b""
    monkeypatch.setattr(m.subprocess, "check_output", lambda *a, **kw: data)
    assert m.wait_search(tmp_path, tmp_path / "target", {"key": "token"}, True, 0) == {"key": status}


def test_existing_term_requires_target_even_if_control_matches(tmp_path, monkeypatch):
    target = tmp_path / "target"
    hits = [tmp_path / "control"]
    monkeypatch.setattr(m.subprocess, "check_output",
                        lambda *a, **kw: b"\0".join(map(os.fsencode, hits)))
    for expected in ("pending", "pass"):
        result = m.wait_search(tmp_path, target, {"key": "樱花"}, True, 0, exclusive=False)
        assert result["key"] == expected
        hits.append(target)


def test_persistence_only_reimports_disposable_copy(tmp_path, monkeypatch):
    source = tmp_path / "test.ARW"
    source.write_bytes(b"photo")
    imports = []

    def reimport(command, **kwargs):
        copy = m.Path(command[-1])
        assert copy.name == "renamed.ARW" and copy.read_bytes() == source.read_bytes()
        imports.append(copy)

    monkeypatch.setattr(m.subprocess, "run", reimport)
    monkeypatch.setattr(m, "wait_search", lambda folder, target, tokens, *a: dict.fromkeys(tokens, "pass"))
    result = m.probe(source, 1, MemoryXattr(), persistence=True)
    assert len(imports) == 1 and not imports[0].exists()
    assert result["+".join(m.FIELDS)]["reimport"] == dict.fromkeys(m.FIELDS, "pass")


def test_spotlight_volume_alias(tmp_path, monkeypatch):
    target = tmp_path / "sample.rw2"
    target.touch()
    alias = tmp_path / "other-path.rw2"
    alias.hardlink_to(target)
    monkeypatch.setattr(m.subprocess, "check_output", lambda *a, **kw: os.fsencode(alias))
    assert m.wait_search(tmp_path, target, {"key": "token"}, True, 0) == {"key": "pass"}
    assert m.wait_search(tmp_path, target, {"key": "token"}, False, 0) == {"key": "pending"}
