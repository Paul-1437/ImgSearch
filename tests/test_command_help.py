import pytest

from imgsearch.cli import main


GROUPS = {
    "vision": "status check analyze benchmark index runs review search evaluate cache clear",
    "metadata": "inspect scan preview export apply verify undo selftest",
    "tags": "preview apply status undo selftest",
}


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_for_every_command(flag, capsys):
    def show(*command):
        with pytest.raises(SystemExit) as exit_info:
            main([*command, flag])
        assert exit_info.value.code == 0
        output = capsys.readouterr().out
        assert "usage: imgsearch" in output and "--help" in output
        return output

    root = show()
    for name in ("serve", "index", "clip-index", "undo", "search", "selftest"):
        assert name in root
        show(name)
    for group, names in GROUPS.items():
        summary = show(group)
        for name in names.split():
            assert f"{group} {name}" in root
            assert name in summary
            show(group, name)
