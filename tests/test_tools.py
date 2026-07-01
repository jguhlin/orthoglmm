import argparse
import sys
import types

import pytest

from orthoglmm import tools


def test_tools_getattr_resolves_export_modules_and_caches(monkeypatch):
    fake_module = types.ModuleType("fake_tools_exports")
    fake_module.exported_command = object()
    monkeypatch.setitem(sys.modules, "fake_tools_exports", fake_module)
    monkeypatch.setattr(tools, "_EXPORT_MODULES", ("fake_tools_exports",))
    monkeypatch.delattr(tools, "exported_command", raising=False)

    value = tools.__getattr__("exported_command")

    assert value is fake_module.exported_command
    assert tools.exported_command is value


def test_tools_getattr_resolves_aliases_and_reports_missing(monkeypatch):
    fake_module = types.ModuleType("fake_tools_aliases")
    fake_module.real_name = "resolved"
    monkeypatch.setitem(sys.modules, "fake_tools_aliases", fake_module)
    monkeypatch.setattr(
        tools, "_EXPORT_ALIASES", {"legacy_name": ("fake_tools_aliases", "real_name")}
    )
    monkeypatch.setattr(tools, "_EXPORT_MODULES", ())
    monkeypatch.delattr(tools, "legacy_name", raising=False)

    assert tools.__getattr__("legacy_name") == "resolved"
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        tools.__getattr__("missing")


def test_cmd_doctor_delegates_with_command_finder(monkeypatch):
    calls = []
    fake_doctor = types.ModuleType("orthoglmm.tools_doctor")

    def fake_cmd_doctor(args, *, command_finder):
        calls.append((args, command_finder("python")))

    fake_doctor.cmd_doctor = fake_cmd_doctor
    monkeypatch.setitem(sys.modules, "orthoglmm.tools_doctor", fake_doctor)
    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/bin/{name}")
    args = argparse.Namespace(strict=False)

    tools.cmd_doctor(args)

    assert calls == [(args, "/bin/python")]


def test_tools_main_uses_parser_function(monkeypatch):
    calls = []

    class FakeParser:
        def parse_args(self, argv):
            calls.append(("parse", list(argv)))
            return argparse.Namespace(func=lambda args: calls.append(("func", args)))

    monkeypatch.setattr(tools, "build_parser", lambda: FakeParser())

    tools.main(["doctor"])

    assert calls[0] == ("parse", ["doctor"])
    assert calls[1][0] == "func"
