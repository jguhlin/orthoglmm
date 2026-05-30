from orthoglmm import cli_filter_verify


def test_cli_filter_verify_delegates_to_verify_main(monkeypatch):
    calls = {}

    class DummyParser:
        def parse_args(self, argv):
            calls["argv"] = argv
            return {"parsed": True}

    def fake_run_verify(args):
        calls["args"] = args
        return 0

    monkeypatch.setattr(cli_filter_verify, "build_parser", lambda: DummyParser())
    monkeypatch.setattr(cli_filter_verify, "_run_verify", fake_run_verify)

    status = cli_filter_verify.main(["--input", "x"])

    assert status == 0
    assert calls["argv"] == ["--input", "x"]
    assert calls["args"] == {"parsed": True}


def test_cli_filter_verify_converts_none_return_to_success(monkeypatch):
    monkeypatch.setattr(cli_filter_verify, "_run_verify", lambda args: None)

    assert cli_filter_verify.run({"parsed": True}) == 0


def test_cli_filter_verify_parse_args_uses_underlying_parser(monkeypatch):
    class DummyParser:
        def parse_args(self, argv):
            return tuple(argv)

    monkeypatch.setattr(cli_filter_verify, "build_parser", lambda: DummyParser())

    assert cli_filter_verify.parse_args(["--flag"]) == ("--flag",)
