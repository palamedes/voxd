import sys


def test_main_routes_cli(monkeypatch):
    import voxd.cli.cli_main as cli_mod
    called = {"cli": False}
    monkeypatch.setattr(cli_mod, "main", lambda: called.__setitem__("cli", True))
    # Default invocation with no flags should route to CLI mode
    monkeypatch.setattr(sys, "argv", ["voxd"])  # default to CLI

    import importlib
    import voxd.__main__ as main_mod
    importlib.reload(main_mod)  # ensure fresh parse
    # Startup sets the system's default mic volume (mic_autoset_*); a test
    # must not change the real mic of whoever runs it.
    monkeypatch.setattr(main_mod, "_mic_autoset_if_enabled", lambda cfg: None)
    main_mod.main()
    assert called["cli"] is True


