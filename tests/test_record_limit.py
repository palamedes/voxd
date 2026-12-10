import types

import pytest


class _Cfg:
    def __init__(self, **data):
        self.data = data


@pytest.mark.parametrize(
    "data, expected",
    [
        ({}, 120.0),
        ({"record_max_seconds": 90}, 90.0),
        ({"record_max_seconds": "45"}, 45.0),
        ({"record_max_seconds": 0}, None),
        ({"record_max_seconds": -5}, None),
        ({"record_max_seconds": None}, None),
        ({"record_max_seconds": "bogus"}, 120.0),
    ],
)
def test_max_record_seconds(data, expected):
    from voxd.core.recorder import max_record_seconds

    assert max_record_seconds(_Cfg(**data)) == expected


def test_default_config_has_two_minute_limit():
    from voxd.core.config import AppConfig

    assert AppConfig().data["record_max_seconds"] == 120


def _make_thread(monkeypatch, limit):
    """CoreProcessThread with whisper, typing and clipboard stubbed out."""
    pytest.importorskip("PyQt6")
    import voxd.core.voxd_core as core

    calls = []

    class FakeTranscriber:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, path):
            calls.append(path)
            return "", ""

    monkeypatch.setattr(core, "WhisperTranscriber", FakeTranscriber)
    monkeypatch.setattr("voxd.core.typer.SimulatedTyper", lambda *a, **k: types.SimpleNamespace())
    monkeypatch.setattr("voxd.core.clipboard.ClipboardManager", lambda *a, **k: types.SimpleNamespace())

    cfg = types.SimpleNamespace(
        data={"record_max_seconds": limit},
        whisper_model_path="model.bin",
        whisper_binary="whisper-cli",
        language="en",
        typing_delay=0,
        typing_start_delay=0,
    )
    thread = core.CoreProcessThread(cfg, logger=None)
    events = []
    thread.notice.connect(lambda m: events.append(("notice", m)))
    thread.status_changed.connect(lambda s: events.append(("status", s)))
    thread.finished.connect(lambda t: events.append(("finished", t)))
    return thread, calls, events


def test_recording_over_limit_is_discarded(monkeypatch):
    thread, transcribe_calls, events = _make_thread(monkeypatch, limit=0.2)

    thread.run()  # nobody presses stop, so only the limit can end it

    assert transcribe_calls == []
    assert ("status", "Transcribing") not in events
    assert events[-1] == ("finished", "")
    notices = [m for kind, m in events if kind == "notice"]
    assert notices and "0.2-second limit" in notices[0]


def test_recording_stopped_in_time_is_transcribed(monkeypatch):
    thread, transcribe_calls, events = _make_thread(monkeypatch, limit=60)
    thread.stop_recording()

    thread.run()

    assert len(transcribe_calls) == 1
    assert ("status", "Transcribing") in events
    assert not [e for e in events if e[0] == "notice"]


def test_recording_error_is_reported_instead_of_crashing(monkeypatch):
    # An exception escaping QThread.run() makes PyQt abort the process, which
    # took the whole tray down when a recording's audio went missing.
    thread, transcribe_calls, events = _make_thread(monkeypatch, limit=60)

    def lost_audio(self, preserve=False):
        raise FileNotFoundError("chunk_0001.wav")

    monkeypatch.setattr("voxd.core.recorder.AudioRecorder.stop_recording", lost_audio)
    thread.stop_recording()

    thread.run()  # must not raise

    assert transcribe_calls == []
    assert events[-1] == ("finished", "")
    notices = [m for kind, m in events if kind == "notice"]
    assert notices and "Recording failed" in notices[0]
