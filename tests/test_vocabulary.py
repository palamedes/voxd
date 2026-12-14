from pathlib import Path

import pytest

from voxd.core.vocabulary import build_prompt, build_replacer, load_vocabulary

VOCAB = {"Ambiki": ["embiki", "in Vicki", "enbaking", "and Vicki", "aunt Vicki"]}


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, {}),
        ("Ambiki", {}),
        ({"Ambiki": None}, {"Ambiki": []}),
        ({"Ambiki": "embiki"}, {"Ambiki": ["embiki"]}),
        ({"Ambiki": ["embiki", "", None, "  in Vicki "]}, {"Ambiki": ["embiki", "in Vicki"]}),
        ({"": ["x"], None: ["y"]}, {}),
    ],
)
def test_load_vocabulary_normalizes(raw, expected):
    assert load_vocabulary(raw) == expected


def test_prompt_lists_correct_spellings():
    assert build_prompt({"Ambiki": [], "Kubernetes": ["cooper netties"]}) == "Ambiki, Kubernetes."
    assert build_prompt({}) is None


@pytest.mark.parametrize(
    "heard, fixed",
    [
        ("I talked to embiki today.", "I talked to Ambiki today."),
        ("Embiki, are you there?", "Ambiki, are you there?"),
        ("Send it to aunt   Vicki please", "Send it to Ambiki please"),
        ("AND VICKI said so", "Ambiki said so"),
        ("ambiki is here", "Ambiki is here"),  # restores the canonical casing
        ("enbaking and in Vicki", "Ambiki and Ambiki"),
        ("embikis and pre-embiki stay", "embikis and pre-Ambiki stay"),  # whole words only
        ("Vicki and Ambika are unrelated", "Vicki and Ambika are unrelated"),
    ],
)
def test_replacer_fixes_misheard_forms(heard, fixed):
    assert build_replacer(VOCAB)(heard) == fixed


def test_replacer_none_without_vocabulary():
    assert build_replacer({}) is None


def _fake_whisper(monkeypatch, output):
    seen = {}

    def run(cmd, capture_output=True, text=True):
        seen["cmd"] = cmd
        prefix = cmd[cmd.index("-of") + 1]
        Path(f"{prefix}.txt").write_text(output, encoding="utf-8")
        return type("CP", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("voxd.core.transcriber.subprocess.run", run)
    return seen


def _transcriber(tmp_path, **kw):
    from voxd.core.transcriber import WhisperTranscriber

    model = tmp_path / "m.bin"; model.write_bytes(b"x")
    binary = tmp_path / "whisper-cli"; binary.write_text("#!/bin/sh\n"); binary.chmod(0o755)
    return WhisperTranscriber(str(model), str(binary), **kw)


def test_transcriber_hints_and_fixes_vocabulary(tmp_path, monkeypatch):
    seen = _fake_whisper(monkeypatch, "[00:00.000] Please call embiki back.\n")
    audio = tmp_path / "a.wav"; audio.write_bytes(b"\x00\x00")

    text, orig = _transcriber(tmp_path, vocabulary=VOCAB).transcribe(str(audio))

    assert seen["cmd"][seen["cmd"].index("--prompt") + 1] == "Ambiki."
    assert text == "Please call Ambiki back."
    assert "embiki" in orig  # raw whisper output is kept untouched


def test_transcriber_reads_vocabulary_from_config(tmp_path, monkeypatch):
    from voxd.core.config import AppConfig

    cfg = AppConfig()
    cfg.data["vocabulary"] = {"Ambiki": ["embiki"]}
    cfg.save()
    seen = _fake_whisper(monkeypatch, "embiki\n")
    audio = tmp_path / "a.wav"; audio.write_bytes(b"\x00\x00")

    text, _ = _transcriber(tmp_path).transcribe(str(audio))

    assert "--prompt" in seen["cmd"]
    assert text == "Ambiki"


def test_transcriber_without_vocabulary_sends_no_prompt(tmp_path, monkeypatch):
    seen = _fake_whisper(monkeypatch, "hello\n")
    audio = tmp_path / "a.wav"; audio.write_bytes(b"\x00\x00")

    text, _ = _transcriber(tmp_path).transcribe(str(audio))

    assert "--prompt" not in seen["cmd"]
    assert text == "hello"


@pytest.mark.parametrize(
    "whisper_out, expected",
    [
        # Whisper continuing on from the "Ambiki." prompt
        (" , why do I not see calendar files?\n", "Why do I not see calendar files?"),
        ("[BLANK_AUDIO] ; and then\n", "And then"),
        ("... so anyway\n", "So anyway"),
        (", iPhone sync is broken\n", "iPhone sync is broken"),
        # Normal transcripts are untouched
        ("Why do I not see calendar files?\n", "Why do I not see calendar files?"),
        ("well, maybe\n", "well, maybe"),
        ("¿Dónde está?\n", "¿Dónde está?"),
        ("-5 degrees outside\n", "-5 degrees outside"),
    ],
)
def test_transcriber_drops_punctuation_left_over_from_prompt(tmp_path, monkeypatch, whisper_out, expected):
    _fake_whisper(monkeypatch, whisper_out)
    audio = tmp_path / "a.wav"; audio.write_bytes(b"\x00\x00")

    text, _ = _transcriber(tmp_path, vocabulary=VOCAB).transcribe(str(audio))

    assert text == expected


@pytest.mark.parametrize(
    "whisper_out, expected",
    [
        # Subtitle-style speaker dashes Whisper adds to dictation
        (
            " - Yeah, she tested it and didn't find any issues,\n"
            " but still I always like to have other people look.\n"
            " And yeah, I can join the call.\n",
            "Yeah, she tested it and didn't find any issues, but still I always"
            " like to have other people look. And yeah, I can join the call.",
        ),
        ("- yeah, sounds good\n", "Yeah, sounds good"),
        (" Sounds good.\n - Talk soon.\n", "Sounds good. Talk soon."),
        (" - Sure. - Okay, thanks.\n", "Sure. Okay, thanks."),
        # Hyphens that belong to the words stay
        ("-5 degrees outside\n", "-5 degrees outside"),
        ("a well-known issue\n", "a well-known issue"),
        ("pages 10 - 20\n", "pages 10 - 20"),
    ],
)
def test_transcriber_drops_dialogue_dashes(tmp_path, monkeypatch, whisper_out, expected):
    _fake_whisper(monkeypatch, whisper_out)
    audio = tmp_path / "a.wav"; audio.write_bytes(b"\x00\x00")

    text, _ = _transcriber(tmp_path).transcribe(str(audio))

    assert text == expected
