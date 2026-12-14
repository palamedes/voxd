import subprocess
import os
from pathlib import Path
import re
from voxd.utils.libw import verbo, verr
from voxd.paths import find_whisper_cli, find_base_model
from voxd.utils.languages import normalize_lang_code, is_valid_lang
from voxd.core.vocabulary import load_vocabulary, build_prompt, build_replacer

# whisper.cpp annotates non-speech audio with tokens such as [BLANK_AUDIO],
# [SOUND] or (silence) rather than returning nothing. Speech never transcribes
# into these forms, so they are dropped and a recording that contains only them
# yields an empty transcript.
_NONSPEECH_BRACKET = re.compile(r"\[\s*\w[\w \-']*\s*\]")
_NONSPEECH_PAREN = re.compile(
    r"\(\s*(?:blank[ _]?audio|silence|silent|no (?:audio|speech|sound)|music|"
    r"sound|sounds|noise|static|inaudible|unintelligible|laughter|laughs|"
    r"applause|beep|clicking|typing|breathing|coughing|wind|"
    r"[\w ]*music[\w ]*|[\w ]*noise[\w ]*)\s*\)",
    re.IGNORECASE,
)
_SPEECHLESS = re.compile(r"^[\s\W_]*$")

# Whisper reads the vocabulary prompt as text spoken just before the recording
# and sometimes carries on from it, so the transcript opens with ", why do I"
# rather than "Why do I". No dictation legitimately starts with this
# punctuation. A hyphen is dropped only when a space follows it (see
# _DIALOGUE_DASH_LINE), so "-5 degrees" keeps its sign. Quotes, brackets and ¿/¡
# are left alone.
_LEADING_PUNCT = re.compile(r"^(?:[\s,;:.…–—]|-(?=\s))+")

# Whisper learned from subtitles, where "- " marks a change of speaker, and
# puts it in front of dictation too: " - Yeah, she tested it". It shows up at
# the start of a segment (each segment is its own line of the .txt output) and
# after the end of a sentence within one. A hyphen with no space after it, as
# in "well-known" or "-5", is not touched.
_DIALOGUE_DASH_LINE = re.compile(r"\n[ \t]*-[ \t]+")
_DIALOGUE_DASH_MID = re.compile(r"(?<=[.?!]) - (?=\S)")


def _drop_leading_punct(text: str) -> str:
    """Remove punctuation dangling from a prompt continuation and restore the
    capital it would have had. A first word with capitals of its own
    ("iPhone") is left as it is."""
    stripped = _LEADING_PUNCT.sub("", text)
    if stripped == text:
        return text
    first = re.match(r"\w+", stripped)
    if first and first.group().islower():
        stripped = stripped[0].upper() + stripped[1:]
    return stripped


class WhisperTranscriber:
    def __init__(self, model_path, binary_path, delete_input=True, language: str | None = None,
                 vocabulary: dict | None = None):
        # --- Model path: try config, else auto-discover ---
        if model_path and Path(model_path).is_file():
            self.model_path = model_path
        else:
            # Try to use the default model in cache
            self.model_path = find_base_model()
            verbo(f"[transcriber] Falling back to cached model: {self.model_path}")

        # --- Binary path: try config, else auto-discover ---
        if binary_path and Path(binary_path).is_file() and os.access(binary_path, os.X_OK):
            self.binary_path = binary_path
        else:
            self.binary_path = find_whisper_cli()
            verbo(f"[transcriber] Falling back to auto-detected whisper-cli: {self.binary_path}")

        self.delete_input = delete_input
        from voxd.paths import OUTPUT_DIR
        self.output_dir = OUTPUT_DIR

        # Language (default en)
        lang = normalize_lang_code(language or "en")
        if not is_valid_lang(lang):
            verr(f"[transcriber] Invalid language '{language}', using 'en'")
            lang = "en"
        self.language = lang

        # Custom vocabulary (see voxd.core.vocabulary). Read fresh from the
        # config file when not given, so edits apply on the next recording.
        if vocabulary is None:
            try:
                from voxd.core.config import AppConfig
                vocabulary = AppConfig().data.get("vocabulary")
            except Exception as e:
                verr(f"[transcriber] Could not load vocabulary: {e}")
        vocab = load_vocabulary(vocabulary)
        self.prompt = build_prompt(vocab)
        self._fix_vocabulary = build_replacer(vocab)

        # Warn if likely mismatch with an English-only model
        try:
            mp = str(self.model_path).lower()
            if self.language != "en" and mp.endswith(".en.bin"):
                verr("[transcriber] Non-English language selected but an English-only (*.en) model is configured.")
        except Exception:
            pass

    def transcribe(self, audio_path):
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"[transcriber] Audio file not found: {audio_file}")

        verbo(f"[transcriber] Using binary: {self.binary_path}")
        verbo(f"[transcriber] Using model: {self.model_path}")
        verbo("[transcriber] Starting transcription...")

        # Output prefix (no extension!)
        output_prefix = self.output_dir / audio_file.stem
        output_txt = output_prefix.with_suffix(".txt")

        cmd = [
            self.binary_path,
            "-m", self.model_path,
            "-f", str(audio_file),
            "-l", self.language,
            "-of", str(self.output_dir / audio_file.stem),
            "-otxt"  # <-- THIS is necessary to actually generate the .txt file
        ]
        if self.prompt:
            cmd += ["--prompt", self.prompt]

        verbo(f"[transcriber] Running command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            verr("[transcriber] whisper.cpp failed:")
            verr(f"stderr: {result.stderr}")
            verr(f"stdout: {result.stdout}")
            return None, None

        if not output_txt.exists():
            verr(f"[transcriber] Transcription failed: Expected output not found at {output_txt}")
            return None, None

        verbo(f"[transcriber] Transcription complete: {output_txt}")

        # Optionally delete the input audio
        if self.delete_input:
            try:
                audio_file.unlink()
                verbo(f"[transcriber] Deleted input file: {audio_file}")
            except Exception as e:
                verr(f"[transcriber] Could not delete input file: {e}")

        return self._parse_transcript(output_txt)

    def _parse_transcript(self, path: Path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except Exception as e:
            print(f"[transcriber] Failed to read transcript file: {e}")
            return None, None

        orig_tscript = "".join(lines)

        # Strip timestamps like [00:00.000] or (00:00)
        tscript = re.sub(r"\[\d{2}:\d{2}[\.:]\d{3}\]|\(\d{2}:\d{2}\)", "", orig_tscript)
        tscript = _NONSPEECH_BRACKET.sub(" ", tscript)
        tscript = _NONSPEECH_PAREN.sub(" ", tscript)
        tscript = _DIALOGUE_DASH_LINE.sub("\n", tscript)
        tscript = re.sub(r"\s+", " ", tscript).strip()
        tscript = _DIALOGUE_DASH_MID.sub(" ", tscript)
        tscript = _drop_leading_punct(tscript)
        if self._fix_vocabulary:
            tscript = self._fix_vocabulary(tscript)

        # Nothing but punctuation left over means the recording held no speech.
        if _SPEECHLESS.match(tscript):
            verbo("[transcriber] No speech detected; discarding empty transcript.")
            return "", orig_tscript

        return tscript, orig_tscript
