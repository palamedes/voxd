"""Custom vocabulary: names and jargon Whisper would otherwise guess at.

Configured as ``vocabulary`` in config.yaml, mapping each correct spelling to
the ways it tends to be misheard::

    vocabulary:
      Ambiki: [embiki, in Vicki, enbaking]

The correct spellings are passed to whisper.cpp as an initial prompt, which
biases decoding toward them. Any listed misheard form that still comes through
is replaced after transcription (case-insensitive, whole words only).
"""
from __future__ import annotations

import re
from typing import Callable


def load_vocabulary(raw) -> dict[str, list[str]]:
    """Normalize the ``vocabulary`` config value, tolerating hand-edit slips.

    Accepts a mapping whose values are a list of variants, a single string, or
    empty (``Ambiki:`` with nothing after it just adds the hint).
    """
    if not isinstance(raw, dict):
        return {}
    vocab: dict[str, list[str]] = {}
    for word, variants in raw.items():
        word = str(word).strip() if word is not None else ""
        if not word:
            continue
        if variants is None:
            variants = []
        elif isinstance(variants, str):
            variants = [variants]
        elif not isinstance(variants, (list, tuple)):
            variants = []
        vocab[word] = [str(v).strip() for v in variants if v is not None and str(v).strip()]
    return vocab


def build_prompt(vocab: dict[str, list[str]]) -> str | None:
    """Whisper initial prompt listing the correct spellings, or None if empty."""
    return ", ".join(vocab) + "." if vocab else None


def build_replacer(vocab: dict[str, list[str]]) -> Callable[[str], str] | None:
    """Return a function that rewrites misheard forms to their correct spelling.

    The correct spelling itself is matched too, so a lowercase "ambiki" is
    restored to "Ambiki".
    """
    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    lookup: dict[str, str] = {}
    for word, variants in vocab.items():
        for form in (word, *variants):
            lookup.setdefault(norm(form), word)
    if not lookup:
        return None

    # Longest first so a phrase wins over any shorter form it contains;
    # whitespace inside a phrase matches any run of whitespace.
    alts = [r"\s+".join(map(re.escape, k.split())) for k in sorted(lookup, key=len, reverse=True)]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)", re.IGNORECASE)
    return lambda text: pattern.sub(lambda m: lookup[norm(m.group(0))], text)
