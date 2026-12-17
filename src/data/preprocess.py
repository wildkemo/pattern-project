"""Shared light text normalization applied identically across all 8 models.

Design principle (Phase-1 Slide 16):
All 8 models share the exact same preprocessing policy. Light normalization
cleans Reddit artifacts (HTML entities, URLs, u/user, r/subreddit, control
characters, irregular whitespace) while intentionally preserving emotional
signals such as punctuation ("!!!", "???"), capitalization, and emojis.
"""

from __future__ import annotations

import html
import re
from typing import Iterable

# Precompiled regex patterns for fast deterministic cleaning
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_REDDIT_USER_RE = re.compile(r"(?<!\w)/?u/[A-Za-z0-9_-]+")
_REDDIT_SUB_RE = re.compile(r"(?<!\w)/?r/[A-Za-z0-9_-]+")
# Remove invisible zero-width and C0/C1 control characters (keep normal spaces)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(
    text: str,
    *,
    unescape_html: bool = True,
    replace_urls: bool = True,
    replace_reddit_handles: bool = True,
) -> str:
    """Apply shared light text normalization to a single comment."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    if unescape_html:
        text = html.unescape(text)

    text = _CONTROL_RE.sub(" ", text)

    if replace_urls:
        text = _URL_RE.sub("<URL>", text)

    if replace_reddit_handles:
        text = _REDDIT_USER_RE.sub("<USER>", text)
        text = _REDDIT_SUB_RE.sub("<SUBREDDIT>", text)

    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_corpus(
    texts: Iterable[str],
    *,
    unescape_html: bool = True,
    replace_urls: bool = True,
    replace_reddit_handles: bool = True,
) -> list[str]:
    """Normalize an iterable of raw comments."""
    return [
        normalize_text(
            t,
            unescape_html=unescape_html,
            replace_urls=replace_urls,
            replace_reddit_handles=replace_reddit_handles,
        )
        for t in texts
    ]
