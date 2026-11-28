"""Bundled-font resolution and registration.

Earlier versions shipped NotoSans/NotoSerif TTFs in the repo but never used
them, rendering instead with the PyMuPDF base-14 fonts (Helvetica / Times),
which only cover Latin-1. That is why diacritics and display text turned into
tofu/garbage. We register the Noto faces and render everything with them; Noto
Sans/Serif Regular cover Latin (incl. Lithuanian), Cyrillic and Greek.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

# Registered (page-scoped) font names we use when calling insert_text.
SANS = "ptsans"
SERIF = "ptserif"
CJK = "ptcjk"

_SANS_FILE = "NotoSans-Regular.ttf"
_SERIF_FILE = "NotoSerif-Regular.ttf"


# Fonts ship inside the package (see pyproject's wheel config) so they resolve
# identically whether the package is run from a checkout or pip-installed.
_DATA_DIR = Path(__file__).resolve().parent / "data"


def _find_font(filename: str) -> Path:
    """Locate a bundled font file inside the installed package."""
    path = _DATA_DIR / filename
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"Bundled font {filename!r} is missing from the package data directory "
        f"({_DATA_DIR}). The installation is incomplete."
    )


class FontBook:
    """Holds the font files and provides accurate text measurement.

    A single instance is reused across the whole document. ``pymupdf.Font`` objects
    measure text width precisely for the actual face being drawn, which is what
    the line shrink-to-fit logic relies on.
    """

    def __init__(self) -> None:
        self.sans_path = _find_font(_SANS_FILE)
        self.serif_path = _find_font(_SERIF_FILE)
        self._sans = pymupdf.Font(fontfile=str(self.sans_path))
        self._serif = pymupdf.Font(fontfile=str(self.serif_path))
        try:
            self._cjk: pymupdf.Font | None = pymupdf.Font("cjk")
        except Exception:  # noqa: BLE001 - fallback unavailable on stripped builds
            self._cjk = None
        self._warned_missing: set[str] = set()

    def register(self, page: pymupdf.Page, *, include_cjk: bool = False) -> None:
        """Register faces on an output page."""
        page.insert_font(fontname=SANS, fontfile=str(self.sans_path))
        page.insert_font(fontname=SERIF, fontfile=str(self.serif_path))
        if include_cjk and self._cjk is not None:
            page.insert_font(fontname=CJK, fontbuffer=self._cjk.buffer)

    def name_for(self, serif: bool) -> str:
        return SERIF if serif else SANS

    def face_for(self, text: str, serif: bool) -> str:
        """Return the registered font name that best covers ``text``.

        Uses Noto Sans/Serif by default; automatically falls back to PyMuPDF's
        built-in CJK face when ``text`` contains characters missing from Noto
        that the CJK face can render, avoiding silent tofu boxes.
        """
        primary = self._serif if serif else self._sans
        if self._cjk is not None and text:
            missing = [ch for ch in text if not ch.isspace() and not primary.has_glyph(ord(ch))]
            if missing and any(self._cjk.has_glyph(ord(ch)) for ch in missing):
                return CJK
        return SERIF if serif else SANS

    def missing_glyphs(self, text: str, fontname: str) -> set[str]:
        """Return non-whitespace characters in ``text`` that ``fontname`` lacks."""
        font = self._font_for_name(fontname)
        return {
            ch for ch in text
            if not ch.isspace() and ord(ch) >= 0x20 and not font.has_glyph(ord(ch))
        }

    def warn_missing_glyphs(self, text: str, fontname: str) -> None:
        """Log once per unseen missing character so tofu never goes silent."""
        missing = self.missing_glyphs(text, fontname) - self._warned_missing
        if not missing:
            return
        self._warned_missing.update(missing)
        sample = "".join(sorted(missing)[:10])
        logger.warning(
            "Font %r lacks %d glyph(s) (e.g. %r); affected characters may render as missing boxes.",
            fontname, len(missing), sample,
        )

    def _font_for_name(self, fontname: str) -> pymupdf.Font:
        if fontname == CJK and self._cjk is not None:
            return self._cjk
        if fontname == SERIF:
            return self._serif
        return self._sans

    def measure(self, text: str, fontsize: float, serif: bool) -> float:
        """Width of ``text`` in points at the given size, for the chosen face."""
        if not text:
            return 0.0
        font = self._font_for_name(self.face_for(text, serif))
        return font.text_length(text, fontsize=fontsize)
