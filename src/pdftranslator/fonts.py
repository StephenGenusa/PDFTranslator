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
SANS_BOLD = "ptsans-b"
SANS_ITALIC = "ptsans-i"
SANS_BOLD_ITALIC = "ptsans-bi"
SERIF = "ptserif"
SERIF_BOLD = "ptserif-b"
SERIF_ITALIC = "ptserif-i"
SERIF_BOLD_ITALIC = "ptserif-bi"
CJK = "ptcjk"

_SANS_FILE = "NotoSans-Regular.ttf"
_SERIF_FILE = "NotoSerif-Regular.ttf"

_OPTIONAL_FACES: tuple[tuple[str, str], ...] = (
    (SANS_BOLD, "NotoSans-Bold.ttf"),
    (SANS_ITALIC, "NotoSans-Italic.ttf"),
    (SANS_BOLD_ITALIC, "NotoSans-BoldItalic.ttf"),
    (SERIF_BOLD, "NotoSerif-Bold.ttf"),
    (SERIF_ITALIC, "NotoSerif-Italic.ttf"),
    (SERIF_BOLD_ITALIC, "NotoSerif-BoldItalic.ttf"),
)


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


def _find_optional_font(filename: str) -> Path | None:
    path = _DATA_DIR / filename
    return path if path.is_file() else None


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

        self._paths: dict[str, Path] = {
            SANS: self.sans_path,
            SERIF: self.serif_path,
        }
        self._fonts: dict[str, pymupdf.Font] = {
            SANS: self._sans,
            SERIF: self._serif,
        }
        for name, filename in _OPTIONAL_FACES:
            path = _find_optional_font(filename)
            if path is not None:
                self._paths[name] = path
                self._fonts[name] = pymupdf.Font(fontfile=str(path))

        try:
            self._cjk: pymupdf.Font | None = pymupdf.Font("cjk")
        except Exception:  # noqa: BLE001 - fallback unavailable on stripped builds
            self._cjk = None
        self._warned_missing: set[str] = set()

    def register(
        self,
        page: pymupdf.Page,
        *,
        used_fonts: set[str] | None = None,
        include_cjk: bool = False,
    ) -> None:
        """Register required faces on an output page."""
        names = used_fonts if used_fonts is not None else {SANS, SERIF}
        for name in sorted(names):
            if name == CJK:
                include_cjk = True
                continue
            path = self._paths.get(name)
            if path is not None:
                page.insert_font(fontname=name, fontfile=str(path))
        if include_cjk and self._cjk is not None:
            page.insert_font(fontname=CJK, fontbuffer=self._cjk.buffer)

    def name_for(
        self, serif: bool, bold: bool = False, italic: bool = False
    ) -> str:
        if serif:
            if bold and italic and SERIF_BOLD_ITALIC in self._fonts:
                return SERIF_BOLD_ITALIC
            if bold and SERIF_BOLD in self._fonts:
                return SERIF_BOLD
            if italic and SERIF_ITALIC in self._fonts:
                return SERIF_ITALIC
            return SERIF
        if bold and italic and SANS_BOLD_ITALIC in self._fonts:
            return SANS_BOLD_ITALIC
        if bold and SANS_BOLD in self._fonts:
            return SANS_BOLD
        if italic and SANS_ITALIC in self._fonts:
            return SANS_ITALIC
        return SANS

    def face_for(
        self,
        text: str,
        serif: bool,
        bold: bool = False,
        italic: bool = False,
    ) -> str:
        """Return the registered font name that best covers ``text``.

        Uses Noto Sans/Serif (with matching bold/italic weight) by default;
        automatically falls back to PyMuPDF's built-in CJK face when ``text``
        contains characters missing from Noto that the CJK face can render.
        """
        chosen = self.name_for(serif, bold, italic)
        primary = self._fonts[chosen]
        if self._cjk is not None and text:
            missing = [ch for ch in text if not ch.isspace() and not primary.has_glyph(ord(ch))]
            if missing and any(self._cjk.has_glyph(ord(ch)) for ch in missing):
                return CJK
        return chosen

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
        return self._fonts.get(fontname, self._sans)

    def measure(
        self,
        text: str,
        fontsize: float,
        serif: bool,
        bold: bool = False,
        italic: bool = False,
    ) -> float:
        """Width of ``text`` in points at the given size, for the chosen face."""
        if not text:
            return 0.0
        font = self._font_for_name(self.face_for(text, serif, bold, italic))
        return font.text_length(text, fontsize=fontsize)
