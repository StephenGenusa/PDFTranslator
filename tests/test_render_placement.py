"""Where translated text is allowed to land on the output page."""

from __future__ import annotations

import pymupdf
import pytest

from pdftranslator.fonts import FontBook
from pdftranslator.render import PdfRenderer
from pdftranslator.scanner import DocumentScanner

PAGE_W, PAGE_H = 300.0, 200.0
MARKER = "ZZZQQQ"


@pytest.fixture(scope="module")
def renderer() -> PdfRenderer:
    return PdfRenderer(FontBook())


def _render(renderer, translated: str, *, mirror: bool):
    """Render one synthetic page and return (output_page, keep_alive)."""
    src_doc = pymupdf.open()
    src = src_doc.new_page(width=PAGE_W, height=PAGE_H)
    src.insert_text((20, 100), "Trumpas", fontsize=12)

    content = DocumentScanner().extract(src, 0)
    assert len(content.lines) == 1, content.lines
    content.lines[0].translated = translated

    writer = pymupdf.open()
    renderer.render_page(writer, src, content, mirror=mirror)
    return writer[0], (src_doc, writer)


def test_an_overlong_line_never_lands_on_the_original_half(renderer):
    """In side-by-side mode the left half must stay a pristine copy of the
    source. A translation too long to shrink into the column was clamped with
    max(1.0, ...) and drawn from x=1 -- straight across the original.

    Breaks if the horizontal clamp stops being relative to the output half.
    """
    long_line = " ".join([MARKER] * 60)
    page, _keep = _render(renderer, long_line, mirror=True)

    hits = page.search_for(MARKER)
    assert hits, "translated text was not drawn at all"
    leftmost = min(r.x0 for r in hits)
    assert leftmost >= PAGE_W, (
        f"translation starts at x={leftmost:.1f}, inside the original half "
        f"(which ends at x={PAGE_W})"
    )


def test_a_normal_line_keeps_its_original_left_edge(renderer):
    """The clamp must not disturb ordinary lines."""
    page, _keep = _render(renderer, f"{MARKER} trumpas", mirror=True)

    hits = page.search_for(MARKER)
    assert hits
    assert min(r.x0 for r in hits) == pytest.approx(PAGE_W + 20.0, abs=2.0)


def test_substitute_mode_keeps_an_overlong_line_on_the_page(renderer):
    long_line = " ".join([MARKER] * 60)
    page, _keep = _render(renderer, long_line, mirror=False)

    hits = page.search_for(MARKER)
    assert hits
    assert min(r.x0 for r in hits) >= 0.0


def test_source_text_is_removed_from_translated_layer(renderer):
    """Redaction strips the original text from the translated side so copy-paste
    and search do not return duplicated bilingual text."""
    page, _keep = _render(renderer, "Translated line", mirror=True)
    left_text = page.get_text("text", clip=pymupdf.Rect(0, 0, PAGE_W, PAGE_H))
    right_text = page.get_text("text", clip=pymupdf.Rect(PAGE_W, 0, PAGE_W * 2, PAGE_H))
    assert "Trumpas" in left_text
    assert "Trumpas" not in right_text
    assert "Translated line" in right_text


def test_digital_shaded_background_survives_transparent_redaction(renderer):
    """On native digital PDFs without an image behind the line, transparent
    redaction removes text while leaving vector shading untouched."""
    src_doc = pymupdf.open()
    src = src_doc.new_page(width=PAGE_W, height=PAGE_H)
    src.draw_rect(pymupdf.Rect(10, 80, 260, 120), color=(0.8, 0.9, 1.0), fill=(0.8, 0.9, 1.0))
    src.insert_text((20, 105), "Bonjour monde", fontsize=12, color=(0, 0, 0))

    content = DocumentScanner().extract(src, 0)
    content.lines[0].translated = "Hi"

    writer = pymupdf.open()
    renderer.render_page(writer, src, content, mirror=False)
    out_page = writer[0]
    assert "Bonjour" not in out_page.get_text("text")
    assert "Hi" in out_page.get_text("text")
    pix = out_page.get_pixmap(alpha=False)
    # Pixel inside the original text box but past "Hi" should still be the vector blue fill.
    r, g, b = pix.pixel(80, 100)
    assert (r, g, b) == (204, 229, 255), (r, g, b)
    src_doc.close()
    writer.close()


def test_left_column_does_not_borrow_margin_into_adjacent_right_column(renderer):
    """Neighbor-aware bounds stop a long translation in column 1 from painting
    across column 2."""
    src_doc = pymupdf.open()
    src = src_doc.new_page(width=400, height=200)
    src.insert_text((20, 100), "Col one text", fontsize=11)
    src.insert_text((160, 100), "Col two text", fontsize=11)

    content = DocumentScanner().extract(src, 0)
    assert len(content.lines) == 2
    content.lines[0].translated = "A much longer translated line for the left column"
    content.lines[1].translated = "Right col"

    writer = pymupdf.open()
    renderer.render_page(writer, src, content, mirror=False)
    out_page = writer[0]
    left_hits = out_page.search_for("left column")
    right_hits = out_page.search_for("Right col")
    assert left_hits and right_hits
    assert max(r.x1 for r in left_hits) <= min(r.x0 for r in right_hits) + 1.0
    src_doc.close()
    writer.close()


def test_cjk_translation_uses_fallback_font_without_tofu(renderer):
    """Translating into CJK automatically selects the built-in CJK face."""
    page, _keep = _render(renderer, "人工智能技术报告", mirror=False)
    assert "人工智能技术报告" in page.get_text("text")
    fonts_used = {
        s["font"]
        for b in page.get_text("dict")["blocks"]
        for ln in b.get("lines", [])
        for s in ln["spans"]
        if "人工智能" in s["text"]
    }
    assert fonts_used and not any("NotoSans" in f or "NotoSerif" in f for f in fonts_used), fonts_used


def test_insert_text_failure_logs_a_warning(renderer, caplog, monkeypatch):
    """A failed draw after masking must warn instead of silently leaving a hole."""
    src_doc = pymupdf.open()
    src = src_doc.new_page(width=PAGE_W, height=PAGE_H)
    src.insert_text((20, 100), "Trumpas", fontsize=12)
    content = DocumentScanner().extract(src, 0)
    content.lines[0].translated = "Translated"

    writer = pymupdf.open()
    orig_insert = pymupdf.Page.insert_text

    def boom(self, *args, **kwargs):
        raise RuntimeError("font exploded")

    monkeypatch.setattr(pymupdf.Page, "insert_text", boom)
    try:
        with caplog.at_level("WARNING", logger="pdftranslator.render"):
            renderer.render_page(writer, src, content, mirror=False)
    finally:
        monkeypatch.setattr(pymupdf.Page, "insert_text", orig_insert)
        src_doc.close()
        writer.close()

    assert any("insert_text failed" in rec.message for rec in caplog.records)
