"""Render translated content by overlaying it on the original page.

Composition model (general, layout-preserving):

1. Stamp the original page onto the output (the *base layer*). Everything we do
   not translate — images, rules, backgrounds, page numbers, math, vertical
   labels — is therefore preserved exactly, with no per-element reconstruction.
2. For each translatable line, paint an opaque rectangle over the original text,
   filled with the *sampled local background colour*, so the original text is
   hidden and the box blends into the page (white page -> white box; dark banner
   -> dark box).
3. Draw the translated line at the original baseline and left edge. One shrink
   factor is chosen for the whole page (see ``_page_scale``) so the size
   relationships the source had are preserved; text colour is the original
   colour when it contrasts with the background, otherwise black-on-light /
   white-on-dark.

We deliberately do NOT reflow: each source line maps to one translated line in
its original position, so the page layout is preserved rather than re-typeset.
"""

from __future__ import annotations

import logging
import re
import statistics

import pymupdf

from .fonts import FontBook
from .models import BBox, Line, PageContent

logger = logging.getLogger(__name__)

MIN_FONT_SIZE = 4.0

# How closely to hold a block to its source font size. It is the quantile of the
# block's per-line width requirements that the chosen size must satisfy using
# gentle condensing alone; the rest are condensed harder or, failing that,
# shrunk. Higher keeps text nearer the original size at the cost of compressing
# the longest lines more. Above roughly 0.70 the size is already pinned at the
# original and the value stops having any effect.
DEFAULT_SIZE_FIDELITY = 0.55

# Condensing scales width only -- cap height is untouched -- so a condensed line
# still reads as the same size as its neighbours. Invisible down to _CONDENSE_SOFT,
# acceptable to _CONDENSE_HARD; past that the font has to give.
_CONDENSE_SOFT = 0.92
_CONDENSE_HARD = 0.80
_MARGIN_BORROW = 12.0  # points of outer margin a line may run into
_NEIGHBOR_GUTTER = 4.0  # minimum gap kept from an adjacent column/block
_SIZE_FLOOR = 0.75     # a block never shrinks below this fraction of source size
_LINE_FLOOR = 0.60     # a single overlong line may go this far
_MASK_PAD_X = 1.5  # points; cover OCR boxes that sit just inside the inked glyphs
_MASK_PAD_Y = 1.5
_CONTRAST_MIN = 0.40  # min luminance gap to keep the original text colour
_SAMPLE_ZOOM = 2.0  # render scale for background sampling

# Leading list/bullet prefixes that indicate structured items rather than prose.
# Intentionally excludes uppercase single-letter prefixes like "N. S." (initials).
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-•*▪◦–—]|(?:\(?\d{1,3}[.)]|[a-z][.)]))\s+")


class PdfRenderer:
    def __init__(
        self, fonts: FontBook, size_fidelity: float = DEFAULT_SIZE_FIDELITY
    ) -> None:
        self._fonts = fonts
        self.size_fidelity = size_fidelity

    def render_page(
        self,
        writer: pymupdf.Document,
        source_page: pymupdf.Page,
        content: PageContent,
        *,
        mirror: bool,
    ) -> None:
        w, h = content.width, content.height
        target_w = w * 2 if mirror else w
        offset_x = w if mirror else 0.0

        page = writer.new_page(width=target_w, height=h)

        # Base layer: the original page. In side-by-side mode it appears on both
        # halves (left stays pristine; right gets the overlay).
        parent, pno = source_page.parent, source_page.number
        if mirror:
            page.show_pdf_page(pymupdf.Rect(0, 0, w, h), parent, pno)
        page.show_pdf_page(pymupdf.Rect(offset_x, 0, offset_x + w, h), parent, pno)

        if not content.lines:
            return

        sampler = _BackgroundSampler(source_page)
        image_rects = [pymupdf.Rect(info["bbox"]) for info in source_page.get_image_info()]
        has_invisible_text = any(t.get("type") == 3 for t in source_page.get_texttrace())

        blocks = self._blocks(content)
        # Resolve every line first, then strip original source text via redaction,
        # paint opaque masks only where rasterized ink sits beneath the line, and
        # finally stamp all translated text.
        ops = [
            op
            for block in blocks
            for op in self._plan_block(
                block,
                content,
                sampler,
                offset_x,
                all_blocks=blocks,
                image_rects=image_rects,
                has_invisible_text=has_invisible_text,
            )
        ]

        if ops:
            for op in ops:
                page.add_redact_annot(op.text_rect, fill=None)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
            )

        for op in ops:
            if op.needs_opaque_mask:
                page.draw_rect(op.mask, color=op.bg, fill=op.bg, width=0)

        # Register only the fonts actually used on this page, AFTER redactions
        # so MuPDF resource cleanup cannot prune unreferenced font entries.
        used_fonts = {op.fontname for op in ops if op.text.strip()}
        if used_fonts:
            self._fonts.register(page, used_fonts=used_fonts)
        for op in ops:
            if op.text.strip():
                self._draw(page, op)

    # ----------------------------------------------------------- block sizing
    @staticmethod
    def _blocks(content: PageContent) -> list[list[Line]]:
        grouped: dict[int, list[Line]] = {}
        for line in content.lines:
            grouped.setdefault(line.block_index, []).append(line)
        return [grouped[key] for key in sorted(grouped)]

    @staticmethod
    def _horizontal_bounds(
        block: list[Line],
        content: PageContent,
        all_blocks: list[list[Line]] | None = None,
    ) -> tuple[float, float]:
        """(left_bound, right_bound) available to ``block`` without colliding
        with horizontally adjacent blocks sharing its vertical band."""
        left = min(line.left_x for line in block)
        right = max(line.right_x for line in block)
        left_bound = 0.0
        right_bound = content.width
        if not all_blocks:
            return left_bound, right_bound

        by0 = min(line.bbox[1] for line in block)
        by1 = max(line.bbox[3] for line in block)
        for other in all_blocks:
            if other is block or not other:
                continue
            oy0 = min(line.bbox[1] for line in other)
            oy1 = max(line.bbox[3] for line in other)
            if min(by1, oy1) <= max(by0, oy0):
                continue
            oleft = min(line.left_x for line in other)
            oright = max(line.right_x for line in other)
            if oleft >= right - 1.0:
                right_bound = min(right_bound, max(right, oleft - _NEIGHBOR_GUTTER))
            elif oright <= left + 1.0:
                left_bound = max(left_bound, min(left, oright + _NEIGHBOR_GUTTER))
        return left_bound, right_bound

    def _block_extent(
        self,
        block: list[Line],
        content: PageContent,
        all_blocks: list[list[Line]] | None = None,
    ) -> tuple[float, float, float]:
        """(left, right, limit) for a block -- limit includes borrowed margin."""
        left = min(line.left_x for line in block)
        right = max(line.right_x for line in block)
        _left_bound, right_bound = self._horizontal_bounds(block, content, all_blocks)
        room = min(_MARGIN_BORROW, max(0.0, right_bound - right))
        return left, right, right + room

    def _width_needs(
        self,
        block: list[Line],
        content: PageContent,
        all_blocks: list[list[Line]] | None = None,
    ) -> list[float]:
        """Per line: the fraction of its natural width that has to fit."""
        left, right, limit = self._block_extent(block, content, all_blocks)
        left_bound, _right_bound = self._horizontal_bounds(block, content, all_blocks)
        right_room = max(0.0, limit - right)
        left_room = min(_MARGIN_BORROW, max(0.0, left - left_bound))
        needs = []
        for line in block:
            text = self._text_of(line)
            natural = self._fonts.measure(
                text, line.size, line.serif, line.bold, line.italic
            )
            if line.align == "left":
                available = limit - line.left_x
            elif line.align == "right":
                available = (right - left) + left_room
            else:  # center: expand symmetrically within available clearance
                sym_room = min(left_room, right_room)
                available = (right - left) + sym_room
            needs.append(min(1.0, available / natural) if natural > 0 else 1.0)
        return needs

    def _scale_from_needs(self, needs: list[float]) -> float:
        if not needs:
            return 1.0
        ordered = sorted(needs)
        index = max(0, min(len(ordered) - 1, int(self.size_fidelity * len(ordered))))
        return max(_SIZE_FLOOR, min(1.0, ordered[index] / _CONDENSE_SOFT))

    def _block_scale(
        self,
        block: list[Line],
        content: PageContent,
        all_blocks: list[list[Line]] | None = None,
    ) -> float:
        """One font scale for the block, from the size-fidelity quantile."""
        return self._scale_from_needs(self._width_needs(block, content, all_blocks))

    @staticmethod
    def _text_of(line: Line) -> str:
        return line.translated if line.translated is not None else line.text

    # --------------------------------------------------------- prose re-wrap
    @staticmethod
    def _is_prose_paragraph(block: list[Line]) -> bool:
        """True when ``block`` is a genuine wrapped prose paragraph that should
        be re-wrapped at one uniform font size rather than locked line-by-line.

        Deliberately returns False for poetry/verse (ragged right edge), bullet
        lists, headings, tables, mixed-style blocks, and synthetic single-word
        test fixtures.
        """
        if len(block) < 2:
            return False
        if not all(ln.align == "left" for ln in block):
            return False

        # Uniform style & font size across the paragraph.
        first = block[0]
        if any(
            ln.serif != first.serif
            or ln.bold != first.bold
            or ln.italic != first.italic
            or abs(ln.size - first.size) > 0.5
            for ln in block[1:]
        ):
            return False

        # Guard against bullet/numbered lists and synthetic fixtures.
        if any(_LIST_ITEM_RE.match(ln.text) for ln in block[1:]):
            return False
        if any(len(ln.text.split()) < 3 for ln in block[:-1]):
            return False

        body_left = min(ln.left_x for ln in block[1:])
        right = max(ln.right_x for ln in block)
        col_w = right - body_left
        if col_w < 8.0 * first.size:
            return False

        # Non-first lines must share a consistent left edge (not an indented list/table).
        if any(abs(ln.left_x - body_left) > 4.0 for ln in block[1:]):
            return False

        # Non-final source lines must actually fill out near the right margin
        # (wrapped prose), not stop early like poetry/verse or TOC entries.
        filled = sum(1 for ln in block[:-1] if ln.right_x >= right - 0.18 * col_w)
        return filled >= 0.8 * (len(block) - 1)

    @staticmethod
    def _is_source_justified(block: list[Line]) -> bool:
        """True when non-final source lines share a crisp right edge."""
        non_final = block[:-1]
        if not non_final:
            return False
        right = max(ln.right_x for ln in block)
        if len(non_final) == 1:
            return non_final[0].right_x >= right - 4.0
        return statistics.pstdev([ln.right_x for ln in non_final]) <= 4.0

    @staticmethod
    def _join_paragraph(lines: list[str]) -> str:
        """Join translated lines of a paragraph into one clean prose string."""
        parts: list[str] = []
        for raw in lines:
            piece = raw.strip()
            if not piece:
                continue
            if (
                parts
                and parts[-1].endswith("-")
                and len(parts[-1]) >= 2
                and parts[-1][-2].isalpha()
                and piece[0].islower()
            ):
                parts[-1] = parts[-1][:-1] + piece
            else:
                parts.append(piece)
        return " ".join(parts)

    def _wrap_words(
        self,
        words: list[str],
        slot_widths: list[float],
        fontsize: float,
        condense: float,
        serif: bool,
        bold: bool,
        italic: bool,
    ) -> list[str] | None:
        """Greedy word wrap into ``len(slot_widths)`` slots, or None if it overflows."""
        wrapped: list[str] = []
        idx = 0
        n_words = len(words)
        for max_w in slot_widths:
            if idx >= n_words:
                break
            line = words[idx]
            idx += 1
            if (
                self._fonts.measure(line, fontsize, serif, bold, italic) * condense
                > max_w
            ):
                return None
            while idx < n_words:
                cand = f"{line} {words[idx]}"
                if (
                    self._fonts.measure(cand, fontsize, serif, bold, italic) * condense
                    <= max_w
                ):
                    line = cand
                    idx += 1
                else:
                    break
            wrapped.append(line)
        return wrapped if idx == n_words else None

    def _fit_prose_paragraph(
        self,
        text: str,
        slot_widths: list[float],
        source_size: float,
        serif: bool,
        bold: bool,
        italic: bool,
    ) -> tuple[list[str], float, float]:
        """Find the largest uniform (fontsize, condense) that wraps ``text``
        cleanly into ``slot_widths``."""
        words = text.split()
        if not words:
            return [], source_size, 1.0

        # Prefer full source font size with no or minimal horizontal condensing.
        for condense in (1.0, 0.96, _CONDENSE_SOFT):
            wrapped = self._wrap_words(
                words, slot_widths, source_size, condense, serif, bold, italic
            )
            if wrapped is not None:
                return wrapped, source_size, condense

        # Otherwise binary-search the largest uniform font size at gentle
        # condensing (_CONDENSE_SOFT) that fits all N lines cleanly.
        condense = _CONDENSE_SOFT
        lo, hi = MIN_FONT_SIZE, source_size
        best_wrapped: list[str] | None = None
        best_size = MIN_FONT_SIZE
        for _ in range(18):
            mid = (lo + hi) / 2.0
            wrapped = self._wrap_words(
                words, slot_widths, mid, condense, serif, bold, italic
            )
            if wrapped is not None:
                best_wrapped = wrapped
                best_size = mid
                lo = mid
            else:
                hi = mid

        if best_wrapped is not None:
            return best_wrapped, best_size, condense

        # Extreme fallback: force into the available slots at MIN_FONT_SIZE.
        n = len(slot_widths)
        chunk = max(1, (len(words) + n - 1) // n)
        forced = [
            " ".join(words[i : i + chunk])
            for i in range(0, len(words), chunk)
        ]
        if len(forced) > n:
            forced[n - 1] = " ".join(forced[n - 1 :])
            forced = forced[:n]
        return forced, MIN_FONT_SIZE, _CONDENSE_HARD

    def _plan_prose_block(
        self,
        block: list[Line],
        content: PageContent,
        sampler: "_BackgroundSampler",
        offset_x: float,
        *,
        all_blocks: list[list[Line]] | None = None,
        image_rects: list[pymupdf.Rect] | None = None,
        has_invisible_text: bool = False,
    ) -> list["_LineOp"]:
        """Plan a uniform, bounded, optionally justified prose paragraph."""
        left_bound, right_bound = self._horizontal_bounds(block, content, all_blocks)
        body_left = min(ln.left_x for ln in block[1:])
        right = max(ln.right_x for ln in block)
        # Keep the right edge crisp on justified blocks; borrow a sliver only if
        # there is safe horizontal clearance.
        justified = self._is_source_justified(block)
        max_right = min(content.width - 1.0, right_bound)
        target_right = right if justified else min(max_right, right + min(_MARGIN_BORROW, max(0.0, max_right - right)))

        slot_lefts = [block[0].left_x] + [body_left] * (len(block) - 1)
        slot_widths = [max(10.0, target_right - sx) for sx in slot_lefts]

        first = block[0]
        paragraph_text = self._join_paragraph([self._text_of(ln) for ln in block])
        wrapped, fontsize, condense = self._fit_prose_paragraph(
            paragraph_text,
            slot_widths,
            first.size,
            first.serif,
            first.bold,
            first.italic,
        )

        ops: list[_LineOp] = []
        n_wrapped = len(wrapped)
        for i, line in enumerate(block):
            bg = sampler.sample(line.bbox)
            src_rect = pymupdf.Rect(line.bbox)
            text_rect = pymupdf.Rect(
                line.bbox[0] + offset_x,
                line.bbox[1],
                line.bbox[2] + offset_x,
                line.bbox[3],
            )
            mask = pymupdf.Rect(
                line.bbox[0] - _MASK_PAD_X + offset_x,
                line.bbox[1] - _MASK_PAD_Y,
                line.bbox[2] + _MASK_PAD_X + offset_x,
                line.bbox[3] + _MASK_PAD_Y,
            )
            needs_opaque_mask = has_invisible_text or any(
                img.intersects(src_rect) for img in (image_rects or ())
            )

            text = wrapped[i] if i < n_wrapped else ""
            fontname = self._fonts.face_for(
                text, line.serif, line.bold, line.italic
            )
            start_x = max(slot_lefts[i] + offset_x, offset_x + max(1.0, left_bound))
            line_justify = justified and i < n_wrapped - 1 and len(text.split()) >= 2
            line_target_w = (offset_x + target_right - start_x) if line_justify else 0.0

            # Final safety clamp if forced fallback still exceeds max_right.
            line_fontsize = fontsize
            if text:
                w = (
                    self._fonts.measure(
                        text, line_fontsize, line.serif, line.bold, line.italic
                    )
                    * condense
                )
                if start_x + w > offset_x + max_right:
                    room = max(1.0, offset_x + max_right - start_x)
                    line_fontsize = max(MIN_FONT_SIZE, line_fontsize * (room / w))
                    line_justify = False
                    line_target_w = 0.0

            ops.append(_LineOp(
                text=text,
                point=pymupdf.Point(start_x, line.baseline_y),
                fontsize=line_fontsize,
                serif=line.serif,
                bold=line.bold,
                italic=line.italic,
                fontname=fontname,
                color=self._text_color(bg, line.color),
                text_rect=text_rect,
                mask=mask,
                needs_opaque_mask=needs_opaque_mask,
                bg=bg,
                condense=condense,
                justify_width=line_target_w,
            ))
        return ops

    # ------------------------------------------------------------------ lines
    def _plan_block(
        self,
        block: list[Line],
        content: PageContent,
        sampler: "_BackgroundSampler",
        offset_x: float,
        *,
        all_blocks: list[list[Line]] | None = None,
        image_rects: list[pymupdf.Rect] | None = None,
        has_invisible_text: bool = False,
    ) -> list["_LineOp"]:
        if self._is_prose_paragraph(block):
            return self._plan_prose_block(
                block,
                content,
                sampler,
                offset_x,
                all_blocks=all_blocks,
                image_rects=image_rects,
                has_invisible_text=has_invisible_text,
            )

        left, right, _limit = self._block_extent(block, content, all_blocks)
        left_bound, right_bound = self._horizontal_bounds(block, content, all_blocks)
        needs = self._width_needs(block, content, all_blocks)
        scale = self._scale_from_needs(needs)
        ops: list[_LineOp] = []

        for line, need in zip(block, needs):
            text = self._text_of(line)
            if not text.strip():
                continue

            line_scale = scale
            condense = min(1.0, need / line_scale) if line_scale > 0 else 1.0
            if condense < _CONDENSE_HARD:
                # Condensing alone cannot absorb it; this one line gives up size.
                condense = _CONDENSE_HARD
                line_scale = max(_LINE_FLOOR, need / _CONDENSE_HARD)

            fontname = self._fonts.face_for(
                text, line.serif, line.bold, line.italic
            )
            fontsize = max(MIN_FONT_SIZE, line.size * line_scale)
            width = (
                self._fonts.measure(
                    text, fontsize, line.serif, line.bold, line.italic
                )
                * condense
            )

            bg = sampler.sample(line.bbox)
            src_rect = pymupdf.Rect(line.bbox)
            text_rect = pymupdf.Rect(
                line.bbox[0] + offset_x,
                line.bbox[1],
                line.bbox[2] + offset_x,
                line.bbox[3],
            )
            mask = pymupdf.Rect(
                line.bbox[0] - _MASK_PAD_X + offset_x,
                line.bbox[1] - _MASK_PAD_Y,
                line.bbox[2] + _MASK_PAD_X + offset_x,
                line.bbox[3] + _MASK_PAD_Y,
            )
            needs_opaque_mask = has_invisible_text or any(
                img.intersects(src_rect) for img in (image_rects or ())
            )

            if line.align == "right":
                start_x = right + offset_x - width
            elif line.align == "center":
                start_x = (left + right) / 2.0 + offset_x - width / 2.0
            else:
                start_x = line.left_x + offset_x

            # Never start before this half of the sheet (or an adjacent left
            # column) -- that is what used to draw a translation across the
            # pristine original.
            min_x = offset_x + max(1.0, left_bound)
            start_x = max(start_x, min_x)

            # Staying within the sheet (and clear of any adjacent right column)
            # outranks the readability floor: an extreme line shrinks past it
            # rather than running off the sheet or across another column.
            max_right = offset_x + min(content.width - 1.0, right_bound)
            if start_x + width > max_right:
                room = max(1.0, max_right - start_x)
                shrink = room / width
                fontsize = max(MIN_FONT_SIZE, fontsize * shrink)
                width = (
                    self._fonts.measure(
                        text, fontsize, line.serif, line.bold, line.italic
                    )
                    * condense
                )

            ops.append(_LineOp(
                text=text,
                point=pymupdf.Point(start_x, line.baseline_y),
                fontsize=fontsize,
                serif=line.serif,
                bold=line.bold,
                italic=line.italic,
                fontname=fontname,
                color=self._text_color(bg, line.color),
                text_rect=text_rect,
                mask=mask,
                needs_opaque_mask=needs_opaque_mask,
                bg=bg,
                condense=condense,
            ))
        return ops

    def _draw(self, page: pymupdf.Page, op: "_LineOp") -> None:
        self._fonts.warn_missing_glyphs(op.text, op.fontname)
        if op.justify_width > 0:
            if self._draw_justified(page, op):
                return
        self._draw_run(page, op.point, op.text, op)

    def _draw_justified(self, page: pymupdf.Page, op: "_LineOp") -> bool:
        """Distribute extra inter-word space across a non-final justified line."""
        words = op.text.split()
        if len(words) < 2:
            return False
        word_widths = [
            self._fonts.measure(w, op.fontsize, op.serif, op.bold, op.italic) * op.condense
            for w in words
        ]
        natural_space = (
            self._fonts.measure(" ", op.fontsize, op.serif, op.bold, op.italic) * op.condense
        )
        total_words_w = sum(word_widths)
        gaps = len(words) - 1
        natural_total = total_words_w + natural_space * gaps
        extra = op.justify_width - natural_total
        # Only justify when the line already fills most of the measure and extra
        # spacing stays visually natural (avoid giant rivers of white space).
        if extra <= 0.5 or natural_total < 0.65 * op.justify_width:
            return False
        gap_w = natural_space + extra / gaps
        if gap_w > op.fontsize * 1.15:
            return False

        x = op.point.x
        y = op.point.y
        for word, ww in zip(words, word_widths):
            self._draw_run(page, pymupdf.Point(x, y), word, op)
            x += ww + gap_w
        return True

    def _draw_run(
        self,
        page: pymupdf.Page,
        point: pymupdf.Point,
        text: str,
        op: "_LineOp",
    ) -> None:
        morph = (
            (point, pymupdf.Matrix(op.condense, 1.0))
            if op.condense < 0.999 else None
        )
        try:
            page.insert_text(
                point,
                text,
                fontname=op.fontname,
                fontsize=op.fontsize,
                color=op.color,
                # Width-only transform: the glyphs narrow, their height does not.
                morph=morph,
            )
            return
        except Exception as exc:  # noqa: BLE001
            if morph is not None:
                try:
                    page.insert_text(
                        point,
                        text,
                        fontname=op.fontname,
                        fontsize=op.fontsize,
                        color=op.color,
                    )
                    return
                except Exception:  # noqa: BLE001
                    pass
            logger.warning("insert_text failed for %r: %s", text[:40], exc)

    # ------------------------------------------------------------------ colour
    @staticmethod
    def _text_color(bg: tuple[float, float, float], color_int: int) -> tuple[float, float, float]:
        orig = _raw_rgb(color_int)
        bg_lum = _luminance(bg)
        if abs(_luminance(orig) - bg_lum) >= _CONTRAST_MIN:
            return orig
        return (0.0, 0.0, 0.0) if bg_lum > 0.5 else (1.0, 1.0, 1.0)


class _LineOp:
    """A resolved draw operation: where to redact/mask and what text to stamp."""

    __slots__ = (
        "text", "point", "fontsize", "serif", "bold", "italic", "fontname",
        "color", "text_rect", "mask", "needs_opaque_mask", "bg", "condense",
        "justify_width",
    )

    def __init__(
        self,
        *,
        text,
        point,
        fontsize,
        serif,
        bold=False,
        italic=False,
        fontname,
        color,
        text_rect,
        mask,
        needs_opaque_mask,
        bg,
        condense=1.0,
        justify_width=0.0,
    ) -> None:
        self.text = text
        self.point = point
        self.fontsize = fontsize
        self.serif = serif
        self.bold = bold
        self.italic = italic
        self.fontname = fontname
        self.color = color
        self.text_rect = text_rect
        self.mask = mask
        self.needs_opaque_mask = needs_opaque_mask
        self.bg = bg
        self.condense = condense
        self.justify_width = justify_width


class _BackgroundSampler:
    """Samples the original page's local background colour around a text box.

    The page is rasterised once; for a given line we read pixels just above and
    below the box (the inter-line gap, almost always background) and take the
    median, which is robust to stray ink.
    """

    def __init__(self, page: pymupdf.Page, zoom: float = _SAMPLE_ZOOM) -> None:
        self._zoom = zoom
        self._pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)

    def sample(self, bbox: BBox) -> tuple[float, float, float]:
        x0, y0, x1, y1 = bbox
        ys = [y0 - 2.0, y0 - 1.0, y1 + 1.0, y1 + 2.0]
        xs = [x0 + (x1 - x0) * t for t in (0.1, 0.3, 0.5, 0.7, 0.9)]
        samples: list[tuple[int, int, int]] = []
        for py in ys:
            for px in xs:
                rgb = self._read(px, py)
                if rgb is not None:
                    samples.append(rgb)
        if not samples:
            return (1.0, 1.0, 1.0)  # assume white if we couldn't sample
        samples.sort(key=lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
        r, g, b = samples[len(samples) // 2]
        return (r / 255.0, g / 255.0, b / 255.0)

    def _read(self, x: float, y: float) -> tuple[int, int, int] | None:
        px = int(x * self._zoom)
        py = int(y * self._zoom)
        if px < 0 or py < 0 or px >= self._pix.width or py >= self._pix.height:
            return None
        try:
            return self._pix.pixel(px, py)
        except Exception:  # noqa: BLE001
            return None


def _raw_rgb(color_int: int) -> tuple[float, float, float]:
    """Packed sRGB int -> (r, g, b) floats."""
    b = (color_int & 255) / 255.0
    g = ((color_int >> 8) & 255) / 255.0
    r = ((color_int >> 16) & 255) / 255.0
    return (r, g, b)


def _luminance(rgb: tuple[float, float, float]) -> float:
    return rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114
