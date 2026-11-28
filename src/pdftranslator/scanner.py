"""Extract and structure page content for translation.

Each PyMuPDF "line" (a baseline-grouped run inside a block) becomes one
translation unit. Using PyMuPDF's own line grouping — rather than re-clustering
spans by Y across the whole page — keeps the original line count and prevents
distinct blocks (e.g. a centered title and the first body line) from being
merged, which was a real bug in the earlier code.
"""

from __future__ import annotations

import logging
import statistics
from collections import Counter

import pymupdf

from .models import BBox, Line, PageContent, Span

logger = logging.getLogger(__name__)

# Span flag bits (PyMuPDF).
_FLAG_ITALIC = 1 << 1
_FLAG_SERIF = 1 << 2
_FLAG_BOLD = 1 << 4

_SCANNED_CHAR_THRESHOLD = 50
_MARGIN = 50.0  # points; page-number detection band at top/bottom
_PAGE_NUM_MAX_LEN = 4
_BASELINE_TOL = 4.0  # points; fragments within this share one visual line

# Paragraph grouping. Lines belong together when they are the same size, follow
# one another closely, and overlap horizontally. Derived from geometry rather
# than PyMuPDF's block numbering, which is a parser detail: 1.28 splits the same
# text into roughly 2.2x more blocks than 1.27, which moved the rendering with it.
_BLOCK_SIZE_TOL = 0.35   # points of font-size difference tolerated within a block
_BLOCK_GAP_FACTOR = 2.2  # max baseline gap, as a multiple of the font size
_EDGE_TOL = 2.5          # points; spread below this counts as a shared edge
_RAGGED_EDGE = 6.0       # points; spread above this counts as a genuinely ragged edge
_CENTRE_TOL = 4.0        # points; spread of line midpoints for a centred block


class DocumentScanner:
    """Turns a ``pymupdf.Page`` into a :class:`PageContent`."""

    def is_scanned(self, page: pymupdf.Page) -> bool:
        return len(page.get_text().strip()) < _SCANNED_CHAR_THRESHOLD and bool(
            page.get_images()
        )

    def extract(self, page: pymupdf.Page, page_index: int) -> PageContent:
        width, height = page.rect.width, page.rect.height
        raw = page.get_text(
            "dict",
            flags=pymupdf.TEXT_PRESERVE_LIGATURES | pymupdf.TEXT_PRESERVE_WHITESPACE,
        )

        frozen: list[Span] = []
        lines: list[Line] = []

        for block in raw.get("blocks", []):
            if block.get("type") != 0:  # not a text block
                continue
            block_index = block.get("number", 0)
            for raw_line in block.get("lines", []):
                line = self._build_line(raw_line, width, height, frozen, block_index)
                if line is not None:
                    lines.append(line)

        # PyMuPDF (and OCR layers especially) often split a single justified line
        # into one "line" per word when inter-word gaps are wide. Reassemble
        # fragments that share a baseline into one visual line before translating.
        lines = self._merge_baseline_fragments(lines)

        text_left, text_right = self._text_column(lines, width)
        blocks = self._order_blocks(self._group_blocks(lines))
        ordered_lines: list[Line] = []
        for index, block in enumerate(blocks):
            align = self._block_alignment(block, text_left, text_right)
            for line in block:
                line.block_index = index
                line.align = align
                ordered_lines.append(line)
        lines = ordered_lines

        return PageContent(
            page_index=page_index,
            width=width,
            height=height,
            frozen_spans=frozen,
            lines=lines,
            text_left=text_left,
            text_right=text_right,
            is_scanned=self.is_scanned(page),
        )

    # ------------------------------------------------------------------ lines
    def _build_line(
        self,
        raw_line: dict,
        page_w: float,
        page_h: float,
        frozen: list[Span],
        block_index: int,
    ) -> Line | None:
        dir_vec = raw_line.get("dir", (1.0, 0.0))
        is_horizontal = 0.9 <= dir_vec[0] <= 1.1 and -0.1 <= dir_vec[1] <= 0.1

        spans: list[Span] = []
        # Some OCR layers store each inter-word space as its own span. Those
        # spans are dropped, but the word break they mark must survive in the
        # line text, or the model receives "WordsRunTogether".
        pieces: list[str] = []
        pending_space = False
        for raw_span in raw_line.get("spans", []):
            text = raw_span["text"]
            if not text.strip():
                pending_space = bool(spans)
                continue
            if pending_space and not pieces[-1][-1:].isspace() and not text[:1].isspace():
                pieces.append(" ")
            pending_space = False
            pieces.append(text)
            span = Span(
                text=text,
                bbox=tuple(raw_span["bbox"]),
                origin=tuple(raw_span.get("origin", raw_span["bbox"][:2])),
                size=float(raw_span["size"]),
                color=int(raw_span["color"]),
                flags=int(raw_span["flags"]),
                font=raw_span["font"],
            )
            spans.append(span)

        if not spans:
            return None

        full_text = "".join(pieces).strip()
        if not full_text:
            return None

        bbox: BBox = (
            min(s.bbox[0] for s in spans),
            min(s.bbox[1] for s in spans),
            max(s.bbox[2] for s in spans),
            max(s.bbox[3] for s in spans),
        )

        # Freeze non-translatable lines (page numbers, lone punctuation, vertical
        # text). They are rendered verbatim at their original position.
        if (not is_horizontal) or self._is_frozen(full_text, bbox, page_h):
            frozen.extend(spans)
            return None

        dominant = self._dominant_span(spans)
        return Line(
            spans=spans,
            text=full_text,
            bbox=bbox,
            baseline_y=float(spans[0].origin[1]),
            left_x=bbox[0],
            right_x=bbox[2],
            size=dominant.size,
            serif=self._is_serif(dominant),
            bold=self._is_bold(dominant),
            italic=self._is_italic(dominant),
            color=dominant.color,
            align="left",  # refined later once the text column is known
            block_index=block_index,
            rotation=0,
        )

    def _merge_baseline_fragments(self, lines: list[Line]) -> list[Line]:
        """Merge line fragments that share a baseline into single visual lines.

        Fragments are first bucketed into vertical baseline bands within
        ``_BASELINE_TOL``, then sorted strictly left-to-right within each band
        before testing horizontal gaps. Sorting by ``left_x`` per band prevents
        sub-point Y jitter in multi-column or OCR pages from placing a right-
        column fragment before a left-column one (which produced a negative gap
        and merged unrelated columns).
        """
        if len(lines) <= 1:
            return lines

        by_y = sorted(lines, key=lambda ln: (ln.baseline_y, ln.left_x))
        bands: list[list[Line]] = [[by_y[0]]]
        for ln in by_y[1:]:
            if abs(ln.baseline_y - bands[-1][0].baseline_y) <= _BASELINE_TOL:
                bands[-1].append(ln)
            else:
                bands.append([ln])

        groups: list[list[Line]] = []
        for band in bands:
            band.sort(key=lambda ln: (ln.left_x, ln.right_x))
            row = [band[0]]
            row_right = band[0].right_x
            for ln in band[1:]:
                gap = ln.left_x - row_right
                max_gap = 3.0 * max(ln.size, row[-1].size)  # column gaps are larger
                if gap <= max_gap:
                    row.append(ln)
                    row_right = max(row_right, ln.right_x)
                else:
                    groups.append(row)
                    row = [ln]
                    row_right = ln.right_x
            groups.append(row)

        merged = [self._merge_group(g) for g in groups]
        merged.sort(key=lambda ln: (ln.baseline_y, ln.left_x))
        return merged

    def _merge_group(self, group: list[Line]) -> Line:
        if len(group) == 1:
            return group[0]
        group.sort(key=lambda ln: ln.left_x)
        spans = [s for ln in group for s in ln.spans]
        text = " ".join(ln.text for ln in group).strip()
        bbox: BBox = (
            min(ln.bbox[0] for ln in group),
            min(ln.bbox[1] for ln in group),
            max(ln.bbox[2] for ln in group),
            max(ln.bbox[3] for ln in group),
        )
        dominant = self._dominant_span(spans)
        return Line(
            spans=spans,
            text=text,
            bbox=bbox,
            baseline_y=min(ln.baseline_y for ln in group),
            left_x=bbox[0],
            right_x=bbox[2],
            size=dominant.size,
            serif=self._is_serif(dominant),
            bold=self._is_bold(dominant),
            italic=self._is_italic(dominant),
            color=dominant.color,
            align="left",
            block_index=group[0].block_index,
            rotation=0,
        )

    # ----------------------------------------------------------------- blocks
    @staticmethod
    def _group_blocks(lines: list[Line]) -> list[list[Line]]:
        """Group lines into paragraphs by geometry alone.

        Matches each line against the nearest horizontally overlapping open
        block (not just the single most recent line globally), so multi-column
        paragraphs stay intact rather than fracturing into one-line blocks.
        Starts a new block at paragraph boundaries: bold transitions, first-line
        indents, or after a visibly short paragraph-ending line.
        """
        if not lines:
            return []
        ordered = sorted(lines, key=lambda ln: (ln.baseline_y, ln.left_x))
        blocks: list[list[Line]] = [[ordered[0]]]
        for line in ordered[1:]:
            best_block: list[Line] | None = None
            best_key: tuple[float, float] | None = None
            for block in reversed(blocks):
                previous = block[-1]
                gap = line.baseline_y - previous.baseline_y
                if gap <= 0:
                    continue
                if abs(line.size - previous.size) >= _BLOCK_SIZE_TOL:
                    continue
                if line.bold != previous.bold:
                    continue
                if gap > _BLOCK_GAP_FACTOR * max(line.size, previous.size):
                    continue
                overlap = (
                    min(line.right_x, previous.right_x)
                    - max(line.left_x, previous.left_x)
                )
                if overlap <= 0:
                    continue
                if DocumentScanner._starts_new_paragraph(block, line):
                    continue
                key = (gap, -overlap)
                if best_key is None or key < best_key:
                    best_key = key
                    best_block = block
            if best_block is not None:
                best_block.append(line)
            else:
                blocks.append([line])
        return blocks

    @staticmethod
    def _starts_new_paragraph(block: list[Line], line: Line) -> bool:
        """Detect a paragraph break inside a visually contiguous column."""
        previous = block[-1]
        block_left = min(ln.left_x for ln in block)
        block_right = max(ln.right_x for ln in block)
        prev_mid = (previous.left_x + previous.right_x) / 2.0
        line_mid = (line.left_x + line.right_x) / 2.0
        is_centred_step = (
            abs(line_mid - prev_mid) <= _CENTRE_TOL
            and line.right_x < previous.right_x - _EDGE_TOL
        )

        # 1. First-line indent: steps rightward from the paragraph's left margin
        #    while continuing near the right margin (not a centred line, and not
        #    a hanging indent continuing a numbered footnote or bullet item).
        indent = line.left_x - block_left
        hanging_note = (
            len(block) == 1
            and bool(previous.text)
            and (previous.text[0].isdigit() or previous.text[0] in "-•*▪◦–—")
        )
        if (
            not is_centred_step
            and not hanging_note
            and indent >= max(6.0, 0.55 * line.size)
            and abs(previous.left_x - block_left) <= _EDGE_TOL
        ):
            return True

        # 2. Short paragraph-ending line: previous line ended well short of the
        #    block's established right edge (at least one full-width line above).
        if (
            len(block) >= 2
            and not is_centred_step
            and (block_right - block_left) > 8.0 * previous.size
            and previous.right_x < block_right - max(24.0, 3.0 * previous.size)
        ):
            return True

        return False

    @staticmethod
    def _order_blocks(blocks: list[list[Line]]) -> list[list[Line]]:
        """Order blocks in natural reading order (top-to-bottom within columns,
        left-to-right across vertically overlapping columns).

        On single-column pages, where blocks do not overlap vertically, this
        reduces identically to top-to-bottom order.
        """
        n = len(blocks)
        if n <= 1:
            return blocks

        # Precompute block extents: (x0, y0, x1, y1, first_baseline_y, first_left_x)
        extents = [
            (
                min(ln.left_x for ln in b),
                min(ln.bbox[1] for ln in b),
                max(ln.right_x for ln in b),
                max(ln.bbox[3] for ln in b),
                b[0].baseline_y,
                b[0].left_x,
            )
            for b in blocks
        ]

        # Build a precedence DAG:
        # - Horizontally overlapping blocks are ordered top-to-bottom.
        # - Vertically overlapping, horizontally disjoint blocks are ordered left-to-right.
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        for i in range(n):
            xi0, yi0, xi1, yi1, bi_y, bi_x = extents[i]
            for j in range(i + 1, n):
                xj0, yj0, xj1, yj1, bj_y, bj_x = extents[j]
                h_overlap = min(xi1, xj1) > max(xi0, xj0)
                v_overlap = min(yi1, yj1) > max(yi0, yj0)
                if h_overlap:
                    if (bi_y, bi_x) <= (bj_y, bj_x):
                        adj[i].append(j)
                        indeg[j] += 1
                    else:
                        adj[j].append(i)
                        indeg[i] += 1
                elif v_overlap:
                    if xi0 <= xj0:
                        adj[i].append(j)
                        indeg[j] += 1
                    else:
                        adj[j].append(i)
                        indeg[i] += 1

        import heapq

        ready = [(extents[i][4], extents[i][5], i) for i in range(n) if indeg[i] == 0]
        heapq.heapify(ready)
        result_idx: list[int] = []
        while ready:
            _, _, u = heapq.heappop(ready)
            result_idx.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(ready, (extents[v][4], extents[v][5], v))

        if len(result_idx) < n:
            # Break any pathological geometric cycle deterministically by (y, x).
            seen = set(result_idx)
            rest = sorted(
                (i for i in range(n) if i not in seen),
                key=lambda i: (extents[i][4], extents[i][5]),
            )
            result_idx.extend(rest)

        return [blocks[i] for i in result_idx]

    def _block_alignment(
        self, block: list[Line], text_left: float, text_right: float
    ) -> str:
        """One alignment for the whole block, taken from its shared edges.

        A block whose lines start at the same x is left aligned however far that
        edge sits from the page margin -- an indented footnote block is still
        left aligned. Deciding this per line instead made an indented justified
        block look centred, because each line has a left gap and a full-measure
        line's midpoint lies near the column midpoint.
        """
        if len(block) == 1:
            return self._alignment(block[0], text_left, text_right)

        left_spread = statistics.pstdev([ln.left_x for ln in block])
        if left_spread <= _EDGE_TOL:
            return "left"

        # A justified paragraph with a standard first-line indent has a single
        # indented first line while lines 2..N share one crisp left edge. Check
        # the body lines so it is never mistaken for a right-aligned block.
        if len(block) >= 3:
            body_left_spread = statistics.pstdev([ln.left_x for ln in block[1:]])
            if body_left_spread <= _EDGE_TOL and block[0].left_x > block[1].left_x:
                return "left"
        elif len(block) == 2:
            indent = block[0].left_x - block[1].left_x
            if (
                0 < indent <= max(36.0, block[0].size * 3.5)
                and abs(block[1].left_x - text_left) <= _EDGE_TOL * 2
            ):
                return "left"

        right_spread = statistics.pstdev([ln.right_x for ln in block])
        if right_spread <= _EDGE_TOL and left_spread > _RAGGED_EDGE:
            return "right"
        centres = [(ln.left_x + ln.right_x) / 2.0 for ln in block]
        if statistics.pstdev(centres) <= _CENTRE_TOL and left_spread > _RAGGED_EDGE:
            return "center"
        return "left"

    @staticmethod
    def _dominant_span(spans: list[Span]) -> Span:
        """The span that visually dominates the line (most characters)."""
        return max(spans, key=lambda s: len(s.text.strip()))

    @staticmethod
    def _is_serif(span: Span) -> bool:
        if span.flags & _FLAG_SERIF:
            return True
        low = span.font.lower()
        return "serif" in low or "times" in low or "georgia" in low or "roman" in low

    @staticmethod
    def _is_bold(span: Span) -> bool:
        if span.flags & _FLAG_BOLD:
            return True
        low = span.font.lower()
        return "bold" in low or "black" in low or "heavy" in low

    @staticmethod
    def _is_italic(span: Span) -> bool:
        if span.flags & _FLAG_ITALIC:
            return True
        low = span.font.lower()
        return "italic" in low or "oblique" in low or "slanted" in low

    def _is_frozen(self, text: str, bbox: BBox, page_h: float) -> bool:
        stripped = text.strip()
        if len(stripped) == 1 and not stripped.isalnum():
            return True
        in_top = bbox[1] < _MARGIN
        in_bottom = bbox[3] > (page_h - _MARGIN)
        if (in_top or in_bottom) and stripped.isdigit() and len(stripped) <= _PAGE_NUM_MAX_LEN:
            return True
        return False

    # ------------------------------------------------------------- alignment
    @staticmethod
    def _text_column(lines: list[Line], page_w: float) -> tuple[float, float]:
        """Estimate the page's text column edges from the body lines.

        Use a representative (modal-ish) left edge and the widest right edge so a
        single indented or centered line does not skew the column.
        """
        if not lines:
            return 0.0, page_w
        lefts = sorted(line.left_x for line in lines)
        rights = sorted(line.right_x for line in lines)
        # 10th percentile left, 90th percentile right -> robust body column.
        left = lefts[len(lefts) // 10]
        right = rights[-(max(1, len(rights) // 10))]
        return left, right

    @staticmethod
    def _alignment(line: Line, text_left: float, text_right: float) -> str:
        col_width = max(1.0, text_right - text_left)
        tol = max(4.0, col_width * 0.04)
        left_gap = line.left_x - text_left
        right_gap = text_right - line.right_x

        # Lines that start at (or near) the left margin are left-aligned body
        # text. A small positive left_gap is just a paragraph first-line indent,
        # NOT right-alignment — so require a *large* left gap before calling a
        # line right-aligned.
        center = (text_left + text_right) / 2.0
        line_center = (line.left_x + line.right_x) / 2.0
        if (
            left_gap > tol
            and right_gap > tol
            and abs(line_center - center) <= tol * 2
        ):
            return "center"
        if right_gap <= tol and left_gap > col_width * 0.30:
            return "right"
        return "left"

