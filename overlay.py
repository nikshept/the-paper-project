"""
Overlay -- takes an already-finished PDF (the researcher's real content,
untouched) and produces a new PDF with: the original content uniformly
scaled (independent of the marker margins -- see _content_target_rect),
plus corner markers and a per-page QR positioned using those margins.

Why a NEW page is composed rather than drawing onto the original: the
"scale the whole content" requirement can't be done by drawing more on
top of an existing page -- the existing content has to be re-embedded
as a scaled object. PyMuPDF's Page.show_pdf_page() does exactly this:
it places another PDF page's content, as a vector object, scaled to fit
a target rectangle, moving text position/size/everything together as
one unit -- exactly what's needed here.

Every output page is A4 portrait. It holds sheets_per_page copies of
the source page, stacked top to bottom with a dashed cut line between
them; each copy gets its own corner markers and its own QR.

QR data format: "{tracking_code}-P{page_num}" -- distinct per page.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import pymupdf
import qrcode


# ================================================================ CONFIG =

@dataclass
class OverlayConfig:
    # --- content scaling (fully independent of the margins below) ---
    content_scale: float = 1.0    # fraction of the full page the original content is
                                   # scaled to, centered on the page's own center. Not
                                   # affected by left_x/right_x/top_y/bottom_y at all.

    # --- marker margins -- position markers/QR ONLY, never content ---
    left_x: float = 28            # pt inset from the left edge
    right_x: float = 28           # pt inset from the right edge
    top_y: float = 28             # pt inset from the top edge
    bottom_y: float = 38          # pt inset from the bottom edge -- kept larger
                                   # by default; printers need more clearance
                                   # at the bottom edge (paper-transport mechanics)

    marker_size: float = 28       # pt, width/height of each corner marker
    marker_image_paths: dict = field(default_factory=lambda: {
        0: "assets/aruco_markers/aruco_0.png",  # top-left
        1: "assets/aruco_markers/aruco_1.png",  # top-right
        2: "assets/aruco_markers/aruco_2.png",  # bottom-right
        3: "assets/aruco_markers/aruco_3.png",  # bottom-left
    })  # if any of these four files is missing, ALL corners fall back to
        # drawn vector brackets instead (not a mix of styles) -- see
        # markers_ready() below
    bracket_arm_length: float = 20   # pt, only used when marker images aren't available

    # --- several sheets on one page, stacked top to bottom in equal strips ---
    sheets_per_page: int = 1

    # --- QR code -- placed inside the marker margins ---
    qr_x: float = 50              # 0-100: 0 = against the left markers, 100 = against the right
    qr_y: float = 100             # 0-100: 0 = against the top markers, 100 = against the bottom
    qr_size: float = 32           # pt
    show_tracking_code_text: bool = True
    qr_text_gap: float = 10        # pt, gap between QR and its adjacent text
    qr_text_ratio: float = 0.12    # text size as a fraction of qr_size (40pt QR -> 12pt text)


A4_WIDTH, A4_HEIGHT = 595.28, 841.89  # pt, every output page is A4 portrait


# splits the A4 page into equal sheets, stacked top to bottom
def _sheet_rects(cfg: OverlayConfig) -> list:
    sheet_h = A4_HEIGHT / cfg.sheets_per_page
    return [pymupdf.Rect(0, i * sheet_h, A4_WIDTH, (i + 1) * sheet_h) for i in range(cfg.sheets_per_page)]


# dashed cut line along the top edge of every sheet except the first
def _draw_cut_lines(page: pymupdf.Page, sheets: list):
    for sheet in sheets[1:]:
        page.draw_line((10, sheet.y0), (A4_WIDTH - 10, sheet.y0), color=(0.5, 0.5, 0.5), width=0.5, dashes="[4 4] 0")


# the rectangle the corner markers sit on: the sheet minus the marker margins
def _marker_box(cfg: OverlayConfig, sheet: pymupdf.Rect) -> pymupdf.Rect:
    return pymupdf.Rect(sheet.x0 + cfg.left_x, sheet.y0 + cfg.top_y,
                        sheet.x1 - cfg.right_x, sheet.y1 - cfg.bottom_y)


# top-left corner of the QR, placed by qr_x / qr_y (0-100) inside the marker box
def resolve_qr_position(cfg: OverlayConfig, sheet: pymupdf.Rect) -> tuple:
    box = _marker_box(cfg, sheet)
    x = box.x0 + (box.width - cfg.qr_size) * cfg.qr_x / 100
    y = box.y0 + (box.height - cfg.qr_size) * cfg.qr_y / 100
    return x, y


# ============================================================== GEOMETRY ==

def _corner_rects(cfg: OverlayConfig, sheet: pymupdf.Rect) -> dict:
    """Four corner marker rects of one sheet.
    PyMuPDF coordinates: origin top-left, y increases downward."""
    box = _marker_box(cfg, sheet)
    M = cfg.marker_size
    return {
        0: pymupdf.Rect(box.x0, box.y0, box.x0 + M, box.y0 + M),
        1: pymupdf.Rect(box.x1 - M, box.y0, box.x1, box.y0 + M),
        2: pymupdf.Rect(box.x1 - M, box.y1 - M, box.x1, box.y1),
        3: pymupdf.Rect(box.x0, box.y1 - M, box.x0 + M, box.y1),
    }


def _content_target_rect(cfg: OverlayConfig, page_rect: pymupdf.Rect) -> pymupdf.Rect:
    """Where one sheet's content gets scaled into -- deliberately
    INDEPENDENT of the marker margins. Controlled by content_scale
    alone: scales the sheet by that fraction, centered on the
    sheet's own center."""
    target_w = page_rect.width * cfg.content_scale
    target_h = page_rect.height * cfg.content_scale
    x0 = page_rect.x0 + (page_rect.width - target_w) / 2
    y0 = page_rect.y0 + (page_rect.height - target_h) / 2
    return pymupdf.Rect(x0, y0, x0 + target_w, y0 + target_h)


# ================================================================ DRAWING =

def markers_ready(cfg: OverlayConfig) -> bool:
    """True only if all four ArUco marker image files actually exist on
    disk -- checked upfront so the fallback is all-or-nothing, never a
    mix of real markers and drawn brackets."""
    if not cfg.marker_image_paths:
        return False
    return all(os.path.exists(cfg.marker_image_paths.get(i, "")) for i in range(4))


def _draw_corner_brackets(page: pymupdf.Page, cfg: OverlayConfig, sheet: pymupdf.Rect):
    """Simple L-shaped corner brackets, drawn as vector lines -- no
    image assets needed."""
    box = _marker_box(cfg, sheet)
    arm = cfg.bracket_arm_length
    corners = [
        (box.x0, box.y0, 1, 1),     # top-left
        (box.x1, box.y0, -1, 1),    # top-right
        (box.x0, box.y1, 1, -1),    # bottom-left
        (box.x1, box.y1, -1, -1),   # bottom-right
    ]
    for x, y, dx, dy in corners:
        page.draw_line((x, y), (x + dx * arm, y), width=1)
        page.draw_line((x, y), (x, y + dy * arm), width=1)


def _draw_corner_images(page: pymupdf.Page, cfg: OverlayConfig, sheet: pymupdf.Rect):
    """Real marker images (e.g. ArUco), for when detection needs them."""
    rects = _corner_rects(cfg, sheet)
    for idx, rect in rects.items():
        path = cfg.marker_image_paths.get(idx)
        if path:
            page.insert_image(rect, filename=path)


def _make_qr_png_bytes(data: str) -> bytes:
    qr = qrcode.QRCode(border=1, box_size=10)
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ============================================================== COMPOSING =

# draws one sheet's corner markers, QR and the text next to the QR
def _draw_markers_and_qr(new_page: pymupdf.Page, page_num: int, cfg: OverlayConfig,
                         sheet: pymupdf.Rect, tracking_code: str):
    if markers_ready(cfg):
        _draw_corner_images(new_page, cfg, sheet)
    else:
        _draw_corner_brackets(new_page, cfg, sheet)

    qr_data = f"{tracking_code}-P{page_num + 1}"
    qr_bytes = _make_qr_png_bytes(qr_data)
    qr_x, qr_y = resolve_qr_position(cfg, sheet)
    qr_rect = pymupdf.Rect(qr_x, qr_y, qr_x + cfg.qr_size, qr_y + cfg.qr_size)
    new_page.insert_image(qr_rect, stream=qr_bytes)

    if cfg.show_tracking_code_text:
        text_size = cfg.qr_size * cfg.qr_text_ratio
        text_point = pymupdf.Point(
            qr_rect.x1 + cfg.qr_text_gap,
            qr_rect.y0 + qr_rect.height / 2 + text_size / 3,
        )
        new_page.insert_text(text_point, qr_data, fontsize=text_size)


def compose_page(src_doc: pymupdf.Document, page_num: int, cfg: OverlayConfig,
                  tracking_codes: list, out_doc: pymupdf.Document = None) -> pymupdf.Document:
    """Builds ONE A4 output page, split into sheets_per_page equal strips.
    Strip i gets the whole source page scaled into it, its own markers
    and tracking_codes[i]. A strip with no code is left blank.
    Returns the containing document (a new single-page one, unless
    `out_doc` is given -- in which case the page is appended to it)."""
    if out_doc is None:
        out_doc = pymupdf.open()
    new_page = out_doc.new_page(width=A4_WIDTH, height=A4_HEIGHT)

    sheets = _sheet_rects(cfg)
    for sheet, tracking_code in zip(sheets, tracking_codes):
        target_rect = _content_target_rect(cfg, sheet)
        new_page.show_pdf_page(target_rect, src_doc, page_num, keep_proportion=True)
        _draw_markers_and_qr(new_page, page_num, cfg, sheet, tracking_code)

    _draw_cut_lines(new_page, sheets)
    return out_doc


def preview_page_png(src_doc: pymupdf.Document, page_num: int, cfg: OverlayConfig,
                      tracking_codes: list, dpi: int = 150) -> bytes:
    """Renders just one composed page to PNG bytes -- for a fast,
    interactive live preview without writing a full PDF to disk."""
    tmp_doc = compose_page(src_doc, page_num, cfg, tracking_codes)
    pix = tmp_doc[0].get_pixmap(dpi=dpi)
    png_bytes = pix.tobytes("png")
    tmp_doc.close()
    return png_bytes


def stamp_pdf(input_path: str, output_path: str, cfg: OverlayConfig, tracking_code: str):
    """Composes every page of `input_path` into a fresh document, saved
    to `output_path`. The input file is opened read-only, never modified."""
    src_doc = pymupdf.open(input_path)
    out_doc = pymupdf.open()
    for page_num in range(len(src_doc)):
        compose_page(src_doc, page_num, cfg, [tracking_code] * cfg.sheets_per_page, out_doc=out_doc)
    out_doc.save(output_path)
    out_doc.close()
    src_doc.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4:
        print("Usage: python overlay.py <input.pdf> <output.pdf> <tracking_code>")
        sys.exit(1)
    stamp_pdf(sys.argv[1], sys.argv[2], OverlayConfig(), sys.argv[3])
    print(f"Wrote {sys.argv[2]}")