import cv2
import numpy as np


# finds bubble outlines in a cropped box, grouped into rows (from getResponses.py)
def find_bubble_rows(crop, page_w, y_gap=20):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    cnts, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    # bubble size limits, relative to the page width (not the box, which can be any size)
    min_size = int(page_w * 0.01)
    max_size = int(page_w * 0.05)

    bubble_ids = set()
    for i, c in enumerate(cnts):
        x, y, w, h = cv2.boundingRect(c)
        if min_size <= w <= max_size and min_size <= h <= max_size and 0.9 <= w / h <= 1.1:
            bubble_ids.add(i)

    # keep only the outer ring of each bubble
    outer = [cnts[i] for i in bubble_ids if hierarchy[0][i][3] not in bubble_ids]
    if not outer:
        return []

    outer = sorted(outer, key=lambda c: cv2.boundingRect(c)[1])
    rows = [[outer[0]]]
    for c in outer[1:]:
        if cv2.boundingRect(c)[1] - cv2.boundingRect(rows[-1][-1])[1] > y_gap:
            rows.append([])
        rows[-1].append(c)

    return [sorted(row, key=lambda c: cv2.boundingRect(c)[0]) for row in rows]


# returns the bubbles inside a box as page ratios; bperRow is suggested unless given
def detect_bubbles(page_img, box, bperRow=None):
    page_h, page_w = page_img.shape[:2]
    x0, y0 = int(box["x1"] * page_w), int(box["y1"] * page_h)
    x1, y1 = int(box["x2"] * page_w), int(box["y2"] * page_h)

    rows = find_bubble_rows(page_img[y0:y1, x0:x1], page_w)
    if not rows:
        return None

    # suggestion = the most common number of bubbles in a row
    if bperRow is None:
        lengths = [len(row) for row in rows]
        bperRow = max(set(lengths), key=lengths.count)

    bubble_rows = []
    for row in rows:
        if len(row) != bperRow:
            continue  # legend icons and other stray rows
        bubbles = []
        for c in row:
            x, y, w, h = cv2.boundingRect(c)
            bubbles.append(((x0 + x + w / 2) / page_w, (y0 + y + h / 2) / page_h, (w + h) / 4 / page_w))
        bubble_rows.append(bubbles)

    return {"bperRow": bperRow, "rows": bubble_rows}


# draws the detected bubbles on a copy of the page, for checking by eye
def draw_bubbles(page_img, rows, color=(0, 160, 0)):
    out = page_img.copy()
    page_h, page_w = out.shape[:2]
    for row in rows:
        for x, y, r in row:
            cv2.circle(out, (int(x * page_w), int(y * page_h)), int(r * page_w), color, 2)
    return out


if __name__ == "__main__":
    import sys
    import pymupdf

    # usage: python detectBubbles.py survey.pdf
    doc = pymupdf.open(sys.argv[1])

    # test boxes for the post survey, as page ratios: edit these to try other areas
    test_boxes = {
        0: [{"x1": 0.68, "y1": 0.235, "x2": 0.93, "y2": 0.51},
            {"x1": 0.68, "y1": 0.545, "x2": 0.93, "y2": 0.80}],
        1: [{"x1": 0.68, "y1": 0.13, "x2": 0.93, "y2": 0.25},
            {"x1": 0.68, "y1": 0.27, "x2": 0.93, "y2": 0.46},
            {"x1": 0.68, "y1": 0.535, "x2": 0.93, "y2": 0.68}],
    }
    for page_num, boxes in test_boxes.items():
        pix = doc[page_num].get_pixmap(dpi=200)
        page = cv2.imdecode(np.frombuffer(pix.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)
        debug = page
        for box in boxes:
            found = detect_bubbles(page, box)
            if found is None:
                print(f"page {page_num + 1}: no bubbles found in {box}")
                continue
            print(f"page {page_num + 1}: {len(found['rows'])} rows x {found['bperRow']} bubbles")
            debug = draw_bubbles(debug, found["rows"])
        cv2.imwrite(f"debug_bubbles_p{page_num + 1}.png", debug)
