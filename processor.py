import cv2, json, copy, pymupdf, io
import numpy as np
import openpyxl
from dewarp import dewarp_image_A4
import streamlit as st
import streamlit.logger
import os
streamlit.logger.set_log_level("ERROR")
os.makedirs("output", exist_ok=True)

################################ HELPERS #############################

### Renders pages of a pdf as a set of image files
def pdf_to_image_files(pdf_file, dpi=280):
    doc = pymupdf.open(stream=pdf_file.read(), filetype="pdf")
    image_files = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        fake_file = io.BytesIO(pix.tobytes("png"))
        fake_file.name = f"page{i+1}.png"
        image_files.append(fake_file)
    return image_files

### Crop images by box dimensions
def img_cropper (image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

    croppedImg = image[int(y1*h):int(y2*h), int(x1*w):int(x2*w)]

    return croppedImg

### Get QR Code function
def get_QR (croppedboxImage):
    qrID, _, _ = cv2.QRCodeDetector().detectAndDecode(croppedboxImage)
    if qrID == "":
        res, points = cv2.wechat_qrcode.WeChatQRCode().detectAndDecode(croppedboxImage)
        qrID = res[0] if res else ""

    return qrID

################################ MAIN PIPELINE #############################

### Validate if the template has QR boxes and response boxes
def validate_template(template, debug=False):
    if not any(box["box_type"] == "QR_Box" for box in template):
        msg = "No QR box found in template. Please re-upload a valid template."
        print(msg) if debug else st.error(msg)
        return False
    if not any(box["box_type"] in ("Response_Box", "Text_Box") for box in template):
        msg = "No Response or Text box found in template. Please re-upload a valid template."
        print(msg) if debug else st.error(msg)
        return False
    if any(box["box_type"] == "Response_Box" and "bubbles" not in box for box in template):
        msg = "This template has no bubble positions. Please generate it again on the template page."
        print(msg) if debug else st.error(msg)
        return False
    return True

### Validate the images for successful dewarp, and reads QRs
def validate_images(image_files, template, debug=False):
    qr_box = next(box for box in template if box["box_type"] == "QR_Box")
    flagged_images = []
    dewarped_images = {}
    qr_ids = {}

    for img_file in image_files:
        file_bytes = np.frombuffer(img_file.read(), dtype=np.uint8)
        original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_file.seek(0)  # reset -- dewarp_image_A4 reads this same stream again below

        if original.shape[1] < 1500:
            flagged_images.append(f"{img_file.name} (low quality)")
            continue

        dewarped = dewarp_image_A4(img_file, debug=debug)
        if dewarped is None:
            flagged_images.append(f"{img_file.name} (dewarp failed)")
            continue

        cropped_qr = img_cropper(dewarped, qr_box)
        qr_id = get_QR(cropped_qr)
        if qr_id == "":
            flagged_images.append(f"{img_file.name} (QR not detected)")
            continue

        dewarped_images[os.path.basename(img_file.name)] = dewarped
        qr_ids[os.path.basename(img_file.name)] = qr_id

    if flagged_images:
        msg = f"Please re-upload after improving the quality of: {flagged_images}"
        print(msg) if debug else st.error(msg)

    return flagged_images, dewarped_images, qr_ids

# returns the darkest bubble and how far it beats the runner-up, as a fraction
def score_row(counts):
    ranked = sorted(counts, reverse=True)
    top = ranked[0]
    gap_ratio = (ranked[0] - ranked[1]) / top if top > 0 else 0
    return counts.index(top), gap_ratio


# scores a box using the bubble positions saved in the template
def score_box(page_img, box, min_gap=0.3):
    page_h, page_w = page_img.shape[:2]
    x0, y0 = int(box["x1"] * page_w), int(box["y1"] * page_h)
    crop = page_img[y0:int(box["y2"] * page_h), x0:int(box["x2"] * page_w)]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    annotated = crop.copy()
    results = []

    for row in box["bubbles"]:
        # page ratios -> pixels inside the crop
        circles = [(int(x * page_w) - x0, int(y * page_h) - y0, int(r * page_w)) for x, y, r in row]
        counts = []
        for x, y, r in circles:
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.circle(mask, (x, y), int(r * 0.8), 255, -1)    # inside the printed ring
            counts.append(cv2.countNonZero(cv2.bitwise_and(thresh, mask)))

        idx, gap_ratio = score_row(counts)
        if gap_ratio >= min_gap:
            x, y, r = circles[idx]
            cv2.circle(annotated, (x, y), r, (0, 255, 0), 2)
            results.append((idx + 1, gap_ratio, False, "template", "high confidence"))
        else:
            for x, y, r in circles:
                cv2.circle(annotated, (x, y), r, (0, 0, 255), 1)
            results.append((None, gap_ratio, True, "template", "low confidence"))

    return results, annotated

### Process the pages and get results (responses and scored images)
def extract_results(template, dewarped_images, qr_ids, debug=False):
    all_results = []
    st.session_state.all_results_images = {}
    st.session_state.all_cropped_boxes = {}

    # cycle through page images and get answers
    for key, img in dewarped_images.items():
        boxes = copy.deepcopy(template)
        page_qr_id = qr_ids[key]
        print(f"Investigating {key}, QR: {page_qr_id}")

        for i, box in enumerate(boxes):
            if box["box_type"] == "Response_Box":
                croppedResimg = img_cropper(img, box)
                tag = f"{key}_{page_qr_id}_Response_Box{i}"
                box["tag"] = tag
                st.session_state.all_cropped_boxes[tag] = croppedResimg
                if debug:
                    cv2.imwrite(f"output/00_cropped_{tag}.png", croppedResimg)

                results, imgResults = score_box(img, box)

                for label, (value, gap_ratio, flag, source, flagReason) in zip(box["questionlabels"].keys(), results):
                    box["questionlabels"][label] = {"model_value": value, "confidence_ratio": gap_ratio, "flagged": flag, "source": source, "flagReason": flagReason}

                st.session_state.all_results_images[tag] = imgResults

                valsCount = len(results)
                flagCount = sum(1 for (_, _, flag, _, _) in results if flag)
                print(f"Box{i}: Received {valsCount} values and {flagCount} were flagged.")

            elif box["box_type"] == "Text_Box":
                croppedTextimg = img_cropper(img, box)
                tag = f"{page_qr_id}_{'_'.join(box['questionlabels'])}"    # e.g. 687893-P1_f1
                box["tag"] = tag
                st.session_state.all_cropped_boxes[tag] = croppedTextimg
                if debug:
                    cv2.imwrite(f"output/00_cropped_{tag}.png", croppedTextimg)            

        all_results.append({"page": key, "qr_ID": page_qr_id, "boxes": boxes})

    

    return all_results

### Build excel sheet of responses
def build_responses_excel(all_results, output_path):
    wb = openpyxl.Workbook()
    ws = wb.active

    all_labels = []
    for page in all_results:
        for box in page["boxes"]:
            for label in box.get("questionlabels", {}):
                if label not in all_labels:
                    all_labels.append(label)

    ws.append(["page", "qr_ID"] + all_labels)

    for page in all_results:
        r = ws.max_row + 1
        ws.cell(row=r, column=1, value=page["page"])
        ws.cell(row=r, column=2, value=page["qr_ID"])
        for box in page["boxes"]:
            if box["box_type"] == "QR_Box":
                continue
            for label, ans in box.get("questionlabels", {}).items():
                if not isinstance(ans, dict):
                    continue
                col = 3 + all_labels.index(label)
                ws.cell(row=r, column=col, value=ans.get("user_value"))

    wb.save(output_path)

# one row per page: the QR ID and an empty column for each text box
def build_text_excel(all_results, output_path):
    wb = openpyxl.Workbook()
    ws = wb.active

    labels = []
    for page in all_results:
        for box in page["boxes"]:
            if box["box_type"] == "Text_Box":
                labels += [label for label in box["questionlabels"] if label not in labels]

    ws.append(["qr_ID"] + labels)
    for page in all_results:
        ws.append([page["qr_ID"]])

    wb.save(output_path)

### Build excel sheet for model evaluation
def build_eval_excel(all_results, output_path):
    wb = openpyxl.Workbook()

    # ---- sheet 1: one row per question, raw data ----
    ws = wb.active
    ws.title = "Answers"
    ws.append(["box_tag", "question_label", "model_value", "user_value", "source", "flagReason", "confidence_ratio"])

    # correct/wrong counts per flagReason, built up as we scan every answer
    tally = {}  # {flagReason: [correct_count, wrong_count]}

    for page in all_results:
        for box in page["boxes"]:

            # skip QR boxes
            if box["box_type"] == "QR_Box":
                continue

            for label, ans in box.get("questionlabels", {}).items():
                # skip untouched template placeholders
                if not isinstance(ans, dict):
                    continue

                model_value = ans.get("model_value")
                user_value = ans.get("user_value")
                flagReason = ans.get("flagReason")

                ws.append([
                    box.get("tag"),
                    label,
                    model_value,
                    user_value,
                    ans.get("source"),
                    flagReason,
                    ans.get("confidence_ratio"),
                ])

                # Text_Box has no model_value at the moment, skip their eval
                if flagReason is None:
                    continue

                # Tally response bubbles' correct and wrongly predicted vals
                tally.setdefault(flagReason, [0, 0])

                if flagReason == "low confidence": # is correct if the real answer is either NA / MULT, if it was a num, its wrong
                    is_correct = user_value in ("NA", "MULT")
                elif flagReason == "high confidence" or flagReason == "medium confidence":
                    is_correct = str(model_value) == str(user_value) # is correct if the prediction matches user's confirmation

                if is_correct:
                    tally[flagReason][0] += 1  # correct answers count +1
                else:
                    tally[flagReason][1] += 1  # wrong answers count +1

    # ---- sheet 2: accuracy/coverage summary ----
    stats = wb.create_sheet("Stats")
    stats.append(["Confidence Level", "Correct", "Wrong", "Total", "Accuracy"])

    committed = [0, 0]  # [correct, wrong] -- "high"/"medium" confidence = model committed to an answer
    overall = [0, 0]    # same, but across every flagReason including "low confidence"

    for reason in ["high confidence", "medium confidence", "low confidence"]:
        if reason not in tally:
            continue

        # compute per reason accuracy = fraction of correct answers
        correct, wrong = tally[reason]
        total = correct + wrong
        accuracy = correct / total if total else 0
        stats.append([reason, correct, wrong, total, accuracy])

        # compute overall accuracy and coverage = fraction of committed/predicted answers
        overall[0] += correct
        overall[1] += wrong
        if reason != "low confidence":
            committed[0] += correct
            committed[1] += wrong

    overall_total = sum(overall)
    committed_total = sum(committed)

    stats.append(["Overall", overall[0], overall[1], overall_total, overall[0] / overall_total if overall_total else 0])
    stats.append([])
    stats.append(["Coverage (high/medium confidence predictions)", "", "", "", committed_total / overall_total if overall_total else 0])
    stats.append(["Selective accuracy (of high & medium conf predictions)", "", "", "", committed[0] / committed_total if committed_total else 0])

    wb.save(output_path)

### Top level function: First validates, and then extracts results
def process_images(image_files, template_file, debug=False, skip_failed=False):
    template = json.load(template_file)

    if not validate_template(template, debug=debug):
        return None

    flagged_images, dewarped_images, qr_ids = validate_images(image_files, template, debug=debug)
    st.session_state.skipped_pages = flagged_images
    if flagged_images and not skip_failed:
        return None

    return extract_results(template, dewarped_images, qr_ids, debug=debug)
