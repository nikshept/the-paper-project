import io, json, cv2, pymupdf
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from dewarp import dewarp_image_A4
from detectBubbles import detect_bubbles, draw_bubbles

# renders each PDF page as a PNG file in memory
def pdf_to_pages(pdf_file):
    pages = []
    for i, page in enumerate(pymupdf.open(stream=pdf_file.read(), filetype="pdf")):
        image = io.BytesIO(page.get_pixmap(dpi=280).tobytes("png"))
        image.name = f"page{i+1}"
        pages.append(image)
    return pages

st.header("Draw Box Templates")

if "step" not in st.session_state:
    st.session_state.step = "upload"

### Upload the scanned image
if st.session_state.step == "upload":
    col1, col2 = st.columns(2, vertical_alignment="center")
    with col1:
        st.write("Step 1: Upload the blank response sheet (PDF).")
    with col2:
        fileUpload = st.file_uploader("Upload here:", type=["pdf"])

    # turn the PDF into page images; pick one if there are several
    if fileUpload is not None:
        pages = pdf_to_pages(fileUpload)
        page_file = pages[0] if len(pages) == 1 else st.selectbox(
            "Which page is this template for?", pages, index=None, format_func=lambda page: page.name)
        if page_file is None:
            st.stop()

        # dewarp aligns the markers the same way as in the photos processed later
        dewarped = dewarp_image_A4(page_file)
        if dewarped is None:
            st.error("Could not find all 4 markers on this page. Please upload the sheet with markers on it.")
            st.stop()
        rgb = cv2.cvtColor(dewarped, cv2.COLOR_BGR2RGB)
        st.session_state.template_img = Image.fromarray(rgb)
        st.session_state.page_name = page_file.name
        st.session_state.step = "label"
        st.rerun()

### Drawing boxes on the image canvas and generating a template
elif st.session_state.step == "label":
    st.write("Step 2: Draw one box around each set of response bubbles and one box around the QR code.")
    img = st.session_state.template_img
    max_width = 700
    scale = min(1, max_width / img.width)
    canvas_w, canvas_h = int(img.width * scale), int(img.height * scale)

    # Create a canvas component
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.1)",  
        stroke_width=2,
        stroke_color="#0B8132",
        background_image=img,
        update_streamlit=True,
        height=canvas_h,
        width=canvas_w,
        drawing_mode="rect",
        return_image_data=True,
        key="canvas",
    )

    # Store the box boundaries (as ratios) in a template
    boxesTemplate = []
    for obj in canvas_result.json_data["objects"]:
        x1, y1 = obj["left"], obj["top"]
        x2, y2 = x1 + obj["width"] * obj["scaleX"], y1 + obj["height"] * obj["scaleY"]    # resizing changes the scale only
        boxesTemplate.append({
            "x1": x1 / canvas_w, "y1": y1 / canvas_h,
            "x2": x2 / canvas_w, "y2": y2 / canvas_h,
        })

    # Allow the user to specify the box type for each box, and check the detected bubbles
    page = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    response_num = 0
    page_num = st.session_state.page_name.replace("page", "p")     # "page2" -> "p2"
    for i, box in enumerate(boxesTemplate):
        st.subheader(f"Box {i+1}:")
        left, right = st.columns(2)     # inputs on the left, preview on the right
        box["box_type"] = left.selectbox("Type of box", ["Response_Box", "Text_Box", "QR_Box"], key=f"type_{i}")
        box["bperRow"] = None
        box["questionlabels"] = {}
        preview = page

        if box["box_type"] == "QR_Box":
            box["labels"] = "QR_Box"
            box["questionlabels"]["QR_Box"] = True

        elif box["box_type"] == "Text_Box":
            box["labels"] = left.text_input(f"Label(s) for box {i+1}", key=f"label_{i}")
            for label in box["labels"].split(","):     # "q1,q2" -> ["q1", "q2"]
                if label.strip():
                    box["questionlabels"][label.strip()] = True

        else:
            response_num += 1
            found = detect_bubbles(page, box)
            if found is None:
                left.warning(f"No bubbles found in box {i+1}. Please redraw it.")
            else:
                # the suggested number is pre-filled; the user can correct it
                col1, col2 = left.columns(2)
                with col1:
                    box["bperRow"] = st.number_input("Bubbles per row", min_value=1, value=found["bperRow"],
                                                     step=1, key=f"bubbles_{i}_{found['bperRow']}")
                found = detect_bubbles(page, box, box["bperRow"])
                box["bubbles"] = found["rows"]
                with col2:
                    st.number_input("Number of Rows", value=len(box["bubbles"]), disabled=True,
                                    key=f"rows_{i}_{len(box['bubbles'])}")

                # one label per detected row: p1_r1_q1, p1_r1_q2, ...
                for q in range(len(box["bubbles"])):
                    box["questionlabels"][f"{page_num}_r{response_num}_q{q+1}"] = True

                preview = draw_bubbles(page, box["bubbles"])

        # show what is inside the box
        h, w = preview.shape[:2]
        crop = preview[int(box["y1"] * h):int(box["y2"] * h), int(box["x1"] * w):int(box["x2"] * w)]
        right.image(crop, channels="BGR", width=250)

    # Store in session state and allow the user to download the template as a JSON file
    # st.json(boxesTemplate) # uncomment this line to display the template in the app for debugging purposes
    st.session_state.boxesTemplate = boxesTemplate

    st.write("Step 3: Download the template for the next stage.")
    st.download_button(
        "Download template",
        json.dumps(st.session_state.boxesTemplate, indent=2),
        file_name="template.json",
        disabled=not st.session_state.boxesTemplate,
        )

     # Uncomment for displaying the box details in the app for debugging purposes
    # st.write("Box details:")
    # for i, objects in enumerate(canvas_result.json_data["objects"]):
        # st.write(f"Box {i + 1}:  x1 is {objects['left']}, x2 is {objects['left'] + objects['width']}, y1 is {objects['top']}, y2 is {objects['top'] + objects['height']}")