
import streamlit as st
import cv2
import numpy as np

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Image Processing Toolkit",
    page_icon="🖼️",
    layout="wide"
)

# =====================================
# 2. CUSTOM CSS
# =====================================

st.markdown("""
<style>
.main {
    background-color: #f8f9fc;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    color: #243b53;
}

h2, h3 {
    color: #334e68;
}

.stButton button,
.stDownloadButton button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# 3. HEADER
# =====================================

st.title("🖼️ Image Processing Toolkit")

st.write(
    "A simple image processing application "
    "powered by Python and OpenCV."
)

st.divider()

# =====================================
# 4. IMAGE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload Your Image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG or PNG image."
)

# =====================================
# 5. IMAGE PROCESSING
# =====================================

if uploaded_file is not None:

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image_bgr = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image_bgr is None:
        st.error("Unable to read this image.")
        st.stop()

    image = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    original_height, original_width = image.shape[:2]

    # =================================
    # 6. SIDEBAR SETTINGS
    # =================================

    st.sidebar.title("⚙️ Image Settings")

    option = st.sidebar.selectbox(
        "Select Processing Method",
        [
            "Original",
            "Grayscale",
            "Blur",
            "Edge Detection",
            "Resize",
            "Brightness",
            "Contrast",
            "Rotation"
        ]
    )

    st.sidebar.divider()

    processed_image = image.copy()

    # =================================
    # 7. PROCESSING OPTIONS
    # =================================

    if option == "Original":

        processed_image = image.copy()

    elif option == "Grayscale":

        processed_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    elif option == "Blur":

        blur_strength = st.sidebar.slider(
            "Blur Strength",
            1, 31, 15, 2
        )

        processed_image = cv2.GaussianBlur(
            image,
            (blur_strength, blur_strength),
            0
        )

    elif option == "Edge Detection":

        threshold1 = st.sidebar.slider(
            "Lower Threshold",
            0, 255, 100
        )

        threshold2 = st.sidebar.slider(
            "Upper Threshold",
            0, 255, 200
        )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        processed_image = cv2.Canny(
            gray,
            threshold1,
            threshold2
        )

    elif option == "Resize":

        target_width = st.sidebar.slider(
            "Image Width",
            100, 2000,
            min(original_width, 1000),
            50
        )

        scale = target_width / original_width

        target_height = max(
            1,
            int(original_height * scale)
        )

        processed_image = cv2.resize(
            image,
            (target_width, target_height)
        )

    elif option == "Brightness":

        brightness = st.sidebar.slider(
            "Brightness",
            -100, 100, 0
        )

        processed_image = cv2.convertScaleAbs(
            image,
            alpha=1.0,
            beta=brightness
        )

    elif option == "Contrast":

        contrast = st.sidebar.slider(
            "Contrast",
            0.5, 3.0, 1.0,
            step=0.1
        )

        processed_image = cv2.convertScaleAbs(
            image,
            alpha=contrast,
            beta=0
        )

    elif option == "Rotation":

        angle = st.sidebar.selectbox(
            "Rotation Angle",
            [90, 180, 270]
        )

        if angle == 90:
            processed_image = cv2.rotate(
                image,
                cv2.ROTATE_90_CLOCKWISE
            )

        elif angle == 180:
            processed_image = cv2.rotate(
                image,
                cv2.ROTATE_180
            )

        elif angle == 270:
            processed_image = cv2.rotate(
                image,
                cv2.ROTATE_90_COUNTERCLOCKWISE
            )

    # =================================
    # 8. IMAGE INFORMATION
    # =================================

    st.subheader("Image Information")

    info1, info2, info3 = st.columns(3)

    info1.metric(
        "Original Width",
        f"{original_width} px"
    )

    info2.metric(
        "Original Height",
        f"{original_height} px"
    )

    info3.metric(
        "Processing Method",
        option
    )

    st.divider()

    # =================================
    # 9. DISPLAY RESULTS
    # =================================

    st.subheader("Processing Result")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original Image**")

        st.image(
            image,
            use_container_width=True
        )

    with col2:
        st.markdown("**Processed Image**")

        st.image(
            processed_image,
            use_container_width=True
        )

    # =================================
    # 10. DOWNLOAD IMAGE
    # =================================

    if processed_image.ndim == 2:

        download_image = processed_image

    else:

        download_image = cv2.cvtColor(
            processed_image,
            cv2.COLOR_RGB2BGR
        )

    success, encoded_image = cv2.imencode(
        ".png",
        download_image
    )

    st.divider()

    st.subheader("Download Result")

    if success:

        st.download_button(
            label="⬇️ Download Processed Image",
            data=encoded_image.tobytes(),
            file_name="processed_image.png",
            mime="image/png",
            use_container_width=True
        )

    st.success(
        f"{option} processing completed successfully!"
    )

else:

    st.info(
        "Please upload an image to start processing."
    )

    st.markdown(
        "### Available Features\n"
        "- Grayscale Conversion\n"
        "- Gaussian Blur\n"
        "- Edge Detection\n"
        "- Image Resizing\n"
        "- Brightness and Contrast Adjustment\n"
        "- Image Rotation\n"
        "- Processed Image Download"
    )

# =====================================
# 11. FOOTER
# =====================================

st.divider()

st.caption(
    "Image Processing Toolkit | "
    "Developed with Python, OpenCV and Streamlit"
)

