import streamlit as st
from face import get_face_locations
from PIL import Image, ImageDraw

# Streamlit page configuration
st.set_page_config(page_title="Face Detection App", layout="centered")
st.title("Face Detection with Mediapipe")

# File uploader for images
uploaded_file = st.file_uploader("Upload an image", type=["jpg","png"])

if uploaded_file:
    # Open the uploaded image
    image = Image.open(uploaded_file)
    boxes = get_face_locations(uploaded_file)

    # Draw bounding boxes on the image
    draw = ImageDraw.Draw(image)
    for (x1, y1, x2, y2) in boxes:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

    # Display processed image
    st.image(image, caption=f"Detected {len(boxes)} face(s)")
