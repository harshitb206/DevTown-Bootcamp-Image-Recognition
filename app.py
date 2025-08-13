# app.py
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load model
model = load_model("mobilenet_cats_dogs.h5")

st.title("🐶🐱 Cat vs Dog Classifier")
st.write("Upload an image and I'll tell you if it's a **Cat** or a **Dog**!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess (same as your notebook)
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)  # <-- Important!

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = "Dog" if prediction[0][0] > 0.5 else "Cat"
    confidence = prediction[0][0] if predicted_class == "Dog" else 1 - prediction[0][0]

    st.markdown(f"### 🐾 Prediction: **{predicted_class}**")
    st.write(f"Confidence: {confidence:.2%}")
