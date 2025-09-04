import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model with caching
@st.cache_resource
def load_model():
    MODEL_PATH = r"C:\Users\prasa\Desktop\Aj777\lung\efficientnetb1_lung_cancer_model.h5"
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Function to preprocess image
def preprocess_image(image):
    image = image.resize((224, 224)).convert("RGB")  # Resize & Convert to RGB
    image = np.array(image) / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Carcinoma details
details = {
    "Squamous cell carcinoma": {
        "Type": "A form of NSCLC that arises in squamous cells.",
        "Causes": "Smoking, carcinogens, chronic lung irritation.",
        "Treatment": "Surgery, radiation, chemotherapy, targeted therapy.",
        "Risk": "High risk - Aggressive growth."
    },
    "Adenocarcinoma": {
        "Type": "A type of NSCLC in mucus-producing lung cells.",
        "Causes": "Smoking, pollution, genetic predisposition.",
        "Treatment": "Surgery, chemo, targeted therapy, immunotherapy.",
        "Risk": "Moderate risk - Common, treatable with early detection."
    },
    "Benign": {
        "Type": "Non-cancerous lung tumors that do not spread.",
        "Causes": "Infections, inflammation, genetic factors.",
        "Treatment": "Usually monitored; surgery if symptomatic.",
        "Risk": "Low risk - Generally harmless."
    }
}

# Apply custom CSS for styling
st.markdown(
    """
    <style>
        .main { background-color: #f5f7fa; }
        .stTitle { color: #0b3d91; text-align: center; }
        .stMarkdown { font-size: 18px; }
        .stImage img { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True
)

# Streamlit UI
title = "Lung Carcinoma Biopsy Image Classification"
st.title(title)
st.write("Upload a lung biopsy image to classify lung carcinoma.")

# Sidebar for extra info
st.sidebar.header("About This App")
st.sidebar.write(
    "This AI tool classifies lung biopsy images into:\n"
    "- **Benign (Non-cancerous)**\n"
    "- **Adenocarcinoma**\n"
    "- **Squamous Cell Carcinoma**\n\n"
    "Model: **EfficientNetB1** trained on biopsy images."
)

# Upload multiple images
uploaded_files = st.file_uploader("Choose biopsy images...", type=["jpg", "png", "jpeg"], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        with st.spinner("Processing..."):
            processed_image = preprocess_image(image)
            prediction = model.predict(processed_image)
            class_labels = ["Squamous cell carcinoma", "Adenocarcinoma", "Benign"]
            predicted_class = class_labels[np.argmax(prediction)]
            confidence = np.max(prediction) * 100
        
        # Display prediction result in colored box
        color = "#00b894" if predicted_class == "Benign" else "#d63031"
        st.markdown(f"""
            <div style="padding:10px; border-radius:10px; background-color:{color}; color:white; text-align:center;">
                <h3>Prediction: {predicted_class}</h3>
                <h4>Confidence: {confidence:.2f}%</h4>
            </div>
            """, unsafe_allow_html=True)
        
        # Confidence Progress Bar
        st.progress(int(confidence))
        
        # Display carcinoma details
        st.subheader("What is it?")
        st.write(details[predicted_class]["Type"])
        
        st.subheader("Causes")
        st.write(details[predicted_class]["Causes"])
        
        st.subheader("Treatment")
        st.write(details[predicted_class]["Treatment"])
        
        st.subheader("Cancer Level")
        st.write(details[predicted_class]["Risk"])
