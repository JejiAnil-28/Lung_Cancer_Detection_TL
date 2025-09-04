import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
MODEL_PATH = "D:\Project1\efficientnetb1_lung_cancer_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Function to preprocess image
def preprocess_image(image):
    image = image.resize((224, 224))  # Resize to model's expected input size
    image = np.array(image) / 255.0   # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image

# Streamlit UI
st.title("Lung Carcinoma Biopsy Image Classification")
st.write("Upload a lung biopsy image to classify lung carcinoma into Benign, Adenocarcinoma, or Squamous Cell Carcinoma.")

# Explanation of carcinoma types
st.subheader("Lung Carcinoma Types")
st.write("*Benign* – Non-cancerous lung tumors that do not spread to other parts of the body. Generally harmless but may require monitoring.")
st.write("*Adenocarcinoma* – A type of *non-small cell lung cancer (NSCLC)* that starts in mucus-producing glandular cells of the lungs. The most common lung cancer type, especially in non-smokers.")
st.write("*Squamous Cell Carcinoma* – A form of NSCLC that arises in the thin, flat squamous cells lining the lungs. Strongly linked to smoking and typically develops in the central part of the lungs near the airways.")

uploaded_file = st.file_uploader("Choose a biopsy image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    st.write("Processing...")
    processed_image = preprocess_image(image)
    
    # Model prediction
    prediction = model.predict(processed_image)
    class_labels = ["Squamous cell carcinoma", "Adenocarcinoma", "Benign"]
    predicted_class = class_labels[np.argmax(prediction)]
    confidence = np.max(prediction) * 100
    
    st.write(f"### Prediction: {predicted_class}")
    st.write(f"### Confidence: {confidence:.2f}%")