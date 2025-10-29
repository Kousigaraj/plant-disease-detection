import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from PIL import Image

# 🌱 Streamlit Page Config
st.set_page_config(page_title="🌿 Plant Disease Detector", layout="centered")
st.title("🌿 Plant Disease Detection System")
st.write("Upload a plant leaf image to identify diseases and get remedies instantly!")

# ✅ Load Model
@st.cache_resource
def load_plant_model():
    model_path = "./Model/plant_disease_model.keras"  # change if needed
    model = load_model(model_path)
    return model

model = load_plant_model()
st.success("✅ Model loaded successfully!")

# 🌾 Class Labels
class_names = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]


# 💡 Remedies Dictionary
remedies = {
    'Pepper__bell___Bacterial_spot': "Remove infected leaves and fruits. Apply copper-based fungicides. Avoid overhead watering.",
    'Pepper__bell___healthy': "Your plant is healthy! Maintain balanced watering and good air circulation.",
    'Potato___Early_blight': "Use fungicides containing chlorothalonil or copper. Remove and destroy affected foliage. Rotate crops.",
    'Potato___Late_blight': "Remove infected plants immediately. Use certified disease-free seeds. Apply copper-based fungicides.",
    'Potato___healthy': "Healthy plant! Keep soil well-drained and avoid waterlogging.",
    'Tomato_Bacterial_spot': "Use copper-based bactericides. Avoid working with wet plants. Remove affected leaves.",
    'Tomato_Early_blight': "Apply fungicide containing chlorothalonil or copper. Prune infected leaves. Maintain crop rotation.",
    'Tomato_Late_blight': "Remove infected parts. Use copper fungicides. Avoid wet foliage and ensure proper air circulation.",
    'Tomato_Leaf_Mold': "Increase air circulation. Avoid overhead watering. Apply fungicides like mancozeb or copper sprays.",
    'Tomato_Septoria_leaf_spot': "Remove infected leaves. Avoid overhead irrigation. Apply fungicide containing mancozeb or chlorothalonil.",
    'Tomato_Spider_mites_Two_spotted_spider_mite': "Spray neem oil or insecticidal soap. Increase humidity. Keep the plant dust-free.",
    'Tomato__Target_Spot': "Remove infected leaves. Apply a fungicide with chlorothalonil. Improve ventilation.",
    'Tomato__Tomato_YellowLeaf__Curl_Virus': "Remove and destroy infected plants. Control whiteflies. Use resistant tomato varieties.",
    'Tomato__Tomato_mosaic_virus': "Remove infected plants. Disinfect tools. Avoid tobacco near tomato crops.",
    'Tomato_healthy': "Your tomato plant is healthy! Maintain regular care and watering."
}

# 📸 Image Upload
uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image_pil = Image.open(uploaded_file).convert("RGB")
    st.image(image_pil, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = image_pil.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

    # Predict
    with st.spinner("Analyzing the leaf... 🌿"):
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        confidence = float(np.max(predictions))

    predicted_label = class_names[predicted_class]

    # Display results
    st.markdown("---")
    st.subheader("🌾 Prediction Result")
    st.success(f"**Disease:** {predicted_label}")
    st.info(f"**Confidence:** {confidence * 100:.2f}%")

    st.markdown(f"### 💡 Remedy / Prevention Tip")
    st.write(remedies.get(predicted_label, "No remedy information available."))

    # # Optional: show all probabilities
    # with st.expander("🔍 See all class probabilities"):
    #     probs = {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))}
    #     sorted_probs = dict(sorted(probs.items(), key=lambda x: x[1], reverse=True))
    #     st.json(sorted_probs)

st.markdown("---")
st.caption("Developed by **Kousigaraj 🌿 | Plant Disease Detection Model**")
