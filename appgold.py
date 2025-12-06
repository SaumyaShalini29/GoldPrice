import streamlit as st
import numpy as np
import pandas as pd
from joblib import load
import zipfile
import base64

# -----------------------------
# Load trained model
# -----------------------------
model = load(r"C:\Users\saumya\gold_price_model.joblib")

# -----------------------------
# Load historical data
# -----------------------------
zip_path = r"C:\Users\saumya\Downloads\Gold_Price.zip"
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    with zip_ref.open('gld_price_data.csv') as file:
        gold_data = pd.read_csv(file)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Gold Price Predictor with Dynamic AI & Trend")
st.title("💰 Gold Price Prediction with Dynamic AI Explanation & Trend Forecast")

# -----------------------------
# Add background image
# -----------------------------
def add_bg_image(image_file):
    with open(image_file, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_image(r"C:\Users\saumya\Downloads\goldpic.jpg")

# -----------------------------
# User Inputs
# -----------------------------
SPX = st.number_input("Enter SPX Value", value=1200.0)
USO = st.number_input("Enter USO Value", value=150.0)
SLV = st.number_input("Enter SLV Value", value=17.0)
EURUSD = st.number_input("Enter EUR/USD Value", value=1.10)

feature_names = ["SPX", "USO", "SLV", "EUR/USD"]

if st.button("🔮 Predict Gold Price"):
    input_data = np.array([[SPX, USO, SLV, EURUSD]])
    prediction = model.predict(input_data)

    st.success(f"✅ Predicted Gold Price: {prediction[0]:.2f}")

    # ============================
    # ✅ ✅ DYNAMIC AI EXPLANATION
    # ============================
    if hasattr(model, "feature_importances_"):
        global_importance = model.feature_importances_

        local_impact = global_importance * input_data[0]
        local_impact = local_impact / local_impact.sum()

        explanation_data = list(zip(feature_names, local_impact))
        explanation_data.sort(key=lambda x: x[1], reverse=True)

        st.subheader("🤖 Dynamic AI Explanation (Input-Dependent)")

        txt_explanation = ""
        for feature, impact in explanation_data:
            percent = round(impact * 100, 2)
            line = f"{feature} contributes {percent}% to this prediction"
            txt_explanation += line + "\n"
            st.write("🔹", line)

        top_feature = explanation_data[0][0]
        main_line = f"Main driver of this prediction is {top_feature}"
        st.success("✅ " + main_line)
        txt_explanation += main_line + "\n"

st.info("⚠️ This application is for educational purposes only and not for live trading.")
