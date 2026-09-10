import streamlit as st
import numpy as np
import pandas as pd
from joblib import load
import zipfile
import base64
import os

# -----------------------------
# Load trained model
# -----------------------------
model = load("gold_price_model.joblib")

# -----------------------------
# Load historical data
# -----------------------------
zip_path = "Gold_Price.zip"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    with zip_ref.open('gld_price_data.csv') as file:
        gold_data = pd.read_csv(file)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Gold Price Predictor",
    page_icon="💰",
    layout="wide"
)
# -----------------------------
# Background Image
# -----------------------------
def add_bg_image(image_file):
    with open(image_file, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>

        .stApp {{
            background-image:
                linear-gradient(
                    rgba(250,245,232,0.78),
                    rgba(255,255,255,0.82)
                ),
                url("data:image/jpg;base64,{encoded}");

            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .block-container {{
            max-width: 1100px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }}

        /* -----------------------------
           Header
        ----------------------------- */

        .main-title {{
            text-align: center;
            font-size: 44px;
            font-weight: 800;
            letter-spacing: 0.4px;
            margin-bottom: 8px;
            color: #000000 !important;
            text-shadow: 0 2px 12px rgba(255,255,255,0.6);
        }}

        .subtitle {{
            text-align: center;
            font-size: 17px;
            font-weight: 500;
            margin-bottom: 30px;
            color: #000000 !important;
        }}

        /* -----------------------------
           Section Heading
        ----------------------------- */

        .section-title {{
            font-size: 26px;
            font-weight: 700;
            margin-top: 22px;
            margin-bottom: 16px;
            color: #000000 !important;
        }}

        /* -----------------------------
           Number Inputs
        ----------------------------- */

        div[data-testid="stNumberInput"] {{
            margin-bottom: 18px;
        }}

        div[data-testid="stNumberInput"] label {{
            color: #000000 !important;
            font-size: 16px !important;
            font-weight: 700 !important;
        }}

        div[data-testid="stNumberInput"] input {{
            background-color: #ffffff !important;
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;

            border: 1px solid #c9b27c !important;
            border-radius: 10px !important;

            font-size: 17px !important;
            font-weight: 600 !important;

            padding: 10px !important;
        }}

        div[data-testid="stNumberInput"] input:focus {{
            background-color: #ffffff !important;
            color: #000000 !important;
            -webkit-text-fill-color: #000000 !important;

            border: 2px solid #b8860b !important;
            box-shadow: none !important;
        }}

        /* Number input +/- buttons */

        div[data-testid="stNumberInput"] button {{
            color: #000000 !important;
        }}

        /* -----------------------------
           Prediction Button
        ----------------------------- */

        div.stButton > button,
        button[kind="primaryFormSubmit"] {{
            width: 100%;
            height: 56px;

            border-radius: 12px;

            font-size: 17px;
            font-weight: 700;

            background: linear-gradient(
                135deg,
                #d8a52f,
                #b87d12
            ) !important;

            color: #ffffff !important;
            border: none;

            box-shadow:
                0 8px 18px rgba(184,125,18,0.35);

            transition:
                transform 0.15s ease,
                box-shadow 0.15s ease;
        }}

        div.stButton > button:hover,
        button[kind="primaryFormSubmit"]:hover {{
            transform: translateY(-1px);

            box-shadow:
                0 10px 22px rgba(184,125,18,0.42);
        }}

        /* -----------------------------
           Prediction Result Card
        ----------------------------- */

        .result-card {{
            background:
                linear-gradient(
                    135deg,
                    rgba(255,255,255,0.96),
                    rgba(255,245,210,0.96)
                );

            padding: 32px 24px;

            border-radius: 20px;

            text-align: center;

            box-shadow:
                0 12px 28px rgba(87,62,15,0.18);

            border:
                1px solid rgba(199,145,38,0.25);

            margin-top: 24px;
            margin-bottom: 24px;
        }}

        .result-title {{
            font-size: 18px;
            font-weight: 700;

            color: #6b4d10 !important;

            margin-bottom: 10px;
            letter-spacing: 0.2px;
        }}

        .result-price {{
            font-size: 42px;
            font-weight: 800;

            color: #1f6b41 !important;

            line-height: 1.1;
        }}

        /* -----------------------------
           Progress Bar
        ----------------------------- */

        .stProgress > div > div {{
            background: linear-gradient(
                90deg,
                #d4a736,
                #9f6d12
            );
        }}

        /* -----------------------------
           General Text
        ----------------------------- */

        .stMarkdown p,
        .stMarkdown li,
        .stMarkdown strong,
        .stMarkdown div,
        .stWrite p,
        .stWrite div,
        .stWrite strong,
        .stSuccess > div,
        .stSuccess > div > div,
        .stSuccess p,
        .stSuccess strong,
        .stInfo > div,
        .stInfo > div > div,
        .stInfo p,
        .stInfo strong,
        .stAlert > div,
        .stAlert > div > div,
        .stAlert p,
        .stAlert strong,
        div[data-testid="stVerticalBlock"] p,
        div[data-testid="stVerticalBlock"] strong,
        div[data-testid="stVerticalBlock"] div {{
            color: #000000 !important;
        }}

        /* -----------------------------
           Footer
        ----------------------------- */

        .footer {{
            text-align: center;

            margin-top: 35px;

            font-size: 13px;

            color: #000000 !important;

            opacity: 0.83;

            font-weight: 600;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )


add_bg_image("goldpic.jpg")


# -----------------------------
# Header
# -----------------------------

st.markdown(
    '<div class="main-title">💰 Gold Price Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning based gold price prediction using market indicators'
    '</div>',
    unsafe_allow_html=True
)


# -----------------------------
# Input Section
# -----------------------------

st.markdown(
    '<div class="section-title">📊 Enter Market Indicators</div>',
    unsafe_allow_html=True
)


# -----------------------------
# Input Form
# -----------------------------

with st.form("gold_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        SPX = st.number_input(
            "SPX Value",
            value=1200.0,
            help="Enter the S&P 500 index value"
        )

        USO = st.number_input(
            "USO Value",
            value=150.0,
            help="Enter the US Oil Fund value"
        )

    with col2:

        SLV = st.number_input(
            "SLV Value",
            value=17.0,
            help="Enter the Silver ETF value"
        )

        EURUSD = st.number_input(
            "EUR/USD Value",
            value=1.10,
            help="Enter the EUR/USD exchange rate"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])

    with predict_col2:

        predict_button = st.form_submit_button(
            "🔮 Predict Gold Price",
            use_container_width=True
        )


# -----------------------------
# Prediction
# -----------------------------

if predict_button:

    input_data = np.array([
        [SPX, USO, SLV, EURUSD]
    ])

    prediction = model.predict(input_data)

    # -----------------------------
    # Prediction Result
    # -----------------------------

    predicted_usd = prediction[0]

    # USD to INR conversion
    usd_to_inr = 88.0
    predicted_inr = predicted_usd * usd_to_inr

    st.markdown(
        '<div class="section-title">💰 Predicted Gold Price</div>',
        unsafe_allow_html=True
    )

    st.markdown(
    f'<div style="text-align:center; margin:20px 0 30px 0;">'
    f'<div style="color:#000000; font-size:36px; font-weight:800;">'
    f'$ {predicted_usd:.2f}'
    f'</div>'
    f'<div style="color:#000000; font-size:22px; font-weight:600; margin-top:10px;">'
    f'&#8377; {predicted_inr:,.2f}'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True
)

    # -----------------------------
    # Feature Importance
    # -----------------------------

    feature_names = [
        "SPX",
        "USO",
        "SLV",
        "EUR/USD"
    ]

    if hasattr(model, "feature_importances_"):

        global_importance = model.feature_importances_

        local_impact = (
            global_importance *
            input_data[0]
        )

        local_impact = (
            local_impact /
            local_impact.sum()
        )

        explanation_data = list(
            zip(
                feature_names,
                local_impact
            )
        )

        explanation_data.sort(
            key=lambda x: x[1],
            reverse=True
        )

        st.markdown(
            '<div class="section-title">'
            '📌 Feature Importance Overview'
            '</div>',
            unsafe_allow_html=True
        )

        for feature, impact in explanation_data:
            percent = round(impact * 100, 2)
            st.write(f"**{feature}** — {percent}%")
            st.progress(float(impact))

        top_feature = explanation_data[0][0]
        st.success(f"📈 Main contributing feature: **{top_feature}**")


# -----------------------------
# Disclaimer
# -----------------------------

st.info(
    "⚠️ This application is for educational purposes only "
    "and is not intended for live trading or financial advice."
)


# -----------------------------
# Footer
# -----------------------------

st.markdown(
    '<div class="footer">'
    'Gold Price Prediction • Machine Learning Project'
    '</div>',
    unsafe_allow_html=True
)