import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("linear_model.pkl")

st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California House Price Prediction")
st.write(
    "Enter housing details below to estimate house price."
)

col1, col2 = st.columns(2)

with col1:

    income = st.slider(
        "Median Income",
        0.5,
        15.0,
        5.0
    )

    age = st.slider(
        "House Age",
        1,
        60,
        20
    )

    rooms = st.slider(
        "Average Rooms",
        1.0,
        15.0,
        5.0
    )

    bedrooms = st.slider(
        "Average Bedrooms",
        0.5,
        5.0,
        1.0
    )

with col2:

    population = st.slider(
        "Population",
        100,
        35000,
        1000
    )

    households = st.slider(
        "Households",
        100,
        6000,
        500
    )

    latitude = st.slider(
        "Latitude",
        32.0,
        42.0,
        34.0
    )

    longitude = st.slider(
        "Longitude",
        -125.0,
        -114.0,
        -118.0
    )

if st.button("Predict Price"):

    data = np.array([[
        income,
        age,
        rooms,
        bedrooms,
        population,
        households,
        latitude,
        longitude
    ]])

    prediction = model.predict(data)[0]

    st.success(
        f"Estimated House Price: ${prediction*100000:,.0f}"
    )

st.markdown("---")
st.caption(
    "Built using Linear Regression + Streamlit"
)