import joblib
import pandas as pd
import streamlit as st


@st.cache_resource
def load_model():
    return joblib.load("house_model.pkl")


model = load_model()

st.title("House Price Predictor")
st.write("Move the sliders to update the predicted price.")

values = {
    "MedInc": st.slider("Median income (x $10,000)", 0.5, 15.0, 4.0),
    "HouseAge": st.slider("House age (years)", 1, 52, 25),
    "AveRooms": st.slider("Average rooms", 1.0, 10.0, 5.0),
    "AveOccup": st.slider("Average people per house", 1.0, 6.0, 3.0),
    "Latitude": st.slider("Latitude", 32.5, 42.0, 34.0),
    "Longitude": st.slider("Longitude", -124.3, -114.3, -118.0),
}

price = model.predict(pd.DataFrame([values]))[0] * 100000
st.metric("Predicted house price", f"${price:,.0f}")
