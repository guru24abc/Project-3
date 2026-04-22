import streamlit as st
import numpy as np
import joblib

# Load model & tools
model = joblib.load("forest_model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

cover_type_map = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz"
}

st.title("Forest Cover Type Prediction")

# Inputs
Elevation = st.number_input("Elevation")
Aspect = st.number_input("Aspect")
Slope = st.number_input("Slope")

Hydrology_H = st.number_input("Horizontal Distance to Hydrology")
Hydrology_V = st.number_input("Vertical Distance to Hydrology")

Roadways = st.number_input("Distance to Roadways")

Hillshade9 = st.number_input("Hillshade 9am")
HillshadeNoon = st.number_input("Hillshade Noon")
Hillshade3 = st.number_input("Hillshade 3pm")

FirePoints = st.number_input("Distance to Fire Points")

# ADD THESE (you missed them earlier)
Wilderness = st.number_input("Wilderness Area")
Soil = st.number_input("Soil Type")

if st.button("Predict"):

    # Derived features (MANDATORY)
    Hydrology_Diff = Hydrology_H - Hydrology_V
    Shade_Diff = Hillshade9 - Hillshade3

    # Final input (ORDER MUST MATCH TRAINING)
    data = np.array([[Elevation, Aspect, Slope,
                      Hydrology_H, Hydrology_V,
                      Roadways,
                      Hillshade9, HillshadeNoon, Hillshade3,
                      FirePoints,
                      Wilderness, Soil,
                      Hydrology_Diff, Shade_Diff]])

    data = scaler.transform(data)

    prediction = model.predict(data)
    st.write("Raw Prediction:", prediction)
    result = le.inverse_transform(prediction)
    predicted_class = prediction[0]
    predicted_name = cover_type_map.get(predicted_class, "Unknown")

    st.success(f"Predicted Forest Type: {predicted_name}")