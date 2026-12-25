import joblib
import pandas as pd
import streamlit as st

FEATURES = ["distance_km", "minutes", "night", "surge"]
models = joblib.load("fare_models.joblib")

st.title("Cab and Auto Fare Estimator")
st.caption("Short city trips, modelled on Mumbai meter rates (synthetic data)")

distance = st.number_input("Distance (km)", 1.5, 25.0, 5.0, 0.5)
minutes = st.number_input("Travel time (minutes)", 3, 150, 18)
hour = st.slider("Pickup hour (0-23)", 0, 23, 14)
surge = st.slider("Surge multiplier", 1.0, 2.0, 1.0, 0.1)
choice = st.radio("Vehicle type", ["Auto", "Cab"], horizontal=True)

night = int(hour < 5)
if not 2 * distance <= minutes <= 6 * distance:
    st.error(f"For {distance} km, enter a time between {2*distance:.0f} and {6*distance:.0f} minutes.")
    st.stop()

def predict(vehicle, s):
    row = pd.DataFrame([[distance, minutes, night, s]], columns=FEATURES)
    return float(models[vehicle].predict(row)[0])

fares = {v: predict(v, surge) for v in ["Auto", "Cab"]}
for col, (vehicle, fare) in zip(st.columns(2), fares.items()):
    col.metric(f"{vehicle} estimate", f"₹{fare:.0f}")

st.bar_chart(pd.DataFrame({"Fare (INR)": fares.values()}, index=fares.keys()))

extra = fares[choice] - predict(choice, 1.0)
st.write(f"**{choice}:** {'night' if night else 'day'} trip. Surge {surge:.1f}× adds about ₹{extra:.0f} over no surge.")
st.warning("This is an estimate, not a booked price. Tolls and actual traffic can change the fare.")
