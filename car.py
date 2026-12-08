from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚘",
    layout="wide",
)

# Animated styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #142c3e, #202044);
    color: #f4f7fb;
}
@keyframes float-in {
    from { opacity: 0; transform: translateY(22px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes glow {
    0%, 100% { box-shadow: 0 0 12px #22d3ee55; }
    50%      { box-shadow: 0 0 28px #a78bfa99; }
}
.hero {
    padding: 2rem;
    border-radius: 22px;
    background: linear-gradient(110deg, #2563eb, #7c3aed, #db2777);
    animation: float-in 0.9s ease-out;
}
.card {
    padding: 1.4rem;
    margin: 0.5rem 0;
    border: 1px solid #ffffff22;
    border-radius: 18px;
    background: #ffffff10;
    animation: float-in 0.8s ease-out;
}
div.stButton > button {
    border: 0;
    border-radius: 12px;
    color: white;
    font-weight: 700;
    background: linear-gradient(90deg, #06b6d4, #8b5cf6);
    animation: glow 2.5s infinite;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🚘 Car Price Predictor</h1>
    <p>Enter a few details and get an estimated price for your car.</p>
</div>
""", unsafe_allow_html=True)

# Keep the CSV in the same folder as this Python file.
csv_path = Path(__file__).with_name(r"D:\car_price_prediction\car_price_prediction_ (1).csv")

try:
    df = pd.read_csv(r"D:\car_price_prediction\car_price_prediction_ (1).csv")
except FileNotFoundError:
    st.error(
        f"Can't find the dataset: {csv_path.name}. "
        "Put the CSV in the same folder as car.py and include it in your deployment."
    )
    st.stop()

required = ["Year", "Engine Size", "Mileage", "Price"]
missing = [column for column in required if column not in df.columns]

if missing:
    st.error(f"CSV is missing these columns: {', '.join(missing)}")
    st.write("Columns found:", list(df.columns))
    st.stop()

# Clean required data and train the model
df = df.drop_duplicates().copy()
for column in required:
    df[column] = pd.to_numeric(df[column], errors="coerce")
df = df.dropna(subset=required)

if len(df) < 5:
    st.error("The dataset needs at least 5 complete rows to train the model.")
    st.stop()

X = df[["Year", "Engine Size", "Mileage"]]
y = df["Price"]

model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X, y)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Enter car details")

col1, col2, col3 = st.columns(3)

with col1:
    year = st.number_input(
        "Manufacturing year",
        min_value=int(df["Year"].min()),
        max_value=int(df["Year"].max()),
        value=int(df["Year"].median()),
        step=1,
    )

with col2:
    engine_size = st.number_input(
        "Engine size",
        min_value=float(df["Engine Size"].min()),
        max_value=float(df["Engine Size"].max()),
        value=float(df["Engine Size"].median()),
        step=0.1,
    )

with col3:
    mileage = st.number_input(
        "Mileage",
        min_value=float(df["Mileage"].min()),
        max_value=float(df["Mileage"].max()),
        value=float(df["Mileage"].median()),
        step=1000.0,
    )

st.markdown("</div>", unsafe_allow_html=True)

if st.button("✨ Predict car price", use_container_width=True):
    car = pd.DataFrame(
        [[year, engine_size, mileage]],
        columns=["Year", "Engine Size", "Mileage"],
    )
    prediction = model.predict(car)[0]

    st.markdown(
        f"""
        <div class="card">
            <h2>Estimated price</h2>
            <h1>💰 {prediction:,.2f}</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.balloons()
