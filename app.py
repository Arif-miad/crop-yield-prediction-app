import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Crop Yield Prediction Dashboard",
    page_icon="🌾",
    layout="wide"
)

# ---------------- DARK THEME ----------------
st.markdown("""
<style>
body { background-color: #0E1117; color: white; }
[data-testid="metric-container"] {
    background-color: #1f2937;
    border-radius: 10px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- BANNER ----------------
# Load image
img = Image.open("assets/banner.png")

# Resize image (approx 30% of original height)
w, h = img.size
new_height = int(h * 0.3)   # 30% height
img = img.resize((w, new_height))

# Show in Streamlit
st.image(img, use_container_width=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/crop-yield.csv")

# ---------------- LOAD MODELS ----------------
model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# ---------------- TITLE ----------------
st.title("🌾 Crop Yield Prediction & Analytics Dashboard")

# ---------------- KPI CARDS ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("🌱 Avg Yield", f"{df['Crop_Yield_ton_per_hectare'].mean():.2f} t/ha")
k2.metric("📈 Max Yield", f"{df['Crop_Yield_ton_per_hectare'].max():.2f}")
k3.metric("📉 Min Yield", f"{df['Crop_Yield_ton_per_hectare'].min():.2f}")
k4.metric("📊 Total Records", df.shape[0])

st.markdown("---")

# ================= ANALYTICS =================
st.subheader("📊 Advanced Data Analytics")

# ---- Histogram ----
fig_hist = px.histogram(
    df,
    x="Crop_Yield_ton_per_hectare",
    nbins=30,
    title="Crop Yield Distribution",
    template="plotly_dark"
)
st.plotly_chart(fig_hist, use_container_width=True)

# ---- Bar: Region vs Yield ----
region_yield = df.groupby("Region")["Crop_Yield_ton_per_hectare"].mean().reset_index()
fig_region = px.bar(
    region_yield,
    x="Region",
    y="Crop_Yield_ton_per_hectare",
    color="Region",
    title="Average Yield by Region",
    template="plotly_dark"
)
st.plotly_chart(fig_region, use_container_width=True)

# ---- Pie: Crop Type ----
fig_pie = px.pie(
    df,
    names="Crop_Type",
    title="Crop Type Distribution",
    template="plotly_dark"
)
st.plotly_chart(fig_pie, use_container_width=True)

# ---- Season Count (BUG-FREE FIX) ----
season_count = df["Season"].value_counts().reset_index()
season_count.columns = ["Season", "Count"]
fig_season = px.bar(
    season_count,
    x="Season",
    y="Count",
    color="Season",
    text="Count",
    title="Season Count",
    template="plotly_dark"
)
st.plotly_chart(fig_season, use_container_width=True)

# ---- Scatter ----
fig_scatter = px.scatter(
    df,
    x="Rainfall",
    y="Crop_Yield_ton_per_hectare",
    color="Crop_Type",
    title="Rainfall vs Crop Yield",
    template="plotly_dark"
)
st.plotly_chart(fig_scatter, use_container_width=True)

# ---- Box Plot ----
fig_box = px.box(
    df,
    x="Season",
    y="Crop_Yield_ton_per_hectare",
    color="Season",
    title="Yield Distribution by Season",
    template="plotly_dark"
)
st.plotly_chart(fig_box, use_container_width=True)

# ---- Correlation Heatmap ----
corr = df.select_dtypes(include=np.number).corr()
fig_heatmap = px.imshow(
    corr,
    title="Feature Correlation Heatmap",
    template="plotly_dark"
)
st.plotly_chart(fig_heatmap, use_container_width=True)

st.markdown("---")

# ================= PREDICTION =================
st.subheader("🔮 Crop Yield Prediction")

# --- Inputs ---
c1, c2, c3 = st.columns(3)
with c1:
    N = st.number_input("Nitrogen (N)", 0.0)
    P = st.number_input("Phosphorus (P)", 0.0)
    K = st.number_input("Potassium (K)", 0.0)
    Soil_pH = st.number_input("Soil pH", 0.0)

with c2:
    Soil_Moisture = st.number_input("Soil Moisture", 0.0)
    Organic_Carbon = st.number_input("Organic Carbon", 0.0)
    Temperature = st.number_input("Temperature (°C)", 0.0)
    Humidity = st.number_input("Humidity", 0.0)

with c3:
    Rainfall = st.number_input("Rainfall", 0.0)
    Sunlight = st.number_input("Sunlight Hours", 0.0)
    Wind_Speed = st.number_input("Wind Speed", 0.0)
    Altitude = st.number_input("Altitude", 0.0)

Soil_Type = st.selectbox("Soil Type", df["Soil_Type"].unique())
Region = st.selectbox("Region", df["Region"].unique())
Season = st.selectbox("Season", df["Season"].unique())
Crop_Type = st.selectbox("Crop Type", df["Crop_Type"].unique())
Irrigation = st.selectbox("Irrigation Type", df["Irrigation_Type"].unique())

Fertilizer = st.number_input("Fertilizer Used", 0.0)
Pesticide = st.number_input("Pesticide Used", 0.0)

# --- Encode categorical safely ---
def encode(col, val):
    return df[col].astype("category").cat.categories.tolist().index(val)

if st.button("🚀 Predict Yield"):
    input_data = np.array([[
        N, P, K, Soil_pH, Soil_Moisture,
        encode("Soil_Type", Soil_Type),
        Organic_Carbon, Temperature, Humidity, Rainfall,
        Sunlight, Wind_Speed,
        encode("Region", Region),
        Altitude,
        encode("Season", Season),
        encode("Crop_Type", Crop_Type),
        encode("Irrigation_Type", Irrigation),
        Fertilizer, Pesticide
    ]])

    input_scaled = scaler.transform(input_data)
    pred = model.predict(input_scaled)[0]

    st.success(f"🌱 Predicted Crop Yield: **{pred:.2f} ton/hectare**")

    result_df = pd.DataFrame(input_data, columns=[
        "N","P","K","Soil_pH","Soil_Moisture","Soil_Type",
        "Organic_Carbon","Temperature","Humidity","Rainfall",
        "Sunlight_Hours","Wind_Speed","Region","Altitude",
        "Season","Crop_Type","Irrigation_Type",
        "Fertilizer_Used","Pesticide_Used"
    ])
    result_df["Predicted_Crop_Yield"] = round(pred, 2)

    st.download_button(
        "⬇️ Download Prediction (CSV)",
        result_df.to_csv(index=False),
        "crop_yield_prediction.csv",
        "text/csv"
    )

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<center>© 2025 | Developed by <b>arifnurallan</b> 🌾</center>",
    unsafe_allow_html=True
)
