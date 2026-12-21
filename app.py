import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

st.sidebar.title("🌱 About Project")
st.sidebar.write("This project predicts crop yield using machine learning based on cost and location factors.")

FEATURES = [
    "Crop",
    "State",
    "Cost of Cultivation (`/Hectare) A2+FL",
    "Cost of Cultivation (`/Hectare) C2",
    "Cost of Production (`/Quintal) C2",
]
TARGET = "Yield (Quintal/ Hectare)"
REQUIRED_COLUMNS = FEATURES + [TARGET]


@st.cache_resource
def train_model(data: pd.DataFrame):
    data = data.dropna(subset=REQUIRED_COLUMNS).copy()
    crop_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    data["Crop"] = crop_encoder.fit_transform(data["Crop"])
    data["State"] = state_encoder.fit_transform(data["State"])

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(data[FEATURES], data[TARGET])
    return model, crop_encoder, state_encoder


# -------------------------
# TITLE
# -------------------------
st.title("🌾 Agriculture Crop Yield Prediction")
st.markdown("### Predict crop yield using Machine Learning (Random Forest Model)")

@st.cache_data
def load_dataset():
    data = pd.read_csv("datafile.csv")
    data.columns = data.columns.str.strip()
    return data


df = load_dataset()
missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
if missing_columns:
    st.error(f"The dataset is missing required columns: {', '.join(missing_columns)}")
    st.stop()

df = df.dropna(subset=REQUIRED_COLUMNS)
if df.empty:
    st.error("The dataset has no complete rows available for training.")
    st.stop()

model, le_crop, le_state = train_model(df)

st.subheader("Enter Details")
with st.form("prediction_form", clear_on_submit=True):
    crop = st.selectbox("Crop", le_crop.classes_)
    state = st.selectbox("State", le_state.classes_)
    cost_cultivation = st.number_input("Cost of Cultivation", min_value=0.0)
    cost_c2 = st.number_input("Cost of Cultivation C2", min_value=0.0)
    cost_production = st.number_input("Cost of Production", min_value=0.0)
    predict = st.form_submit_button("Predict")

if predict:
    input_data = pd.DataFrame(
        [[
            le_crop.transform([crop])[0],
            le_state.transform([state])[0],
            cost_cultivation,
            cost_c2,
            cost_production,
        ]],
        columns=FEATURES,
    )
    result = model.predict(input_data)
    st.success(f"🌾 Estimated Yield: {result[0]:.2f} Quintal/Hectare")

with st.expander("📊 Dataset information"):
    st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    st.dataframe(df.head())

st.markdown("---")
st.subheader("📈 Data Visualization")

if st.checkbox("Show Average Yield by Crop"):
    crop_data = df.groupby("Crop")[TARGET].mean()
    st.bar_chart(crop_data)

if st.checkbox("Show Average Yield by State"):
    state_data = df.groupby("State")[TARGET].mean()
    st.bar_chart(state_data)
