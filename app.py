from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = pd.read_csv(BASE / "diamonds.csv")
@st.cache_resource
def load_model():
    return joblib.load(BASE / "diamond_price_model.joblib")
model = load_model()
features = list(model.feature_names_in_)
st.set_page_config(page_title="Diamond Price", page_icon="💎")
st.title("Diamond Price Prediction")
st.write("Pirlanta ozelliklerini gir ve tahmini fiyati gor.")
with st.form("diamond"):
    row = {}
    cols = st.columns(2)
    for i, name in enumerate(features):
        with cols[i % 2]:
            if DATA[name].dtype == "object":
                opts = sorted(DATA[name].dropna().unique().tolist())
                row[name] = st.selectbox(name.title(), opts)
            else:
                row[name] = st.number_input(name, value=float(DATA[name].median()), min_value=float(DATA[name].min()), max_value=float(DATA[name].max()))
    submit = st.form_submit_button("Fiyati tahmin et", type="primary")
if submit:
    pred = float(model.predict(pd.DataFrame([row], columns=features))[0])
    st.metric("Tahmini fiyat", f"${pred:,.0f}")
with st.expander("Veri setini incele"):
    st.dataframe(DATA.head(10), use_container_width=True)
