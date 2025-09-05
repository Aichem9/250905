
# streamlit_app.py
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import plotly.express as px
from io import StringIO
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report
import os

st.set_page_config(
    page_title="pH RGB 데이터 시각화 & 예측",
    layout="wide",
    page_icon="🧪",
    initial_sidebar_state="expanded",
)

# -----------------------------
# 유틸
# -----------------------------
@st.cache_data(show_spinner=False)
def load_csv(uploaded_file: bytes | None, default_path: str | None = None) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if default_path and os.path.exists(default_path):
        return pd.read_csv(default_path)
    raise FileNotFoundError("CSV를 찾을 수 없습니다.")

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    lower = [c.lower() for c in cols]
    mapping = {}
    for c in cols:
        cl = c.lower()
        if "red" == cl or cl.startswith("r"):
            mapping[c] = "red"
        elif "green" == cl or cl.startswith("g"):
            mapping[c] = "green"
        elif "blue" == cl or cl.startswith("b"):
            mapping[c] = "blue"
        elif "label" == cl or "ph" == cl:
            mapping[c] = "label"
        else:
            mapping[c] = c
    ndf = df.rename(columns=mapping).copy()
    ordered = [c for c in ["red", "green", "blue", "label"] if c in ndf.columns]
    rest = [c for c in ndf.columns if c not in ordered]
    ndf = ndf[ordered + rest]
    return ndf

def color_hex(r, g, b):
    r = int(np.clip(r, 0, 255))
    g = int(np.clip(g, 0, 255))
    b = int(np.clip(b, 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"

# -----------------------------
# 사이드바
# -----------------------------
st.sidebar.title("⚙️ 설정")
uploaded = st.sidebar.file_uploader("CSV 업로드", type=["csv"], accept_multiple_files=False)
default_csv_path = "ph-data.csv"

with st.sidebar.expander("예상 컬럼"):
    st.caption("`red, green, blue, label` (pH 0~14 정수 레이블)")

try:
    df = load_csv(uploaded, default_csv_path)
except Exception as e:
    st.error(f"데이터를 불러오지 못했습니다: {e}")
    st.stop()

df = normalize_columns(df)

if not all(c in df.columns for c in ["red", "green", "blue", "label"]):
    st.warning("필수 컬럼(red, green, blue, label)이 모두 존재하지 않습니다.")

st.title("🧪 pH RGB 데이터 시각화 & 예측")
st.caption("RGB 센서/이미지에서 추출한 `red, green, blue` 값으로 pH(0~14)를 분류")

n_rows, n_cols = df.shape
st.markdown(f"**샘플 수:** {n_rows:,} | **컬럼 수:** {n_cols}")
with st.expander("데이터 미리보기", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

unique_labels = sorted(df["label"].dropna().unique().tolist()) if "label" in df.columns else []
selected_labels = st.sidebar.multiselect("라벨 선택 (pH)", unique_labels, default=unique_labels)
filtered = df[df["label"].isin(selected_labels)] if "label" in df.columns else df.copy()

tab_overview, tab_dist, tab_rel, tab_model = st.tabs(["📊 개요", "📈 분포", "🔗 관계", "🤖 예측 실험"])

with tab_overview:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("라벨 분포")
        if "label" in filtered.columns:
            counts = filtered["label"].value_counts().reset_index()
            counts.columns = ["label", "count"]
            chart = alt.Chart(counts).mark_bar().encode(
                x=alt.X("label:O", title="pH"),
                y=alt.Y("count:Q", title="개수"),
                tooltip=["label", "count"],
            ).properties(height=300)
            st.altair_chart(chart, use_container_width=True)
    with c2:
        st.subheader("요약 통계")
        st.dataframe(filtered.describe().T, use_container_width=True)
