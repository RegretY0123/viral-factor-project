# Streamlit demo，直接调 common 里的提取和 build_features
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from common import extract_text_factor, extract_cover_factor, build_features


@st.cache_resource   # 缓存模型，避免 Streamlit 每次 rerun 都重新加载
def load_bundle():
    return joblib.load(config.MODEL_PATH)


bundle = load_bundle()
model = bundle["model"]
columns = bundle["columns"]
fill_values = bundle.get("fill_values", {})
threshold = bundle.get("threshold", 0.5)

st.title("短视频爆款潜力预测 Demo")
st.caption("输入标题、描述、封面、内容主题和时长，预测它成为爆款的概率")

# 内容主题下拉
keywords = sorted(c.replace("关键词_", "") for c in columns if c.startswith("关键词_"))
if not keywords:
    st.error("模型里没有关键词特征，请先运行 05_train_model.py 重新训练")
    st.stop()
keyword = st.selectbox("选择内容主题", keywords)

title = st.text_input("输入视频标题")
desc = st.text_area("视频描述（可选）", height=80)
duration = st.text_input("视频时长（秒），可选，留空用中位数")
cover_url = st.text_input("输入封面图 URL（可选）")


if st.button("预测爆款概率"):
    if not title.strip():
        st.warning("请先输入标题")
    else:
        with st.spinner("LLM 提取文本因子中..."):
            try:
                tf = extract_text_factor(title, desc)   # 与训练同口径，含描述
            except Exception as e:
                st.error(f"文本因子提取失败: {e}")
                st.stop()

        cf = {"亮度": np.nan, "饱和度": np.nan, "主色调": np.nan, "色彩丰富度": np.nan}
        if cover_url:
            try:
                cf = extract_cover_factor(cover_url)
            except Exception as e:
                st.warning(f"封面处理失败，用默认值: {e}")

        dur = np.nan
        if duration.strip():
            try:
                dur = float(duration)
            except ValueError:
                st.warning("时长请输入数字，已按留空处理")

        # 组装单条特征：复用 common.build_features，和训练完全一致
        feat = build_features(pd.DataFrame([{**tf, **cf, "时长秒": dur,
                                             "关键词": keyword, "标题": title, "描述": desc}]))

        # 用训练集的中位数填补缺失数值特征（封面/时长/LLM 失败留空时）
        for k, v in fill_values.items():
            if k in feat.columns and pd.isna(feat[k].iloc[0]):
                feat[k] = v

        feat = feat.reindex(columns=columns, fill_value=0)

        prob = model.predict_proba(feat)[0][1]
        verdict = "爆款" if prob >= threshold else "非爆款"

        st.metric("爆款概率", f"{prob:.1%}")
        st.write(f"判定（阈值 {threshold:.2f}）: **{verdict}**")
        st.progress(int(prob * 100))
        st.write("提取到的因子:", tf)
