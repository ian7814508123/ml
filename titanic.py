"""使用隨機森林預測乘客是否能在鐵達尼號事故中生還的 Streamlit App。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = Path(__file__).with_name("titanic_clean.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


@st.cache_resource
def train_model() -> tuple[RandomForestClassifier, pd.Series]:
    """讀取已清理的 CSV，並訓練隨機森林分類器。"""
    data = pd.read_csv(DATA_PATH)
    missing_columns = set(FEATURES + ["survived"]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(sorted(missing_columns))}")

    features = data[FEATURES]
    target = data["survived"]
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(features, target)
    return model, target


st.set_page_config(page_title="鐵達尼號生還預測", page_icon="🚢")
st.title("🚢 鐵達尼號生還預測")
st.write("請輸入乘客資料，使用隨機森林模型預測生還機率。")

if not DATA_PATH.exists():
    st.error("找不到 titanic_clean.csv。請先執行 `python prepare_data.py` 產生資料檔。")
    st.stop()

try:
    model, target = train_model()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"讀取或訓練資料時發生錯誤：{error}")
    st.stop()

st.caption(f"訓練資料共 {len(target)} 筆；生還比例 {target.mean():.1%}。")

with st.form("passenger_form"):
    sex_label = st.selectbox("性別", ["女性", "男性"])
    pclass = st.selectbox("船票艙等", [1, 2, 3], index=2)
    age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
    sibsp = st.number_input(
        "同行兄弟姊妹／配偶數", min_value=0, max_value=10, value=0, step=1
    )
    parch = st.number_input(
        "同行父母／子女數", min_value=0, max_value=10, value=0, step=1
    )
    fare = st.number_input("船票票價", min_value=0.0, value=32.0, step=1.0)
    embarked_label = st.selectbox(
        "登船港口", ["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"]
    )
    submitted = st.form_submit_button("預測生還機率")

if submitted:
    # 編碼方式與 prepare_data.py 的訓練資料轉換保持一致。
    embarked_code = {"南安普敦（S）": 2, "瑟堡（C）": 0, "皇后鎮（Q）": 1}
    passenger = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": 1 if sex_label == "女性" else 0,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked_code[embarked_label],
            }
        ],
        columns=FEATURES,
    )
    survival_probability = model.predict_proba(passenger)[0][
        list(model.classes_).index(1)
    ]
    if model.predict(passenger)[0] == 1:
        st.success(f"模型預測：較可能生還（生還機率 {survival_probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未生還（生還機率 {survival_probability:.1%}）")
