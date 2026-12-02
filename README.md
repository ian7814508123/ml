# 鐵達尼號生還預測

## 第一階段：清理並匯出資料

使用 Seaborn 內建的 Titanic 資料集。腳本會挑選模型需要的欄位、以中位數／眾數補齊空值，並將性別與登船港口轉換為數值，最後輸出 `titanic_clean.csv`。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python prepare_data.py
```

首次下載 Seaborn 資料集時需要網路連線。

## 第二階段：啟動 Streamlit App

```powershell
streamlit run titanic.py
```

在頁面輸入乘客資料並按下「預測生還機率」，App 會使用清理後 CSV 訓練的隨機森林模型顯示預測結果。
