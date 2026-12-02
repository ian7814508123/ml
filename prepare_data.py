"""下載並清理 Seaborn Titanic 資料集，匯出模型可直接使用的 CSV。"""

from pathlib import Path

import pandas as pd
import seaborn as sns


OUTPUT_PATH = Path(__file__).with_name("titanic_clean.csv")


def main() -> None:
    """補齊必要欄位的空值、轉換類別欄位，並輸出清理後資料。"""
    data = sns.load_dataset("titanic")
    columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    data = data.loc[:, columns].copy()

    # 以各欄位中位數補齊連續數值，以眾數補齊登船港口。
    data["age"] = data["age"].fillna(data["age"].median())
    data["fare"] = data["fare"].fillna(data["fare"].median())
    data["embarked"] = data["embarked"].fillna(data["embarked"].mode().iloc[0])

    # 將性別與登船港口轉成數值，讓隨機森林可以直接使用。
    data["sex"] = data["sex"].map({"male": 0, "female": 1})
    data["embarked"] = data["embarked"].map({"C": 0, "Q": 1, "S": 2})

    if data.isna().any().any():
        raise ValueError("資料清理後仍有空值，請檢查欄位轉換規則。")

    data.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"已輸出 {len(data)} 筆資料至：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
