from src.data_loader import load_transactions, load_patterns, merge_data
from src.feature_engineering import add_time_features, select_features, fix_cat_features
from src.train_model import train_catboost
import os


def main():

    # LOAD
    trx = load_transactions("data/transactions.csv")
    patterns = load_patterns("data/patterns.csv")

    # MERGE
    df = merge_data(trx, patterns)

    # FEATURE ENGINEERING
    df = add_time_features(df)

    # SPECIFY CATEGORICAL FEATURES
    cat_features = [
        # уточни имена колонок по print(df.columns)
        "Модель телефона из самой последней сессии (по времени) перед transdate",
        "Версия ОС из самой последней сессии перед transdate"
    ]

    df = fix_cat_features(df, cat_features)

    exclude_cols = ["cst_dim_id", "transdate", "transdatetime", "docno", "direction", "target"]
    

    X, y, num_features = select_features(df, cat_features, exclude_cols)

    # TRAIN
    cat_idx = [X.columns.get_loc(c) for c in cat_features]

    model = train_catboost(X, y, cat_idx, use_smote=False)

    # SAVE
    os.makedirs("model", exist_ok=True)
    model.save_model("model/antifraud_model.cbm")

    print("Model saved successfully.")


if __name__ == "__main__":
    main()
