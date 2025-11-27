import numpy as np
import pandas as pd

def add_time_features(df):
    df["transdatetime"] = df["transdatetime"].str.replace("'", "", regex=False)
    df["transdatetime"] = pd.to_datetime(df["transdatetime"])

    df["hour"] = df["transdatetime"].dt.hour
    df["weekday"] = df["transdatetime"].dt.weekday
    df["is_night"] = ((df["hour"] >= 0) & (df["hour"] <= 6)).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    return df

def fix_cat_features(df, cat_features):
    for col in cat_features:
        # Привести к строке
        df[col] = df[col].astype(str)
        
        # Заменить 'nan' и 'None' на строку
        df[col] = df[col].replace("nan", "unknown")
        df[col] = df[col].replace("None", "unknown")

        # Заменить настоящие NaN
        df[col] = df[col].fillna("unknown")
    
    return df

def select_features(df, cat_features, exclude_cols):
    # convert numeric
    for col in df.columns:
        if col not in cat_features + exclude_cols:
            df[col] = pd.to_numeric(df[col], errors="ignore")

    num_features = [
        col for col in df.columns
        if col not in exclude_cols + cat_features
        and np.issubdtype(df[col].dtype, np.number)
    ]

    X = df[cat_features + num_features]
    y = df["target"]

    return X, y, num_features
