import pandas as pd
from catboost import CatBoostClassifier

def load_model(path="model/antifraud_model.cbm"):
    model = CatBoostClassifier()
    model.load_model(path)
    return model


def predict(model, sample: dict):
    df = pd.DataFrame([sample])
    proba = model.predict_proba(df)[0][1]
    return proba
