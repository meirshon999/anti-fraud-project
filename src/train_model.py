from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, fbeta_score


def train_catboost(X, y, cat_features_idx, use_smote=False):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    if use_smote:
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        depth=6,
        learning_rate=0.05,
        iterations=500,
        random_state=42,
        verbose=50
    )

    model.fit(
        X_train, y_train,
        cat_features=cat_features_idx,
        eval_set=(X_test, y_test),
        use_best_model=True
    )

    # METRICS
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("Precision:", precision_score(y_test, preds))
    print("Recall:", recall_score(y_test, preds))
    print("F1:", f1_score(y_test, preds))
    print("F2:", fbeta_score(y_test, preds, beta=2))
    print("ROC-AUC:", roc_auc_score(y_test, proba))

    return model
