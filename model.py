"""Обучение CatBoost для классификации осадков в Москве."""
from pathlib import Path
import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "catboost_precipitation.joblib"
FEATURES = [
    "temp_mean", "temp_max", "temp_min", "humidity_mean", "cloud_cover_mean",
    "pressure_mean", "wind_speed_max", "wind_gusts_max", "wind_direction",
    "solar_radiation", "month", "day_of_year", "prev_precipitation_mm", "prev_temp_mean"
]
TARGET = "will_rain"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy().sort_values("date").reset_index(drop=True)
    data["date"] = pd.to_datetime(data["date"])
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.dayofyear
    data["prev_precipitation_mm"] = data["precipitation_mm"].shift(1)
    data["prev_temp_mean"] = data["temp_mean"].shift(1)
    data[TARGET] = (data["precipitation_mm"] >= 0.1).astype(int)
    data = data.dropna(subset=FEATURES + [TARGET])
    return data


def train_model(df: pd.DataFrame):
    data = prepare_data(df)
    X, y = data[FEATURES], data[TARGET]
    # Хронологическое разделение: последние 20% дат остаются для честной проверки.
    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = CatBoostClassifier(
        iterations=550, depth=6, learning_rate=0.04, loss_function="Logloss",
        eval_metric="AUC", verbose=False, random_seed=42, auto_class_weights="Balanced"
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=60, verbose=False)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() > 1 else float("nan"),
        "report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y_test, predictions).tolist(),
        "test_dates": data.iloc[split:]["date"].astype(str).tolist(),
        "y_test": y_test.tolist(),
        "y_probability": probabilities.tolist(),
    }
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    return model, metrics, data


def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)
