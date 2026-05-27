"""
ml_pipeline.py
Full ML pipeline for precipitation classification.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from sklearn.feature_selection import SelectFromModel
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────────────────────────────────────

EXCLUDE_LEAKAGE = {
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "precipitation_hours",          # direct indicator of rain
}

CANDIDATE_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "daylight_duration",
    "sunshine_duration",
    "relative_humidity_2m_max",
    "relative_humidity_2m_min",
    "dew_point_2m_max",
    "dew_point_2m_min",
    "surface_pressure_max",
    "surface_pressure_min",
]


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features from raw daily data."""
    df = df.copy()

    if "temperature_2m_max" in df and "temperature_2m_min" in df:
        df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]

    if "relative_humidity_2m_max" in df and "relative_humidity_2m_min" in df:
        df["humidity_range"] = df["relative_humidity_2m_max"] - df["relative_humidity_2m_min"]
        df["humidity_mean"] = (df["relative_humidity_2m_max"] + df["relative_humidity_2m_min"]) / 2

    if "dew_point_2m_max" in df and "dew_point_2m_min" in df:
        df["dew_point_mean"] = (df["dew_point_2m_max"] + df["dew_point_2m_min"]) / 2

    if "surface_pressure_max" in df and "surface_pressure_min" in df:
        df["pressure_range"] = df["surface_pressure_max"] - df["surface_pressure_min"]
        df["pressure_mean"] = (df["surface_pressure_max"] + df["surface_pressure_min"]) / 2

    if "sunshine_duration" in df and "daylight_duration" in df:
        df["sunshine_fraction"] = (
            df["sunshine_duration"] / df["daylight_duration"].replace(0, np.nan)
        ).fillna(0)

    # Calendar features
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"])
        df["month"] = dt.dt.month
        df["day_of_year"] = dt.dt.dayofyear
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def _select_features(X: pd.DataFrame, y: pd.Series):
    """Use Random Forest importance to select features (SelectFromModel)."""
    selector_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    selector_rf.fit(X, y)
    selector = SelectFromModel(selector_rf, prefit=True, threshold="mean")
    mask = selector.get_support()
    selected = X.columns[mask].tolist()
    if len(selected) < 5:
        # fallback: top-10 by importance
        importances = pd.Series(selector_rf.feature_importances_, index=X.columns)
        selected = importances.nlargest(10).index.tolist()
    return selected, selector_rf.feature_importances_


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline class
# ──────────────────────────────────────────────────────────────────────────────

class WeatherMLPipeline:
    def __init__(self):
        self.selected_features = None
        self.feature_importances_ = None
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.confusion = None

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, df_raw: pd.DataFrame):
        """Full fit: feature engineering → selection → train/eval multiple models."""
        df = _engineer_features(df_raw)

        # Target variable (no leakage)
        y = (df["precipitation_sum"].fillna(0) > 0).astype(int)

        # Build feature matrix
        available = [c for c in CANDIDATE_FEATURES + [
            "temp_range", "humidity_range", "humidity_mean",
            "dew_point_mean", "pressure_range", "pressure_mean",
            "sunshine_fraction", "month_sin", "month_cos", "day_of_year",
        ] if c in df.columns and c not in EXCLUDE_LEAKAGE]

        X = df[available].copy()
        X = X.fillna(X.median(numeric_only=True))

        # Feature selection
        self.selected_features, raw_importance = _select_features(X, y)
        self.feature_importances_ = dict(zip(available, raw_importance))
        X_sel = X[self.selected_features]

        # Train / test split (stratified)
        X_train, X_test, y_train, y_test = train_test_split(
            X_sel, y, test_size=0.2, random_state=42, stratify=y
        )

        # Handle class imbalance with SMOTE
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        # Scale
        X_train_sc = self.scaler.fit_transform(X_train_res)
        X_test_sc = self.scaler.transform(X_test)

        # Models to compare
        candidates = {
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=1000, C=1.0, random_state=42
            ),
            "KNN": KNeighborsClassifier(n_neighbors=7),
            "SVM": SVC(probability=True, kernel="rbf", C=1.0, random_state=42),
        }

        best_f1 = -1
        for name, model in candidates.items():
            model.fit(X_train_sc, y_train_res)
            y_pred = model.predict(X_test_sc)
            y_proba = model.predict_proba(X_test_sc)[:, 1]

            metrics = {
                "accuracy":  round(accuracy_score(y_test, y_pred), 4),
                "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
                "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
                "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
            }
            self.results[name] = metrics

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                self.best_model = model
                self.best_model_name = name
                self.confusion = confusion_matrix(y_test, y_pred)

        return self

    def predict(self, df_raw: pd.DataFrame):
        """Predict precipitation (0/1) and probability for new data."""
        df = _engineer_features(df_raw)

        X = df.reindex(columns=self.selected_features)
        X = X.fillna(X.median(numeric_only=True))

        # Fill any remaining NaN with 0
        X = X.fillna(0)

        X_sc = self.scaler.transform(X)
        preds = self.best_model.predict(X_sc)
        probas = self.best_model.predict_proba(X_sc)[:, 1]
        return preds, probas

    def get_feature_importance(self) -> pd.DataFrame | None:
        """Return sorted feature importances DataFrame."""
        if self.feature_importances_ is None:
            return None
        fi = pd.DataFrame(
            list(self.feature_importances_.items()),
            columns=["feature", "importance"],
        ).sort_values("importance", ascending=False)
        # Keep only selected features
        fi = fi[fi["feature"].isin(self.selected_features)]
        return fi.reset_index(drop=True)
