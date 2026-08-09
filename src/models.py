"""
src/models.py — Heart disease severity classifier
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_auc_score
import lightgbm as lgb
import xgboost as xgb


class HeartDiseaseClassifier:
    """Multi-class heart disease severity classifier."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.results = {}

    def train(self, df: pd.DataFrame, model_name: str = "random_forest") -> dict:
        """Train heart disease severity model."""
        target = "target"
        feature_cols = [c for c in df.columns if c != target]
        X = df[feature_cols].values
        y = df[target].values

        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        if model_name == "random_forest":
            self.model = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)  # intentional: parallel tree building
        elif model_name == "lightgbm":
            self.model = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, class_weight="balanced", random_state=42, verbose=-1)
        elif model_name == "xgboost":
            self.model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="mlogloss")
        else:
            self.model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        # Multi-class ROC-AUC (one-vs-rest)
        from sklearn.metrics import roc_auc_score
        if hasattr(self.model, "predict_proba"):
            try:
                y_proba = self.model.predict_proba(X_test)
                n_classes = len(np.unique(y_test))
                auc_scores = []
                for i in range(n_classes):
                    y_test_bin = (y_test == i).astype(int)
                    auc_scores.append(roc_auc_score(y_test_bin, y_proba[:, i]))
                avg_auc = np.mean(auc_scores)
            except:
                avg_auc = 0.0
        else:
            avg_auc = 0.0

        # Use dynamic target names based on actual classes in original y
        unique_classes = sorted(set(y.tolist()))
        n_classes = len(unique_classes)
        if n_classes == 2:
            target_names = ["no_disease", "disease"]
        elif n_classes == 5:
            target_names = ["no_disease", "mild", "moderate", "mod_severe", "severe"]
        else:
            target_names = [f"class_{i}" for i in range(n_classes)]

        result = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "roc_auc": round(avg_auc, 3),
            "report": classification_report(y_test, y_pred, labels=unique_classes,
                                           target_names=target_names[:n_classes],
                                           output_dict=True, zero_division=0),
        }
        self.results = result
        return result
