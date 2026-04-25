"""
risk_scoring.py
---------------
Deloitte Client Engagement Analytics — Predictive Risk Scoring Module

Trains and evaluates three models for project risk assessment:
  1. Logistic Regression  — binary risk classifier (High/Critical vs Low/Medium)
  2. Random Forest        — multi-class risk category classifier + feature importance
  3. Linear Regression    — budget overrun amount forecasting

After training, the module scores the live engagement dataset
and appends risk_score, risk_category, risk_flags columns to the
processed CSV for Tableau consumption.

Usage:
    python risk_scoring.py
    python risk_scoring.py --input ../data/processed/engagement_analytics_output.csv
                           --output ../data/processed/engagement_analytics_scored.csv
                           --report ../reports/model_report.txt
"""

import argparse
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT  = os.path.join(BASE_DIR, "..", "data", "processed", "engagement_analytics_output.csv")
DEFAULT_OUTPUT = os.path.join(BASE_DIR, "..", "data", "processed", "engagement_analytics_scored.csv")
DEFAULT_REPORT = os.path.join(BASE_DIR, "..", "reports", "model_report.txt")

RISK_FEATURES = [
    "budget_consumed_pct",
    "days_overrun",
    "utilization_rate_pct",
    "profit_margin_pct",
    "client_satisfaction_score",
    "nps_score",
]

RISK_WEIGHTS = {
    "budget_consumed_pct":      0.35,
    "days_overrun":             0.25,
    "client_satisfaction_score": 0.20,
    "utilization_rate_pct":     0.10,
    "profit_margin_pct":        0.10,
}


# ---------------------------------------------------------------------------
# 1. Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive normalised risk sub-scores per feature."""
    df = df.copy()
    df["budget_risk"]   = (df["budget_consumed_pct"] / 100).clip(0, 1)
    df["schedule_risk"] = (df["days_overrun"] / 120).clip(0, 1)
    df["csat_risk"]     = (np.maximum(0, 4.0 - df["client_satisfaction_score"]) / 2.0).clip(0, 1)
    df["util_risk"]     = (np.maximum(0, 75 - df["utilization_rate_pct"]) / 25).clip(0, 1)
    df["margin_risk"]   = (np.maximum(0, 40 - df["profit_margin_pct"]) / 15).clip(0, 1)
    return df


def compute_weighted_risk_score(df: pd.DataFrame) -> pd.Series:
    """
    Weighted composite risk score [0.0, 1.0].
    Higher score = higher risk.
    """
    score = (
        df["budget_risk"]   * RISK_WEIGHTS["budget_consumed_pct"] +
        df["schedule_risk"] * RISK_WEIGHTS["days_overrun"] +
        df["csat_risk"]     * RISK_WEIGHTS["client_satisfaction_score"] +
        df["util_risk"]     * RISK_WEIGHTS["utilization_rate_pct"] +
        df["margin_risk"]   * RISK_WEIGHTS["profit_margin_pct"]
    ).round(2)
    return score


def assign_risk_category(score: pd.Series) -> pd.Series:
    return pd.cut(
        score,
        bins=[-0.01, 0.34, 0.64, 0.84, 1.01],
        labels=["Low", "Medium", "High", "Critical"],
    )


def build_risk_flags(df: pd.DataFrame) -> pd.Series:
    """Pipe-delimited human-readable flags per engagement."""
    def flags(row):
        f = []
        if row.get("budget_consumed_pct", 0) > 90:
            f.append("Budget Overrun Risk")
        if row.get("days_overrun", 0) > 0:
            f.append(f"Timeline Delay +{int(row['days_overrun'])}d")
        if row.get("client_satisfaction_score", 5) < 3.5:
            f.append("Low CSAT")
        if row.get("nps_score", 100) < 30:
            f.append("Low NPS")
        if row.get("utilization_rate_pct", 100) < 75:
            f.append("Low Utilisation")
        if row.get("profit_margin_pct", 100) < 35:
            f.append("Thin Margin")
        return "|".join(f) if f else "On Track"
    return df.apply(flags, axis=1)


# ---------------------------------------------------------------------------
# 2. Model Training
# ---------------------------------------------------------------------------

class RiskScoringModels:
    """
    Encapsulates three models:
      - logistic_clf  : binary classifier (at_risk flag)
      - rf_clf        : multi-class risk category classifier
      - budget_reg    : budget overrun linear regression
    """

    def __init__(self):
        self.logistic_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(max_iter=500, random_state=42)),
        ])
        self.rf_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42,
                class_weight="balanced",
            )),
        ])
        self.budget_reg = Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    LinearRegression()),
        ])
        self._le = LabelEncoder()
        self._feature_names = RISK_FEATURES

    # ------------------------------------------------------------------

    def _prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        return df[self._feature_names].fillna(df[self._feature_names].median()).values

    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> dict:
        """
        Train all models on the provided engagement dataset.
        Returns a dict of cross-validated metrics.
        """
        X = self._prepare_X(df)

        # Binary target: 1 = at_risk (High or Critical), 0 = healthy
        y_binary = (df["risk_category"].isin(["High", "Critical"])).astype(int).values

        # Multi-class target: Low / Medium / High / Critical
        y_multi = self._le.fit_transform(df["risk_category"])

        # Continuous target: days overrun (budget risk proxy)
        y_overrun = df["days_overrun"].fillna(0).values

        metrics = {}

        # ---- Logistic Regression ----------------------------------------
        cv_lr = cross_val_score(
            self.logistic_clf, X, y_binary, cv=3, scoring="f1"
        )
        self.logistic_clf.fit(X, y_binary)
        metrics["logistic_cv_f1_mean"] = cv_lr.mean().round(3)
        metrics["logistic_cv_f1_std"]  = cv_lr.std().round(3)

        # ---- Random Forest ----------------------------------------------
        cv_rf = cross_val_score(
            self.rf_clf, X, y_multi, cv=3, scoring="f1_weighted"
        )
        self.rf_clf.fit(X, y_multi)
        metrics["rf_cv_f1_weighted_mean"] = cv_rf.mean().round(3)
        metrics["rf_cv_f1_weighted_std"]  = cv_rf.std().round(3)

        # ---- Linear Regression (budget overrun) -------------------------
        if len(np.unique(y_overrun)) > 1:
            cv_reg = cross_val_score(
                self.budget_reg, X, y_overrun, cv=3, scoring="neg_mean_absolute_error"
            )
            self.budget_reg.fit(X, y_overrun)
            metrics["budget_reg_cv_mae_mean"] = (-cv_reg.mean()).round(1)
        else:
            self.budget_reg.fit(X, y_overrun)
            metrics["budget_reg_cv_mae_mean"] = 0.0

        return metrics

    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append model predictions to the dataframe."""
        X = self._prepare_X(df)
        df = df.copy()
        df["ml_at_risk_prob"]       = self.logistic_clf.predict_proba(X)[:, 1].round(3)
        df["ml_risk_category"]      = self._le.inverse_transform(self.rf_clf.predict(X))
        df["ml_budget_overrun_days"] = self.budget_reg.predict(X).clip(0).round(0).astype(int)
        return df

    # ------------------------------------------------------------------

    def feature_importance(self) -> pd.DataFrame:
        """Return Random Forest feature importance as a sorted DataFrame."""
        importances = self.rf_clf.named_steps["clf"].feature_importances_
        return (
            pd.DataFrame({"feature": self._feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )


# ---------------------------------------------------------------------------
# 3. Score Live Dataset
# ---------------------------------------------------------------------------

def score_dataset(df: pd.DataFrame, models: RiskScoringModels) -> pd.DataFrame:
    """Apply weighted score + ML predictions + flags to the full dataset."""
    df = engineer_features(df)
    df["risk_score"]    = compute_weighted_risk_score(df)
    df["risk_category"] = assign_risk_category(df["risk_score"]).astype(str)
    df["risk_flags"]    = build_risk_flags(df)

    # Add ML-derived columns
    df = models.predict(df)

    # Drop intermediate feature columns
    df.drop(
        columns=["budget_risk", "schedule_risk", "csat_risk",
                 "util_risk", "margin_risk"],
        inplace=True,
        errors="ignore",
    )
    return df


# ---------------------------------------------------------------------------
# 4. Report Generation
# ---------------------------------------------------------------------------

def generate_report(
    df_scored: pd.DataFrame,
    models: RiskScoringModels,
    cv_metrics: dict,
    report_path: str,
) -> None:
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = []

    lines.append("=" * 65)
    lines.append("DELOITTE ENGAGEMENT ANALYTICS — RISK SCORING MODEL REPORT")
    lines.append("=" * 65)

    lines.append("\nDATASET SUMMARY")
    lines.append(f"  Total engagements scored : {len(df_scored)}")
    lines.append("  Risk category distribution:")
    for cat, cnt in df_scored["risk_category"].value_counts().items():
        lines.append(f"    {cat:<12} : {cnt}")

    lines.append("\nWEIGHTED RISK SCORE STATISTICS")
    lines.append(f"  Mean   : {df_scored['risk_score'].mean():.3f}")
    lines.append(f"  Median : {df_scored['risk_score'].median():.3f}")
    lines.append(f"  Min    : {df_scored['risk_score'].min():.3f}")
    lines.append(f"  Max    : {df_scored['risk_score'].max():.3f}")

    lines.append("\nMODEL PERFORMANCE (3-Fold Cross Validation)")
    lines.append("  Logistic Regression (Binary At-Risk Classifier)")
    lines.append(f"    F1 Score : {cv_metrics['logistic_cv_f1_mean']:.3f} ± {cv_metrics['logistic_cv_f1_std']:.3f}")
    lines.append("  Random Forest (Multi-Class Risk Category)")
    lines.append(f"    Weighted F1 : {cv_metrics['rf_cv_f1_weighted_mean']:.3f} ± {cv_metrics['rf_cv_f1_weighted_std']:.3f}")
    lines.append("  Linear Regression (Budget Overrun Days)")
    lines.append(f"    MAE : {cv_metrics['budget_reg_cv_mae_mean']:.1f} days")

    lines.append("\nFEATURE IMPORTANCE (Random Forest)")
    fi = models.feature_importance()
    for _, row in fi.iterrows():
        bar = "#" * int(row["importance"] * 30)
        lines.append(f"  {row['feature']:<35} {row['importance']:.4f}  {bar}")

    lines.append("\nAT-RISK ENGAGEMENTS")
    at_risk = df_scored[df_scored["risk_category"].isin(["High", "Critical"])]
    for _, row in at_risk.iterrows():
        lines.append(
            f"  [{row['risk_category']:^8}] {row['engagement_id']} | "
            f"{row.get('project_name', '')[:40]:<40} | "
            f"Score: {row['risk_score']:.2f} | "
            f"Flags: {row['risk_flags']}"
        )

    lines.append("\n" + "=" * 65)

    report_text = "\n".join(lines)
    print(report_text)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n[OK] Report written → {report_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(input_path: str, output_path: str, report_path: str) -> None:
    print(f"[1/4] Loading processed dataset from {input_path} ...")
    df = pd.read_csv(input_path, parse_dates=["start_date", "planned_end_date", "revised_end_date"])

    print("[2/4] Engineering features and computing initial risk scores ...")
    df_feat = engineer_features(df)
    df_feat["risk_score"]    = compute_weighted_risk_score(df_feat)
    df_feat["risk_category"] = assign_risk_category(df_feat["risk_score"]).astype(str)

    print("[3/4] Training predictive models ...")
    models = RiskScoringModels()
    cv_metrics = models.fit(df_feat)

    print("[4/4] Scoring full dataset and writing outputs ...")
    df_scored = score_dataset(df_feat.drop(
        columns=["budget_risk","schedule_risk","csat_risk","util_risk","margin_risk"],
        errors="ignore"
    ), models)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_scored.to_csv(output_path, index=False)
    print(f"[OK] Scored dataset written → {output_path}  ({len(df_scored)} rows)")

    generate_report(df_scored, models, cv_metrics, report_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Engagement Risk Scoring Module")
    p.add_argument("--input",  default=DEFAULT_INPUT,  help="Path to engagement_analytics_output.csv")
    p.add_argument("--output", default=DEFAULT_OUTPUT.replace("output", "scored"), help="Scored output path")
    p.add_argument("--report", default=DEFAULT_REPORT, help="Model report text file path")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.output, args.report)
