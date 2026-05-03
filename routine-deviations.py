# Smart Toilet Full ML Pipeline
# ============================================================
# End-to-end pipeline for:
# 1. Data Loading
# 2. Data Quality Checks
# 3. Exploratory Data Analysis (EDA)
# 4. Feature Engineering
# 5. Supervised Classification (LOSO)
# 6. SHAP Explainability
# 7. Personalized Z-score Deviation Detection
# ============================================================
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n[1] Loading dataset...")
df = pd.read_csv("dataset 1 (1).csv")

# Parse datetime
# format: YYYY-MM-DD-HH-MM-SS
df["session_dt"] = pd.to_datetime(df["session"], format="%Y-%m-%d-%H-%M-%S", errors="coerce")

# Sort for time-based calculations
df = df.sort_values(["user_id", "session_dt", "window"]).reset_index(drop=True)

print("Dataset Shape:", df.shape)

# ============================================================
# 2. DATA QUALITY CHECKS
# ============================================================
print("\n[2] Data Quality Checks")
print("\nInfo:")
print(df.info())

print("\nDescriptive Statistics:")
print(df.describe(include="all").T)

print("\nMissing Values (%):")
print((df.isna().mean() * 100).sort_values(ascending=False))

print("\nDuplicate Rows:", df.duplicated().sum())
print("Duplicate (user_id, session, window):", df.duplicated(subset=["user_id", "session", "window"]).sum())

# ============================================================
# 3. LABEL CREATION
# ============================================================
print("\n[3] Creating target labels...")
def stool_label(row):
    if row["hard"] == 1:
        return "hard"
    elif row["soft"] == 1:
        return "soft"
    elif row["normal"] == 1:
        return "normal"
    return np.nan


df["stool_label"] = df.apply(stool_label, axis=1)
print(df["stool_label"].value_counts(dropna=False))

# ============================================================
# 4. EDA
# ============================================================
print("
[4] Running EDA...")
num_cols = ["weight", "heartrate", "temperature", "comx", "comy"]

# Histograms
for col in num_cols:
    plt.figure(figsize=(6, 3))
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# Boxplots
for col in num_cols:
    plt.figure(figsize=(6, 2))
    sns.boxplot(x=df[col])
    plt.title(f"Outliers in {col}")
    plt.show()

# IQR Outlier Analysis
print("
[4.1] IQR Outlier Analysis")
for col in num_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    outlier_pct = len(outliers) / len(df) * 100

    print(f"{col}: {len(outliers)} outliers ({outlier_pct:.2f}%) | bounds=({lower:.2f}, {upper:.2f})")

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Sensor Correlation Heatmap")
plt.show()

# Class Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df[df["stool_label"].notna()], x="stool_label")
plt.title("Stool Label Distribution")
plt.show()

# Remove physiologically impossible values only
print("
[4.2] Domain-based Outlier Filtering")
df = df[(df["heartrate"] >= 25) & (df["heartrate"] <= 220)]
df = df[(df["temperature"] >= 30) & (df["temperature"] <= 43)]
df = df[(df["weight"] >= 0)]
df = df[(df["comx"] >= -0.5) & (df["comx"] <= 0.5)]
df = df[(df["comy"] >= 0.0) & (df["comy"] <= 1.0)]
print("Remaining shape after domain filtering:", df.shape)

# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================
print("\n[5] Feature Engineering...")
g = df.groupby(["user_id", "session"])

# Dynamic features
df["weight_change"] = g["weight"].diff().fillna(0)
df["hr_change"] = g["heartrate"].diff().fillna(0)
df["temp_change"] = g["temperature"].diff().fillna(0)
df["com_shift"] = np.sqrt(g["comx"].diff().fillna(0)**2 + g["comy"].diff().fillna(0)**2)

# Session-level aggregate features
df["session_duration"] = g["window"].transform("max")
df["weight_mean"] = g["weight"].transform("mean")
df["weight_std"] = g["weight"].transform("std")
df["hr_mean"] = g["heartrate"].transform("mean")
df["hr_std"] = g["heartrate"].transform("std")
df["temp_mean"] = g["temperature"].transform("mean")
df["comx_mean"] = g["comx"].transform("mean")
df["comy_mean"] = g["comy"].transform("mean")
df["com_sway"] = g["com_shift"].transform("mean")

# Clinical proxy feature
df["strain_proxy"] = df["hr_mean"] * df["com_sway"] * np.log1p(df["session_duration"])

# ============================================================
# 6. SUPERVISED MODEL (LOSO)
# ============================================================
print("\n[6] Supervised Classification (LOSO)...")
model_df = df[df["stool_label"].notna()].copy()

features = [
    "weight", "heartrate", "temperature", "comx", "comy",
    "weight_change", "hr_change", "temp_change", "com_shift",
    "session_duration", "weight_mean", "weight_std",
    "hr_mean", "hr_std", "temp_mean",
    "comx_mean", "comy_mean", "com_sway",
    "strain_proxy"
]

X = model_df[features]
y = model_df["stool_label"]
groups = model_df["user_id"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), features)
])

model = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ))
])

logo = LeaveOneGroupOut()
all_true, all_pred = [], []

for train_idx, test_idx in logo.split(X, y, groups):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    all_true.extend(y_test)
    all_pred.extend(preds)

print("\nClassification Report:")
print(classification_report(all_true, all_pred, digits=3))
print("Balanced Accuracy:", round(balanced_accuracy_score(all_true, all_pred), 3))
print("Macro Precision:", round(precision_score(all_true, all_pred, average="macro"), 3))
print("Macro Recall:", round(recall_score(all_true, all_pred, average="macro"), 3))
print("Macro F1:", round(f1_score(all_true, all_pred, average="macro"), 3))

cm = confusion_matrix(all_true, all_pred, labels=["hard", "normal", "soft"])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["hard", "normal", "soft"],
            yticklabels=["hard", "normal", "soft"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ============================================================
# 7. SHAP EXPLAINABILITY
# ============================================================
print("\n[7] SHAP Explainability...")
model.fit(X, y)
rf = model.named_steps["clf"]
X_processed = model.named_steps["prep"].transform(X)

explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_processed)

shap.summary_plot(shap_values, X_processed, feature_names=features)

# ============================================================
# 8. PERSONAL BASELINE DEVIATION (Z-SCORE)
# ============================================================
print("
[8] Personalized Baseline Deviation...")

# Personal baseline is estimated per user using that user's own historical session behavior.
# This means each user is compared only against their own normal, not population averages.
# Baseline = mean (mu) and standard deviation (sigma) of repeated toileting sessions.

session_df = df.groupby(["user_id", "session", "session_dt"]).agg(
    avg_hr=("heartrate", "mean"),
    avg_duration=("window", "max"),
    avg_sway=("com_shift", "mean"),
    pee_count=("urinate", "sum"),
    avg_weight=("weight", "mean")
).reset_index()

# Build each user's personal baseline from their own historical sessions
baseline = session_df.groupby("user_id").agg(
    hr_mu=("avg_hr", "mean"), hr_std=("avg_hr", "std"),
    dur_mu=("avg_duration", "mean"), dur_std=("avg_duration", "std"),
    sway_mu=("avg_sway", "mean"), sway_std=("avg_sway", "std"),
    pee_mu=("pee_count", "mean"), pee_std=("pee_count", "std"),
    weight_mu=("avg_weight", "mean"), weight_std=("avg_weight", "std")
).reset_index()

# Merge user-specific baseline back to each session
session_df = session_df.merge(baseline, on="user_id", how="left")

# Compute deviation from personal normal using z-score
for metric, mu, std in [
    ("avg_hr", "hr_mu", "hr_std"),
    ("avg_duration", "dur_mu", "dur_std"),
    ("avg_sway", "sway_mu", "sway_std"),
    ("pee_count", "pee_mu", "pee_std"),
    ("avg_weight", "weight_mu", "weight_std")
]:
    session_df[f"{metric}_z"] = (session_df[metric] - session_df[mu]) / session_df[std].replace(0, np.nan)

# Final deviation score = average absolute deviation across all monitored behaviors
z_cols = ["avg_hr_z", "avg_duration_z", "avg_sway_z", "pee_count_z", "avg_weight_z"]
session_df["deviation_score"] = session_df[z_cols].abs().mean(axis=1)

print("
Top 10 Deviating Sessions:")
print(session_df.sort_values("deviation_score", ascending=False)[[
    "user_id", "session", "deviation_score"
]].head(10))

print("
Users with Highest Mean Deviation:")
print(session_df.groupby("user_id")["deviation_score"].mean().sort_values(ascending=False))

# ============================================================
# 9. SAVE RESULTS
# ============================================================
print("\n[9] Saving outputs...")
session_df.to_csv("smart_toilet_deviation_scores.csv", index=False)
print("Saved: smart_toilet_deviation_scores.csv")

print("\nPipeline completed successfully.")
