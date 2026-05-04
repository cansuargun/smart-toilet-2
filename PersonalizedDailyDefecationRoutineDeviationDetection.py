# =============================================================================
# SMART TOILET — CASE 2 (SUPERVISED)
# =============================================================================
# TITLE:
# Personalized Daily Defecation Routine Deviation Detection
#
# MAIN GOAL:
# This pipeline finds which user deviates the most from their own normal
# daily defecation routine.
#
# WHAT THIS MEANS:
# Each user has their own normal bowel routine.
# Example:
# - User A normally defecates 1 time per day
# - User B normally defecates 3 times per day
#
# These two users should NOT be judged using the same fixed threshold.
# Instead, each user is compared only against their own historical normal.
#
# Therefore, this pipeline answers:
# "Which user deviates most from their own normal daily bowel routine?"
#
# THIS IS A SUPERVISED MACHINE LEARNING PIPELINE:
# 1. Build each user's personal bowel baseline
# 2. Generate pseudo-labels from deviation
# 3. Train supervised classifier
# 4. Predict abnormal daily bowel routine
# 5. Rank users by chronic deviation burden
# =============================================================================


# =============================================================================
# 0. IMPORT LIBRARIES
# =============================================================================

# Ignore warning messages to keep notebook output clean and readable
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,   
    confusion_matrix,        
    precision_score,        
    recall_score,       
    f1_score              
)
from sklearn.ensemble import RandomForestClassifier



# =============================================================================
# 1. LOAD RAW DATA
# =============================================================================

print("\n[1] Loading dataset...")

# Load CSV file into pandas DataFrame
# Each row is one smart toilet sensor window captured during a toilet session
df = pd.read_csv("dataset 1 (1).csv")

# Convert the raw session string into a real datetime object
# Example raw session format: 2023-06-11-09-23-45
# This is necessary for extracting calendar day and time order
df["session_dt"] = pd.to_datetime(
    df["session"],                  
    format="%Y-%m-%d-%H-%M-%S",     
    errors="coerce"                  
)

# Extract only the date part (year-month-day)
# This allows daily aggregation later
df["date"] = df["session_dt"].dt.date

# Sort rows chronologically per user
# This is critical for time-based features like:
# - previous day bowel count
# - rolling averages
df = df.sort_values(["user_id", "session_dt", "window"]).reset_index(drop=True)

print("Dataset Shape:", df.shape)



# =============================================================================
# 2. DATA QUALITY CHECKS
# =============================================================================

print("\n[2] Data Quality Checks")

# Print schema information:
# - column names
# - datatypes
# - non-null counts
# This helps detect bad parsing or wrong datatypes
print("\nSchema Overview:")
print(df.info())

print("\nDescriptive Statistics:")
print(df.describe(include="all").T)
# Calculate percentage of missing values in each column
print("\nMissing Values (%):")
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
print(missing_pct)
# Count exact duplicate rows
print("\nExact Duplicate Rows:", df.duplicated().sum())

# Count duplicate sensor windows
# Same user + same session + same window repeated = likely ingestion duplication
print("Duplicate (user_id, session, window):",
      df.duplicated(subset=["user_id", "session", "window"]).sum())

# Remove exact duplicates to prevent inflated counts
df = df.drop_duplicates().reset_index(drop=True)



# =============================================================================
# 3. BUILD DAILY USER-LEVEL TABLE
# =============================================================================

print("\n[3] Building daily user-level behavioral table...")

# Create binary bowel event signal
# If any stool label exists in a sensor window, mark that window as bowel-related
df["poo_event"] = (
    (df["normal"] == 1) |   # normal stool event
    (df["hard"] == 1)   |   # hard stool event
    (df["soft"] == 1)       # soft stool event
).astype(int)

# Aggregate raw sensor windows into daily user-level behavioral table
# One row = one user on one day
daily_df = df.groupby(["user_id", "date"]).agg(

    # Total number of bowel events for that user on that day
    poo_count=("poo_event", "sum"),

    # Total number of urination events for that user on that day
    pee_count=("urinate", "sum"),

    # Mean heart rate for that day
    avg_hr=("heartrate", "mean"),

    # Mean body weight for that day
    avg_weight=("weight", "mean"),

    # Mean body temperature for that day
    avg_temp=("temperature", "mean"),

    # Mean posture center-of-mass X
    avg_comx=("comx", "mean"),

    # Mean posture center-of-mass Y
    avg_comy=("comy", "mean"),

    # Number of unique toilet sessions on that day
    session_count=("session", "nunique")

).reset_index()

print("Daily Table Shape:", daily_df.shape)
print(daily_df.head())



# =============================================================================
# 4. DISTRIBUTION ANALYSIS
# =============================================================================

print("\n[4] Distribution Analysis")

# Columns chosen for statistical distribution inspection
eda_cols = ["poo_count", "pee_count", "avg_hr", "avg_weight", "avg_temp", "session_count"]

# Plot histogram + KDE for each variable
# This helps inspect skewness, spread, and unusual peaks
for col in eda_cols:
    plt.figure(figsize=(6, 3))
    sns.histplot(daily_df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()



# =============================================================================
# 5. IQR OUTLIER ANALYSIS
# =============================================================================

print("\n[5] IQR Outlier Analysis")

# Detect statistical outliers using Interquartile Range
for col in eda_cols:

    # First quartile (25th percentile)
    q1 = daily_df[col].quantile(0.25)

    # Third quartile (75th percentile)
    q3 = daily_df[col].quantile(0.75)

    # Interquartile range
    iqr = q3 - q1

    # Lower bound for outlier detection
    lower = q1 - 1.5 * iqr

    # Upper bound for outlier detection
    upper = q3 + 1.5 * iqr

    # Select outlier rows
    outliers = daily_df[(daily_df[col] < lower) | (daily_df[col] > upper)]

    # Percentage of outliers
    outlier_pct = len(outliers) / len(daily_df) * 100

    print(f"{col}: {len(outliers)} outliers ({outlier_pct:.2f}%) | bounds=({lower:.2f}, {upper:.2f})")

# NOTE:
# Outliers are NOT removed.
# In healthcare, rare behavior may be clinically meaningful.



# =============================================================================
# 6. LEARN PERSONAL BASELINE
# =============================================================================

print("\n[6] Learning personal bowel baseline...")

# Learn each user's personal physiological + bowel normal
baseline_df = daily_df.groupby("user_id").agg(
    poo_mu=("poo_count", "mean"),        # personal average bowel frequency
    poo_std=("poo_count", "std"),        # personal bowel variability
    pee_mu=("pee_count", "mean"),        # personal urination average
    pee_std=("pee_count", "std"),
    hr_mu=("avg_hr", "mean"),            # personal average HR
    hr_std=("avg_hr", "std"),
    weight_mu=("avg_weight", "mean"),    # personal average weight
    weight_std=("avg_weight", "std"),
    temp_mu=("avg_temp", "mean"),        # personal average temperature
    temp_std=("avg_temp", "std")
).reset_index()

# Merge user baseline back to each daily row
daily_df = daily_df.merge(baseline_df, on="user_id", how="left")



# =============================================================================
# 7. GENERATE SUPERVISED LABEL
# =============================================================================

print("\n[7] Generating pseudo-labels...")

# Compute personalized bowel deviation z-score
# Measures how far today's bowel count is from personal normal
daily_df["poo_count_z"] = (
    (daily_df["poo_count"] - daily_df["poo_mu"]) /
    daily_df["poo_std"].replace(0, np.nan)
)

# Create supervised binary target
# 1 = abnormal bowel routine day
# 0 = normal bowel routine day
daily_df["target_bowel_deviation"] = (daily_df["poo_count_z"].abs() >= 2).astype(int)

print("\nTarget Distribution:")
print(daily_df["target_bowel_deviation"].value_counts())



# =============================================================================
# 8. FEATURE ENGINEERING
# =============================================================================

print("\n[8] Feature Engineering")

# Sort again to safely build temporal features
daily_df = daily_df.sort_values(["user_id", "date"]).reset_index(drop=True)

# Previous day bowel count
daily_df["poo_prev_day"] = daily_df.groupby("user_id")["poo_count"].shift(1)

# Previous day urination count
daily_df["pee_prev_day"] = daily_df.groupby("user_id")["pee_count"].shift(1)

# Rolling 3-day bowel average
daily_df["poo_3d_mean"] = daily_df.groupby("user_id")["poo_count"].transform(
    lambda x: x.rolling(3, min_periods=1).mean()
)

# Rolling 7-day bowel average
daily_df["poo_7d_mean"] = daily_df.groupby("user_id")["poo_count"].transform(
    lambda x: x.rolling(7, min_periods=1).mean()
)

# HR deviation from personal normal
daily_df["hr_delta"] = daily_df["avg_hr"] - daily_df["hr_mu"]

# Weight deviation from personal normal
daily_df["weight_delta"] = daily_df["avg_weight"] - daily_df["weight_mu"]

# Temperature deviation from personal normal
daily_df["temp_delta"] = daily_df["avg_temp"] - daily_df["temp_mu"]

# Interaction: bowel frequency × HR
daily_df["poo_hr_interaction"] = daily_df["poo_count"] * daily_df["avg_hr"]

# Interaction: bowel frequency × weight
daily_df["poo_weight_interaction"] = daily_df["poo_count"] * daily_df["avg_weight"]

# Interaction: bowel frequency × temperature
daily_df["poo_temp_interaction"] = daily_df["poo_count"] * daily_df["avg_temp"]



# =============================================================================
# 9. BUILD FEATURE MATRIX
# =============================================================================

print("\n[9] Building feature matrix...")

# Final feature set used by supervised model
features = [
    "poo_count",
    "pee_count",
    "poo_prev_day",
    "pee_prev_day",
    "poo_3d_mean",
    "poo_7d_mean",
    "avg_hr",
    "avg_weight",
    "avg_temp",
    "avg_comx",
    "avg_comy",
    "session_count",
    "hr_delta",
    "weight_delta",
    "temp_delta",
    "poo_hr_interaction",
    "poo_weight_interaction",
    "poo_temp_interaction"
]

# Feature matrix (predictors)
X = daily_df[features]

# Target vector (label)
y = daily_df["target_bowel_deviation"]



# =============================================================================
# 10. TRAIN / TEST SPLIT
# =============================================================================

print("\n[10] Train/Test Split")

# Split data into training and testing subsets
# Stratify keeps abnormal/normal ratio balanced
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# =============================================================================
# 11. TRAIN MODEL
# =============================================================================

print("\n[11] Training model...")

# Build supervised ML pipeline:
# 1. fill missing values with median
# 2. train Random Forest classifier
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train model on training data
model.fit(X_train, y_train)



# =============================================================================
# 12. EVALUATE MODEL
# =============================================================================

print("\n[12] Evaluation")

# Predict class labels on test set
y_pred = model.predict(X_test)

# Print classification metrics
print(classification_report(y_test, y_pred, digits=3))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))

# Build confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.show()



# =============================================================================
# 13. FEATURE IMPORTANCE
# =============================================================================

print("\n[13] Feature Importance")

# Extract trained Random Forest model
rf = model.named_steps["clf"]

# Build feature importance table
importance_df = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

print(importance_df)

# Plot feature importance
plt.figure(figsize=(8, 5))
sns.barplot(data=importance_df, x="importance", y="feature")
plt.title("Feature Importance")
plt.show()



# =============================================================================
# 14. RANK USERS BY DEVIATION
# =============================================================================

print("\n[14] Ranking users by chronic bowel instability...")

# Predict abnormal probability for every user-day
daily_df["abnormal_prob"] = model.predict_proba(X)[:, 1]

# Aggregate daily predictions into user-level chronic deviation burden
user_ranking = daily_df.groupby("user_id").agg(
    mean_abnormal_prob=("abnormal_prob", "mean"),   # average abnormal probability
    abnormal_days=("target_bowel_deviation", "sum"),# number of abnormal days
    mean_poo_deviation=("poo_count_z", "mean"),     # average bowel deviation
    max_poo_deviation=("poo_count_z", "max")        # strongest bowel deviation
).sort_values("mean_abnormal_prob", ascending=False)

# Print final ranking:
# top row = user who deviates most from personal bowel routine
print(user_ranking)

# =============================================================================
# 15. EXPORT RESULTS
# =============================================================================

print("\n[15] Saving outputs...")

# Save day-level predictions
daily_df.to_csv("case2_daily_bowel_deviation_predictions.csv", index=False)

# Save user-level ranking
user_ranking.to_csv("case2_user_bowel_instability_ranking.csv")

# Save feature importance
importance_df.to_csv("case2_feature_importance.csv", index=False)

print("Saved outputs successfully.")
