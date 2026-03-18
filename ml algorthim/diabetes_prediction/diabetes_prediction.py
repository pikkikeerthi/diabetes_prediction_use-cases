import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
df = pd.read_csv("diabetes_prediction_dataset.csv")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:", df.columns.tolist())

# ─────────────────────────────────────────────
# 2. BASIC INFO
# ─────────────────────────────────────────────
print("\nMissing values:\n", df.isnull().sum())
print("\nClass distribution (diabetes column):")
print(df["diabetes"].value_counts())
print("  0 = No Diabetes (False)")
print("  1 = Diabetes (True)")

# ─────────────────────────────────────────────
# 3. ENCODE CATEGORICAL COLUMNS
# ─────────────────────────────────────────────
le_gender = LabelEncoder()
le_smoking = LabelEncoder()

df["gender"]          = le_gender.fit_transform(df["gender"])           # Female=0, Male=1, Other=2
df["smoking_history"] = le_smoking.fit_transform(df["smoking_history"]) # encodes all categories

print("\nAfter encoding:")
print(df.head())

# ─────────────────────────────────────────────
# 4. FEATURES & LABELS
# ─────────────────────────────────────────────
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# ─────────────────────────────────────────────
# 5. TRAIN / TEST SPLIT  (80% train, 20% test)
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ─────────────────────────────────────────────
# 6. SCALE FEATURES
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 7. TRAIN MODELS
# ─────────────────────────────────────────────
models = {
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    print(f"\n{'='*45}")
    print(f"  Model : {name}")
    print(f"{'='*45}")
    print(f"  Accuracy : {accuracy_score(y_test, preds) * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(
        y_test, preds,
        target_names=["No Diabetes (False)", "Diabetes (True)"]
    ))

    # ── Confusion Matrix ──
    cm   = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(
        cm, display_labels=["No Diabetes (False)", "Diabetes (True)"]
    )
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    fname = f"confusion_matrix_{name.replace(' ', '_')}.png"
    plt.savefig(fname)
    print(f"  Saved confusion matrix → {fname}")
    plt.show()

# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────
rf_model     = models["Random Forest"]
importances  = rf_model.feature_importances_
feature_names = X.columns.tolist()

feat_df = pd.DataFrame({
    "Feature":    feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

print("\nFeature Importances (Random Forest):")
print(feat_df.to_string(index=False))

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_df, x="Importance", y="Feature", palette="viridis")
plt.title("Feature Importance — Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Saved feature importance → feature_importance.png")
plt.show()

# ─────────────────────────────────────────────
# 9. PREDICT ON A CUSTOM PATIENT INPUT
# ─────────────────────────────────────────────
print("\n" + "="*45)
print("  CUSTOM PATIENT PREDICTION")
print("="*45)

# Example patient — edit these values as needed
sample = pd.DataFrame([{
    "gender":                  1,     # 0=Female, 1=Male
    "age":                     45.0,
    "hypertension":            1,     # 0=No, 1=Yes
    "heart_disease":           0,     # 0=No, 1=Yes
    "smoking_history":         2,     # encoded (0-5 depending on dataset)
    "bmi":                     32.5,
    "HbA1c_level":             7.0,
    "blood_glucose_level":     200
}])

sample_scaled = scaler.transform(sample)
best_model    = models["Random Forest"]
result        = best_model.predict(sample_scaled)[0]
prob          = best_model.predict_proba(sample_scaled)[0]

print(f"\n  Result     : {'✅ DIABETES DETECTED (True)'  if result == 1 else '❌ NO DIABETES (False)'}")
print(f"  No Diabetes: {prob[0]*100:.1f}%")
print(f"  Diabetes   : {prob[1]*100:.1f}%")