import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Load Data
df = pd.read_csv("data/ml_training_data.csv")
print(f"Dataset size: {len(df)} rows")

# 2. Clean Data
df = df.dropna()
df = df[df["pe"] > 0]          # positive P/E only
df = df[df["pe"] <= 100]        # cap extreme P/E (NEW)
print(f"After P/E cap: {len(df)} rows")
print(f"Class balance:\n{df['beat_sp500'].value_counts()}")

# 3. Features & Target
features = ["roic_5y", "eps_5y", "fcf_5y", "sales_5y", "pe"]
X = df[features]
y = df["beat_sp500"]

# 4. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 5. Train
clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=10,   # NEW: prevents overfitting on small leaves
    random_state=42,
    class_weight="balanced",  # safe even with 60/40
)
clf.fit(X_train, y_train)

# 6. Evaluate
y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Feature Importances
importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature Importances:")
print(importances)

# 8. Save
joblib.dump(clf, "data/moat_ml_model.pkl")
print("\nSaved model to data/moat_ml_model.pkl")