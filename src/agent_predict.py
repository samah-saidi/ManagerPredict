# src/agent_predict.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

print("📊 Chargement des données traitées...")
df = pd.read_csv("data/processed.csv")
print(f"Shape: {df.shape}")
print(df.head())

X = df.drop(columns=["target"])
y = df["target"]

print("\n🔄 Split train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("🤖 Entraînement Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("📈 Évaluation...")
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n📊 Rapport de classification:")
print(classification_report(y_test, y_pred))
print(f"\nAUC-ROC: {roc_auc_score(y_test, y_proba):.3f}")

# Sauvegarder le modèle
joblib.dump(model, "models/model.pkl")
print("\n✅ Modèle sauvegardé dans models/model.pkl")
