# src/orchestrator.py
import pandas as pd
import joblib

class ManagerPredict:
    def __init__(self):
        self.model = joblib.load("models/model.pkl")
    
    def predict_risk(self, employee_row):
        # employee_row doit être un DataFrame avec les mêmes colonnes que X
        proba = self.model.predict_proba(employee_row)[:, 1][0]
        return proba

if __name__ == "__main__":
    # Exemple d’usage
    df = pd.read_csv("data/processed.csv").drop(columns=["target"])
    emp = df.iloc[:1]  # premier employé
    mp = ManagerPredict()
    risk = mp.predict_risk(emp)
    print(f"Risque de démission : {risk:.2%}")
