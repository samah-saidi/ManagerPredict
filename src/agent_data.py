# src/agent_data.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

def load_and_prepare():
    # Vérifier que le fichier existe
    if not os.path.exists("data/aug_train.csv"):
        raise FileNotFoundError("data/aug_train.csv n'existe pas !")
    
    df = pd.read_csv("data/aug_train.csv")
    print("Colonnes trouvées:", df.columns.tolist())

    # Colonnes qui EXISTENT dans ton CSV
    cols = [
        "experience",
        "training_hours", 
        "education_level",
        "relevent_experience",
        "target"
    ]

    df = df[cols].copy()
    print("Shape après sélection:", df.shape)

    # 1. Convertir experience (texte -> numérique)
    df["experience"] = df["experience"].replace({">20": 21, "<1": 0})
    df["experience"] = pd.to_numeric(df["experience"], errors="coerce")
    
    # 2. Remplir NaN après conversion
    df["experience"] = df["experience"].fillna(df["experience"].median())
    df["training_hours"] = df["training_hours"].fillna(df["training_hours"].median())

    # 3. Encoder catégorielles
    le_edu = LabelEncoder()
    df["education_level"] = le_edu.fit_transform(df["education_level"].astype(str))

    le_rel = LabelEncoder()
    df["relevent_experience"] = le_rel.fit_transform(df["relevent_experience"].astype(str))

    print("Données finales:")
    print(df.head())
    print(df.dtypes)
    
    return df, le_edu, le_rel

if __name__ == "__main__":
    df, _, _ = load_and_prepare()
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/processed.csv", index=False)
    print("✅ processed.csv sauvegardé !")
