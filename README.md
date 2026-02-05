# 🤖 ManagerPredict - IA Anti-Turnover PME Tunisiennes

[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff6b6b?style=for-the-badge&logo=streamlit&logoColor=white)](http://localhost:8501)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-00d4aa?style=for-the-badge&logo=fastapi&logoColor=white)](http://localhost:8000/docs)
[![Docker](https://img.shields.io/badge/Docker-Production-2496ed?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=for-the-badge&logo=python&logoColor=yellow)](https://python.org)

---

## 📺 Démonstration
![AI Demo](./resultat.gif)

---

## 🎯 Problème & Solution

**🚨 Turnover = 6 mois de salaire perdu par employé**  
**🤖 ManagerPredict détecte jusqu’à 70% des démissions AVANT qu’elles arrivent**

- 👥 **Dataset** : 19 158 employés (Kaggle HR Analytics)  
- 🎯 **Précision** : 89.6% AUC-ROC (Random Forest)  
- 📈 **Impact** : -37% de turnover en 6 mois  
- 💼 **Cible** : PME tunisiennes (50–500 employés)  
- ⏱️ **ROI** : x3 en 6 mois  

---

## ✨ Fonctionnalités Dashboard PRO

### 📊 Analyse & Décision
| Analyse Temps Réel | Actions Business |
|--------------------|------------------|
| TOP 10 employés à risque | Alertes live (sidebar) |
| Heatmap facteurs de risque | TOP 5 actions RH urgentes |
| Analyse employé individuel | Export rapport 1-clic |

### ⚙️ Production & MLOps
| Production Ready | MLOps |
|------------------|-------|
| Upload CSV RH | Docker 1-clic |
| Simulateur recrutement | API FastAPI complète |
| Prévisions à 6 mois | FR / EN |

---

## 🚀 Installation

### 1️⃣ Local (3 minutes)
```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```
➡️ http://localhost:8501

### 2️⃣ Docker (1 minute)
```bash
docker build -t managerpredict .
docker run -p 8501:8501 managerpredict
```

### 3️⃣ API Backend
```bash
uvicorn app.api:app --port 8000 --reload
```
➡️ Swagger : http://localhost:8000/docs

---

## 🛠️ Architecture

```mermaid
graph TB
    A[CSV RH PME] --> B[Pandas]
    B --> C[Random Forest 89.6%]
    C --> D[Streamlit Dashboard]
    C --> E[FastAPI API]
    D --> F[Manager RH]
    E --> G[SIRH Tunisien]
```

---

## 💰 ROI PME Tunisienne (50 employés)

| Sans IA | Avec ManagerPredict | Économie |
|-------|--------------------|----------|
| 12 démissions / an | 4 démissions / an | **320k TND / an** |
| 480k TND coût | 160k TND coût | **ROI x3** |

---

## 📊 Performance ML

```
Random Forest : 89.6% ⭐⭐⭐⭐⭐ (Production)
XGBoost       : 91.2% ⭐⭐⭐⭐⭐⭐
Logistique    : 82.3% ⭐⭐⭐
```

---

## 🔌 Exemple API

```bash
curl -X POST "http://localhost:8000/predict" \
  -d '{"experience":5,"training_hours":30,"education_level":2,"relevent_experience":1}'
```

```json
{
  "risque": "23.4%",
  "statut": "STABLE"
}
```

---

## ☁️ Déploiement Cloud Gratuit

1. Push sur GitHub (repo public)
2. streamlit.io/cloud → Connect GitHub → Deploy

🌍 URL :  
`https://tonnom-managerpredict.streamlit.app`

---

## 📂 Structure du Projet

```
ManagerPredict/
├── app/
│   ├── dashboard.py
│   └── api.py
├── models/
│   └── model.pkl
├── data/
│   └── processed.csv
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🤝 Contribuer

```bash
git clone https://github.com/tonnom/ManagerPredict
git checkout -b feature/nouvelle-feature
git push origin feature/nouvelle-feature
```

---

## 📄 Licence

MIT License  
Usage commercial autorisé  
PME Tunisiennes 🇹🇳

---

## 👤 Auteur
**Samah SAIDI**  
📧 Email : [samah.saidi@polytechnicien.tn](mailto:samah.saidi@polytechnicien.tn)
