# src/agent_recommend.py
def get_recommendation(risk_score):
    if risk_score >= 0.7:
        return "Entretien RH + formation avancée + suivi mensuel."
    elif risk_score >= 0.4:
        return "Formation ciblée + suivi trimestriel."
    else:
        return "Surveillance normale."

if __name__ == "__main__":
    print(get_recommendation(0.75))  # test
