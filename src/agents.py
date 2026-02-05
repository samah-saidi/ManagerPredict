# src/agents.py
class AgentRH:
    @staticmethod
    def analyse_profil(emp_data):
        exp = emp_data["experience"]
        if exp < 2: return "Junior - Formation intensive"
        elif exp < 5: return "Intermédiaire - Suivi"
        else: return "Senior - Autonomie"
    
class AgentPredict:
    def __init__(self, model):
        self.model = model
    
    def predict(self, data):
        return self.model.predict_proba(data)[0, 1]
    
class AgentAction:
    @staticmethod
    def recommandation(risk):
        if risk > 0.7: return ["🚨 Entretien RH", "📚 Formation", "⚖️ Charge"]
        elif risk > 0.4: return ["📚 Formation", "👥 Feedback"]
        return ["👀 Surveillance"]
