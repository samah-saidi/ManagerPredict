# src/multi_agents.py
class AgentRH:
    @staticmethod
    def profil(emp_data):
        exp = emp_data["experience"]
        return "🚀 Senior" if exp > 10 else "💼 Confirmé" if exp > 5 else "🌱 Junior"

class AgentPredict:
    def __init__(self, model): self.model = model
    def score(self, data): return self.model.predict_proba(data)[0, 1]

class AgentAction:
    @staticmethod
    def plan(risk):
        if risk > 0.7: return ["🚨 RH immédiat", "📚 Formation urgence", "🏠 Télétravail ?"]
        return ["📅 Suivi mensuel"]
