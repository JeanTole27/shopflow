"""Doble de prueba del cerebro LLM.

No es un modo del producto: solo permite que pytest verifique el grafo, MCP, RAG
y las reglas de forma reproducible y sin depender de un modelo. La evaluación
con el LLM real se ejecuta desde la consola (opción 5) o con `pytest -m llm`.
"""

from shopflow.llm.guards import RuleBasedIntentParser


class DeterministicBrain:
    name = "test:reglas"

    def __init__(self) -> None:
        self.parser = RuleBasedIntentParser()

    def extract_intent(self, text, last_order_id=None, last_approval=None):
        return self.parser.parse(text, last_order_id), "test"

    def compose(self, draft, facts, system_prompt):
        return draft
