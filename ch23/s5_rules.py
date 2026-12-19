"""A decision model of two rules, for the router and auto mode."""
from langchain_core.decisions import (
    BaseDecisionModel, ClassifierResponse)


class Rules(BaseDecisionModel):           # no network needed
    model: str = "larch-rules-1"
    calls: int = 0

    @property
    def _provider(self) -> str:
        return "larch"

    def _classify(self, state, questions):
        self.calls += 1
        text = str(getattr(state, "text", state))
        key, question = next(iter(questions.items()))  # just one
        if question.type == "noul":                # auto mode
            risk = 0.9 if "refund_order" in text else 0.1
            answer = {"type": "noul", "noul": risk}
        else:                                      # the router
            pick = list(question.criteria)[len(text.split()) > 12]
            answer = {"type": "choice", "choice": pick,
                      "confidence": 1, "probabilities": {pick: 1}}
        return ClassifierResponse(model=self.model,
                                  answers={key: answer})
