from types import SimpleNamespace

from credit_risk.config import NarrativeCfg
from credit_risk.explain.narrative import NarrativeGenerator, template_narrative

DECISION = {"decision": "DECLINE", "risk_label": "High risk", "high_risk_probability": 0.9}
EXPL = {
    "reasons": [{"label": "Number of times delinquent", "display_value": "4", "typical_value": "0", "text": "t"}],
    "mitigating_factors": [{"label": "Age of oldest credit account", "display_value": "120", "typical_value": "33", "text": "t"}],
}


def test_template_mentions_reasons():
    text = template_narrative(DECISION, EXPL)
    assert "does not meet" in text and "number of times delinquent" in text


class FakeMessages:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return self.response


def _gen(messages):
    g = NarrativeGenerator(NarrativeCfg(enabled=False))
    g.available = True
    g._client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return g


def test_llm_path_uses_only_computed_facts():
    resp = SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-5",
                           content=[SimpleNamespace(type="text", text="Plain explanation.")])
    msgs = FakeMessages(resp)
    out = _gen(msgs).generate(DECISION, EXPL)
    assert out == {"text": "Plain explanation.", "source": "llm:claude-opus-5-5"}
    sent = msgs.calls[0]["messages"][0]["content"]
    assert "Number of times delinquent" in sent and "applicant_id" not in sent


def test_llm_refusal_falls_back_to_template():
    resp = SimpleNamespace(stop_reason="refusal", model="m", content=[])
    assert _gen(FakeMessages(resp)).generate(DECISION, EXPL)["source"] == "template"


def test_llm_connection_error_falls_back():
    import anthropic
    import httpx2

    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    assert _gen(FakeMessages(exc=err)).generate(DECISION, EXPL)["source"] == "template"
