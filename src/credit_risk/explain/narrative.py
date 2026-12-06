"""Customer-facing narrative for a credit decision.

A deterministic template is always available. When Anthropic credentials are
configured, Claude rewrites the *same* reason codes into a clearer letter-style
paragraph. The model only receives the computed reasons (no raw identifiers)
and is told not to add any factor that is not in the list. Any failure falls
back to the template, so scoring never depends on the LLM being reachable.
"""

from __future__ import annotations

import json
import logging
import os

from credit_risk.config import NarrativeCfg

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You write short, plain-language explanations of credit risk assessments for bank customers and loan officers.

Rules:
- Use ONLY the decision, risk tier and factors given in the input. Never invent, infer or add other reasons, numbers or advice about specific products.
- Do not mention models, algorithms, probabilities as percentages beyond those given, SHAP, or "contributions".
- Do not refer to gender, marital status, religion, caste or any protected characteristic.
- Write 3 to 5 sentences, calm and respectful, at a reading level suitable for the general public.
- If the decision is DECLINE or MANUAL_REVIEW, end with one sentence listing what, among the given factors, would most improve the assessment.
- Output only the paragraph, with no heading or preamble."""


def template_narrative(decision: dict, explanation: dict) -> str:
    tier = decision["risk_label"]
    verdict = {
        "APPROVE": "meets our lending criteria",
        "MANUAL_REVIEW": "needs a manual review by a credit officer",
        "DECLINE": "does not meet our lending criteria at this time",
    }[decision["decision"]]
    parts = [f"This application was assessed as '{tier}' and {verdict}."]
    if explanation["reasons"]:
        items = [f"{r['label'].lower()} ({r['display_value']}; typical {r['typical_value']})" for r in explanation["reasons"][:3]]
        parts.append("The main factors behind this assessment were: " + "; ".join(items) + ".")
    if explanation["mitigating_factors"]:
        parts.append(
            "Factors working in the applicant's favour included: "
            + ", ".join(m["label"].lower() for m in explanation["mitigating_factors"][:2])
            + "."
        )
    return " ".join(parts)


class NarrativeGenerator:
    def __init__(self, cfg: NarrativeCfg):
        self.cfg = cfg
        self._client = None
        self.available = False
        if not cfg.enabled or os.environ.get("NARRATIVE_DISABLED") == "1":
            return
        try:
            import anthropic

            # Zero-arg client resolves ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / an `ant auth login` profile.
            self._client = anthropic.Anthropic(timeout=cfg.timeout_seconds, max_retries=1)
            self.available = bool(
                os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE") or os.environ.get("NARRATIVE_FORCE_ENABLE") == "1"
            )
        except Exception:  # pragma: no cover - SDK missing or misconfigured
            logger.warning("Anthropic SDK unavailable; narratives use the template", exc_info=True)

    def generate(self, decision: dict, explanation: dict) -> dict:
        fallback = {"text": template_narrative(decision, explanation), "source": "template"}
        if not self.available or self._client is None:
            return fallback

        import anthropic

        facts = {
            "decision": decision["decision"],
            "risk_tier": decision["risk_label"],
            "probability_of_high_risk": decision["high_risk_probability"],
            "factors_against": [
                {"factor": r["label"], "applicant_value": r["display_value"], "typical_value": r["typical_value"]}
                for r in explanation["reasons"]
            ],
            "factors_in_favour": [
                {"factor": m["label"], "applicant_value": m["display_value"], "typical_value": m["typical_value"]}
                for m in explanation["mitigating_factors"]
            ],
        }
        try:
            response = self._client.beta.messages.create(
                model=self.cfg.model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                output_config={"effort": self.cfg.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": json.dumps(facts, ensure_ascii=False)}],
            )
        except anthropic.RateLimitError:
            logger.warning("Narrative rate limited; using template")
            return fallback
        except anthropic.APIStatusError as e:
            logger.warning("Narrative API error %s; using template", e.status_code)
            return fallback
        except anthropic.APIConnectionError:
            logger.warning("Narrative API unreachable; using template")
            return fallback

        if response.stop_reason in ("refusal", "max_tokens"):
            logger.warning("Narrative stopped with %s; using template", response.stop_reason)
            return fallback
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if not text:
            return fallback
        return {"text": text, "source": f"llm:{response.model}"}
