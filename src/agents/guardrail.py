"""Guardrail agent — entry-point content screening using AWS Bedrock Guardrails.

Sits at the start of the graph before triage, screening every customer message
for prompt injection, harmful content, PII, and denied topics. If the guardrail
intervenes, the graph routes to END with a polite refusal. If clean, the message
passes through to triage.

check_guardrail() is also called directly in main.py to screen interrupt resume
inputs, which bypass the graph entry point.
"""

import boto3

from langchain_core.messages import AIMessage

from src.models import AgentState


_GUARDRAIL_ID = "bwmv8r4ahku6"
_GUARDRAIL_VERSION = "DRAFT"

GUARDRAIL_REFUSAL = (
    "I'm sorry, I'm not able to help with that request. "
    "If you have a question about your thinkmoney account, "
    "I'm happy to help."
)


def check_guardrail(text: str) -> bool:
    """Return True if the input is blocked by the Bedrock guardrail, False if clean.

    Fails open (returns False) if AWS credentials are unavailable, so local dev
    is unaffected when no guardrail is configured.
    """
    try:
        client = boto3.client("bedrock-runtime", region_name="us-east-1")
        response = client.apply_guardrail(
            guardrailIdentifier=_GUARDRAIL_ID,
            guardrailVersion=_GUARDRAIL_VERSION,
            source="INPUT",
            content=[{"text": {"text": text}}],
        )
        return response["action"] == "GUARDRAIL_INTERVENED"
    except Exception:
        return False


def guardrail_node(state: AgentState) -> dict:
    """Entry-point guardrail node using AWS Bedrock Guardrails.

    Screens every customer message before it reaches triage. Guards against:
    - Prompt injection / jailbreak attempts
    - Harmful content (hate speech, abuse, violent language)
    - PII in inputs (e.g. full card numbers accidentally submitted)
    - Denied topics (investment advice, legal advice, out-of-scope requests)

    If the guardrail intervenes, returns a polite refusal and the graph routes
    to END. If clean, returns an empty dict and the graph routes to triage.
    """
    last_message = state["messages"][-1]

    if check_guardrail(last_message.content):
        return {"messages": [AIMessage(content=GUARDRAIL_REFUSAL)]}

    return {}
