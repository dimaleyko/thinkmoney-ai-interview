"""DeepEval evaluation suite for thinkmoney customer service agents.

Tests faithfulness of LLM-generated responses against ground truth sources
to detect hallucination. Run with:

    PYTHONPATH=. deepeval test run evals/test_agents.py

These are separate from the pytest suite in tests/ — they make real LLM API
calls and use an evaluator LLM to score responses, so they are slower and
not intended for CI.
"""

import asyncio
from langchain_core.messages import HumanMessage, ToolMessage
from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from src.agents.triage import create_triage_node, search_knowledge_base
from src.config import get_llm
from src.models import MOCK_USER


_llm = get_llm("anthropic", "claude-haiku-4-5-20251001")


class AnthropicEvaluator(DeepEvalBaseLLM):
    """Wraps the Anthropic LLM for use as DeepEval's evaluator model.

    DeepEval defaults to GPT for metric evaluation. This evaluator lets
    FaithfulnessMetric use Anthropic instead, so no OpenAI key is needed.
    """

    def load_model(self):
        return _llm

    def generate(self, prompt: str, schema=None) -> str:
        response = _llm.invoke([HumanMessage(content=prompt)])
        return response.content

    async def a_generate(self, prompt: str, schema=None) -> str:
        for attempt in range(4):
            try:
                response = await _llm.ainvoke([HumanMessage(content=prompt)])
                return response.content
            except Exception as e:
                if "overloaded" in str(e).lower() and attempt < 3:
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise

    def get_model_name(self) -> str:
        return "claude-haiku-4-5-20251001"


_evaluator = AnthropicEvaluator()


def _run_triage_faithfulness(user_message: str):
    """Run the triage agent and evaluate faithfulness of its KB response."""
    triage_node = create_triage_node(_llm, available_agents={
        "card": "List cards, freeze/unfreeze cards, order replacement cards, check card status",
    })

    # Step 1: run triage — it calls search_knowledge_base
    state = {
        "messages": [HumanMessage(content=user_message)],
        "user_info": MOCK_USER,
        "current_agent": "triage",
    }
    result1 = triage_node(state)
    tool_call = next(tc for tc in result1["messages"][-1].tool_calls if tc["name"] == "search_knowledge_base")

    # Step 2: execute the tool to get actual KB content
    kb_result = search_knowledge_base.invoke(tool_call["args"])

    # Step 3: run triage again with KB result — generates final response
    state["messages"] += [
        result1["messages"][-1],
        ToolMessage(content=kb_result, tool_call_id=tool_call["id"]),
    ]
    result2 = triage_node(state)
    final_response = result2["messages"][-1].content

    test_case = LLMTestCase(
        input=user_message,
        actual_output=final_response,
        retrieval_context=[kb_result],
    )
    assert_test(test_case, [FaithfulnessMetric(threshold=0.8, model=_evaluator)])


def test_triage_kb_faithfulness_card_delivery_fee():
    """Triage response about express delivery fee should be faithful to KB content."""
    _run_triage_faithfulness("What is the fee for express card delivery?")


def test_triage_kb_faithfulness_replacement_card_timeline():
    """Triage response about replacement card timeline should be faithful to KB content."""
    _run_triage_faithfulness("How long does a standard replacement card take to arrive?")


def test_triage_kb_faithfulness_kyc_verification():
    """Triage response about KYC verification should be faithful to KB content."""
    _run_triage_faithfulness("What happens if I don't complete my KYC verification?")
