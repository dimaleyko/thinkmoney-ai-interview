# Implementation Plan

## Overview
One sub-agent (card) plus three technology integrations (Bedrock provider, guardrails, DeepEval evals).

---

## 1. Card Agent
**File:** `src/agents/card.py`
- Create `create_card_node(llm)` factory function following the `triage.py` pattern
- Bind `CARD_TOOLS` to the LLM
- System prompt covers:
  - Always call `list_cards` first if no card ID specified, then use `ask_customer` to clarify which card — never return plain text mid-operation
  - Handle freeze, unfreeze, replacement, status checks
  - Set `current_agent` to `"card"` in state return
- `ask_customer` tool defined in `card.py` — calls `interrupt()` to pause the graph and get customer input, keeping the conversation within the card agent
- Note: confirmation before destructive actions is enforced at the graph level (see below), not via system prompt
- When card node receives a routed state, it adds a ToolMessage for the orphaned `route_to_agent` tool_use block and writes it to state, so triage sees clean history on return

**File:** `src/graph.py`
- Import `create_card_node`, `CARD_TOOLS`, and `ask_customer`
- Add `"card"` to both `agent_map` and `available_agents`
- Register `"card"` node and `"card_tools"` ToolNode (includes `ask_customer`)
- Add a `confirm_card_action` interrupt node that sits between `"card"` and `"card_tools"`:
  - Inspects pending tool calls in state
  - If `freeze_card` or `order_replacement_card` is detected, calls LangGraph `interrupt()` to pause graph execution and present a confirmation message to the user
  - If user confirms → routes to `"card_tools"` to execute
  - If user declines → routes back to `"card"` with a cancellation message
- Add unconditional edge from `"card_tools"` back to `"card"`

**Status:** Complete

---

## 2. AWS Bedrock Provider
**File:** `src/config.py`
- Add a `"bedrock"` case to `get_llm()` using `langchain-aws` `ChatBedrock`
- Default model: `anthropic.claude-3-5-sonnet-20241022-v2:0`
- Follow same pattern as existing providers with ImportError handling
- Runnable via `uv run thinkmoney --provider bedrock`

**Status:** Pending

---

## 3. Guardrails Node
**File:** `src/agents/guardrail.py`
- `guardrail_node` function using `boto3` to call Bedrock's `apply_guardrail` API
- Sits at the entry point of the graph, before triage
- Guards against:
  - **Prompt injection / jailbreak attempts** — users trying to manipulate the agent outside its scope
  - **Harmful content** — hate speech, abuse, violent language
  - **PII in inputs** — users accidentally submitting sensitive data such as full card numbers
  - **Denied topics** — requests clearly outside thinkmoney's scope (e.g. investment advice, legal advice)
- If guardrail intervenes — returns a polite refusal message and routes to END
- If clean — passes through to triage
- `check_guardrail()` also called in `main.py` to screen interrupt resume inputs, which bypass the graph entry point
- Requires: AWS account, configured credentials, and a guardrail created in the AWS console (provides a guardrail ID)

**Status:** Complete

---

## 4. DeepEval Eval Suite
**Directory:** `evals/`
- `evals/test_agents.py` with KB faithfulness tests for triage:
  - **Card delivery fee** — does triage accurately report the express delivery fee from the KB?
  - **Replacement card timeline** — does triage accurately report standard delivery timelines?
  - **KYC verification consequences** — does triage accurately describe what happens without KYC?
- Uses `FaithfulnessMetric` with a custom `AnthropicEvaluator` wrapper (avoids needing an OpenAI key)
- Tests run sequentially as separate functions (not parametrized) to avoid Anthropic 529 rate limit errors
- Runs separately from pytest via `PYTHONPATH=. deepeval test run evals/test_agents.py`

**Status:** Complete

---

## Order of Implementation
1. ~~Card agent + wire into graph~~ ✓
2. ~~Test card agent end to end manually~~ ✓
3. ~~DeepEval eval suite~~ ✓
4. ~~Guardrails node~~ ✓
5. Bedrock provider
