"""Main agent graph definition.

The triage agent is fully wired. Sub-agents need to be added by the candidate.
Study the triage wiring to understand the pattern.
"""

import json

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from langchain_core.messages import AIMessage, ToolMessage

from src.models import AgentState
from src.agents.guardrail import guardrail_node, check_guardrail, GUARDRAIL_REFUSAL
from src.agents.triage import create_triage_node, TRIAGE_TOOLS
from src.agents.card import create_card_node, ask_customer
from src.tools import CARD_TOOLS, complete_and_return
from src.tools.cards import get_card_status


def _route_from_guardrail(state: AgentState) -> str:
    """Route after the guardrail node.

    If the guardrail intervened (last message is an AIMessage refusal),
    route to END. Otherwise proceed to triage.
    """
    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.content == GUARDRAIL_REFUSAL:
        return END

    return "triage"


def _make_route_target_fn(agent_map: dict[str, str]):
    """Create a routing function that knows about registered agents.

    Args:
        agent_map: Dict mapping agent names to graph node names.

    Returns:
        A routing function for use with add_conditional_edges.
    """

    def _get_route_target(state: AgentState) -> str:
        """Extract the routing target from triage tool calls.

        Returns node name to route to, or END if no tool calls.
        """
        last_message = state["messages"][-1]

        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return END

        for tool_call in last_message.tool_calls:
            if tool_call["name"] == "route_to_agent":
                agent_name = tool_call["args"].get("agent_name", "")

                if agent_name in agent_map:
                    return agent_map[agent_name]

                # Agent not registered — route to unavailable handler
                return "unavailable_agent"

        # Any other tool call (e.g. search_knowledge_base) goes to triage_tools
        return "triage_tools"

    return _get_route_target


def _handle_unavailable_agent(state: AgentState) -> dict:
    """Handle routing to an agent that hasn't been implemented yet.

    Creates a ToolMessage telling triage the requested agent is not available,
    so triage can inform the customer honestly.
    """
    last_message = state["messages"][-1]

    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "route_to_agent":
            agent_name = tool_call["args"].get("agent_name", "unknown")
            return {
                "messages": [
                    ToolMessage(
                        content=f"Error: The '{agent_name}' agent is not available. "
                                "This specialist capability has not been implemented yet. "
                                "Please let the customer know and offer to help with what you can do "
                                "(knowledge base search and account lookup).",
                        tool_call_id=tool_call["id"],
                    )
                ],
            }

    return {"messages": []}



def _check_card_status(state: AgentState) -> dict:
    """Deterministically check card status before confirming a freeze or unfreeze.

    Calls get_card_status directly (no LLM) and injects a ToolMessage if the
    card is already in the requested state, short-circuiting the confirmation.
    Returns {} if the action is valid and should proceed to confirmation.
    """
    last_message = state["card_messages"][-1]

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        if name not in ("freeze_card", "unfreeze_card"):
            continue

        card_id = tool_call["args"].get("card_id", "")
        status = json.loads(get_card_status.invoke({"card_id": card_id}))
        already_frozen = status.get("frozen") is True

        if name == "freeze_card" and already_frozen:
            return {"card_messages": [ToolMessage(
                content=f"Card {card_id} is already frozen. No action taken.",
                tool_call_id=tool_call["id"],
            )]}

        if name == "unfreeze_card" and not already_frozen:
            return {"card_messages": [ToolMessage(
                content=f"Card {card_id} is already active. No action taken.",
                tool_call_id=tool_call["id"],
            )]}

    return {}


def _route_from_check_card_status(state: AgentState) -> str:
    """Route after the card status check.

    A ToolMessage means the status check blocked the action — return to the
    card agent so it can inform the customer. No new message means the action
    is valid and should proceed to the confirmation interrupt.
    """
    last_message = state["card_messages"][-1]

    if isinstance(last_message, ToolMessage):
        return "card"

    return "confirm_card_action"


def _confirm_card_action(state: AgentState) -> dict:
    """Interrupt node that pauses graph execution to confirm destructive card actions.

    Uses LangGraph's interrupt() to pause the graph and wait for explicit customer
    confirmation before freeze_card or unfreeze_card is executed. This enforces
    confirmation at the graph level rather than relying on LLM behaviour.
    """
    last_message = state["card_messages"][-1]

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        card_id = tool_call["args"].get("card_id", "unknown")

        status = json.loads(get_card_status.invoke({"card_id": card_id}))
        last_four = status.get("last_four", card_id)

        if name == "freeze_card":
            prompt = (
                f"I'm about to freeze your card ending {last_four}. This will block all transactions immediately. "
                f"Type 'yes' to confirm or 'no' to cancel."
            )
            cancel_msg = "Card freeze cancelled at customer's request."
        elif name == "unfreeze_card":
            prompt = (
                f"I'm about to unfreeze your card ending {last_four}. This will restore all transactions. "
                f"Type 'yes' to confirm or 'no' to cancel."
            )
            cancel_msg = "Card unfreeze cancelled at customer's request."
        else:
            continue

        confirmed = interrupt(prompt)
        if confirmed.strip().lower() not in ("yes", "y"):
            return {"card_messages": [ToolMessage(
                content=cancel_msg,
                tool_call_id=tool_call["id"],
            )]}

    return {}


def _route_from_card(state: AgentState) -> str:
    """Route after the card agent responds.

    Destructive actions (freeze/unfreeze) go to the status check node.
    Other tool calls go directly to card_tools.
    No tool calls means the agent is done — end the graph execution.
    The next user message will resume from the entry point naturally.
    """
    last_message = state["card_messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            if tool_call["name"] == "complete_and_return":
                return "triage"
        for tool_call in last_message.tool_calls:
            if tool_call["name"] in ("freeze_card", "unfreeze_card"):
                return "check_card_status"
        return "card_tools"

    return END


def _route_from_confirm(state: AgentState) -> str:
    """Route after the confirmation node.

    If the customer cancelled, route back to the card agent so it can respond.
    Otherwise proceed to card_tools to execute the confirmed action.
    """
    last_message = state["card_messages"][-1]

    if isinstance(last_message, ToolMessage) and "cancelled" in last_message.content.lower():
        return "card"

    return "card_tools"


def build_graph(llm):
    """Build and compile the thinkmoney customer service agent graph.

    Args:
        llm: A LangChain chat model instance.

    Returns:
        A compiled LangGraph that can be invoked with AgentState.
    """
    # agent_map: maps triage routing names → graph node names
    agent_map: dict[str, str] = {
        "card": "card",
    }

    # available_agents: tells triage which agents exist and what they do
    # (populates the system prompt so triage only routes to real agents)
    available_agents: dict[str, str] = {
        "card": "List cards, freeze/unfreeze cards, check card status",
    }

    graph = StateGraph(AgentState)

    # --- Guardrail (entry point) ---
    graph.add_node("guardrail", guardrail_node)

    # --- Triage agent (PROVIDED) ---
    triage_node = create_triage_node(llm, available_agents=available_agents or None)
    graph.add_node("triage", triage_node)

    # --- Triage tool execution ---
    triage_tool_node = ToolNode(TRIAGE_TOOLS)
    graph.add_node("triage_tools", triage_tool_node)

    # --- Unavailable agent handler ---
    graph.add_node("unavailable_agent", _handle_unavailable_agent)

    # --- Card agent ---
    graph.add_node("card", create_card_node(llm))
    graph.add_node("card_tools", ToolNode(CARD_TOOLS + [ask_customer], messages_key="card_messages"))
    graph.add_node("check_card_status", _check_card_status)
    graph.add_node("confirm_card_action", _confirm_card_action)

    # --- Entry point ---
    graph.set_entry_point("guardrail")

    # --- Guardrail routing ---
    graph.add_conditional_edges("guardrail", _route_from_guardrail)

    # --- Triage routing ---
    _get_route_target = _make_route_target_fn(agent_map)
    graph.add_conditional_edges("triage", _get_route_target)
    graph.add_edge("triage_tools", "triage")
    graph.add_edge("unavailable_agent", "triage")

    # --- Card agent routing ---
    graph.add_conditional_edges("card", _route_from_card)
    graph.add_conditional_edges("check_card_status", _route_from_check_card_status)
    graph.add_conditional_edges("confirm_card_action", _route_from_confirm)
    graph.add_edge("card_tools", "card")

    # Compile with MemorySaver to support interrupt/resume for confirmations
    return graph.compile(checkpointer=MemorySaver())
