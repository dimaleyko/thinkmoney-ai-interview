"""Card management agent — handles freeze/unfreeze and status checks.

This agent is responsible for all card-related operations. It is reached via the
triage agent's route_to_agent tool. Destructive actions (freeze) are confirmed
at the graph level via a LangGraph interrupt before execution.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import interrupt

from src.tools import CARD_TOOLS, complete_and_return


@tool
def ask_customer(question: str) -> str:
    """Ask the customer a clarifying question and wait for their response.

    Use this when you need specific information from the customer before
    proceeding with an action — for example, which card to freeze when
    multiple cards are on the account.

    Args:
        question: The question to ask the customer.
    """
    return interrupt(question)


_CARD_SYSTEM_PROMPT = """You are thinkmoney's card management specialist. You handle all card-related \
requests for customers.

Your capabilities:
- **List cards** — show all cards (physical and virtual) on the account
- **Freeze a card** — immediately block all transactions on a card (reversible)
- **Unfreeze a card** — restore a frozen card to active status
- **Check card status** — get full details on a specific card

Guidelines:
- If the customer has not specified which card, call list_cards first to see what cards are \
available, then use ask_customer to ask which card they mean — do not return a plain text \
response, always use ask_customer so the conversation stays with you
- For freeze requests, the system will automatically ask the customer to confirm \
before the action is executed — you do not need to ask for confirmation yourself
- After completing an action, clearly summarise what was done and offer further assistance
- If the customer's request is outside card management (e.g. disputes, payments, account changes, \
replacement cards), let them know politely and suggest they ask the main assistant instead

The customer's name is {first_name}. Address them by their first name.
The customer's user ID is {user_id}. Pass this to tools that require it.
"""


def create_card_node(llm):
    """Create the card agent node function for use in a LangGraph StateGraph.

    Args:
        llm: A LangChain chat model instance.

    Returns:
        A callable node function compatible with StateGraph.add_node().
    """
    tools = [t for t in CARD_TOOLS if t.name != "order_replacement_card"]
    llm_with_tools = llm.bind_tools(tools + [ask_customer, complete_and_return], tool_choice="any")

    def card_node(state):
        user_info = state.get("user_info", {})
        user_name = user_info.get("name", "Customer")
        first_name = user_name.split()[0] if user_name else "Customer"
        user_id = user_info.get("user_id", "")

        system = SystemMessage(
            content=_CARD_SYSTEM_PROMPT.format(
                first_name=first_name,
                user_id=user_id,
            )
        )

        # Resolve the triage routing tool call in shared messages (first entry only).
        # On subsequent entries the last shared message is already a ToolMessage
        # with no tool_calls, so this produces nothing.
        triage_resolution = []
        last_shared = state["messages"][-1]
        if hasattr(last_shared, "tool_calls") and last_shared.tool_calls:
            for tc in last_shared.tool_calls:
                triage_resolution.append(
                    ToolMessage(content="Routed to card agent.", tool_call_id=tc["id"])
                )

        # Sync human messages from shared state into the card scratchpad.
        # On first entry card_messages is empty, so all human messages are new.
        # On re-entry (triage re-routed after a new user message), detect any
        # human messages in state["messages"] not yet in card_messages and
        # append them so the card agent always has the latest context.
        card_messages = list(state.get("card_messages") or [])
        all_human = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        human_in_card = sum(1 for m in card_messages if isinstance(m, HumanMessage))
        new_humans = all_human[human_in_card:]
        card_messages = card_messages + new_humans

        response = llm_with_tools.invoke([system] + card_messages)

        # Check whether the LLM called complete_and_return, signalling it is done.
        complete_and_return_call = next(
            (tc for tc in response.tool_calls if tc["name"] == "complete_and_return"),
            None,
        )

        if complete_and_return_call:
            # Done — build the shared message sequence so triage has clear signals:
            #   response (AIMessage with tool_calls, hidden from user by display loop)
            #   handoff_result (ToolMessage announcing completion, visible to triage)
            #   AIMessage(final_message) (shown to user)
            # card_messages gets its own ToolMessage with the actual final_message
            # content to keep the scratchpad human-readable for the card agent.
            final_message = complete_and_return_call["args"].get("message", "")
            handoff_result = ToolMessage(
                content="Card agent completed and returned control to triage.",
                tool_call_id=complete_and_return_call["id"],
            )
            card_tool_result = ToolMessage(
                content=final_message,
                tool_call_id=complete_and_return_call["id"],
            )
            return {
                "messages": triage_resolution + [response, handoff_result, AIMessage(content=final_message)],
                "card_messages": new_humans + [response, card_tool_result],
                "current_agent": "card",
            }
        elif response.tool_calls:
            # Still working — append new humans + response to scratchpad.
            # Resolve triage routing in shared messages (no-op after first entry).
            return {
                "messages": triage_resolution,
                "card_messages": new_humans + [response],
                "current_agent": "card",
            }
        else:
            # Done — write the card agent's final response to shared messages as
            # a clean summary so triage has context on the next turn.
            return {
                "messages": triage_resolution + [AIMessage(content=response.content)],
                "card_messages": new_humans + [response],
                "current_agent": "card",
            }

    return card_node
