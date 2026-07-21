"""Card management agent — handles freeze/unfreeze and status checks.

This agent is responsible for all card-related operations. It is reached via the
triage agent's route_to_agent tool. Destructive actions (freeze) are confirmed
at the graph level via a LangGraph interrupt before execution.
"""

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import interrupt

from src.tools import CARD_TOOLS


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
    llm_with_tools = llm.bind_tools(tools + [ask_customer])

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
        messages = state["messages"]
        extra = []
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            for tc in last.tool_calls:
                extra.append(ToolMessage(content="Routed to card agent.", tool_call_id=tc["id"]))

        response = llm_with_tools.invoke([system] + messages + extra)
        return {"messages": extra + [response], "current_agent": "card"}

    return card_node
