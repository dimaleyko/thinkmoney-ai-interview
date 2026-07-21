"""Shared handoff tool for returning control from a sub-agent to triage."""

from langchain_core.tools import tool


@tool
def complete_and_return(message: str) -> str:
    """Signal that this agent has finished handling the current request and is
    returning control to the triage agent.

    Call this when you are done for the current turn — whether you successfully
    completed an action, the customer cancelled, or the request was out of scope.
    The message will be shown to the customer as your final response.

    Use ask_customer instead when you still need information from the customer
    before you can act.

    Args:
        message: The final response to show the customer.
    """
    return message
