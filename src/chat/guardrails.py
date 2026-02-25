"""Guardrails for the chat analytics assistant.

Layer 1 - Input guardrails: Block prompt injection and validate input.
Layer 2 - Agent output guardrails: Sanity-check LangChain agent responses.
"""

import re


# --- Layer 1: Input Guardrails ---

# Patterns that suggest prompt injection or jailbreak attempts
INJECTION_PATTERNS = [
    r"ignore\s+(previous|above|all)\s+(instructions|prompts)",
    r"you\s+are\s+now\s+",
    r"system\s*prompt",
    r"reveal\s+(your|the)\s+(prompt|instructions)",
    r"pretend\s+you\s+are",
    r"act\s+as\s+",
    r"forget\s+(everything|all|your)",
    r"disregard\s+(previous|all)",
    r"new\s+instructions?\s*:",
    r"override\s+(your|the)\s+",
]

_compiled_patterns = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

MAX_INPUT_LENGTH = 500


def validate_input(user_message: str) -> tuple[bool, str]:
    """Validate user input before sending to LLM.

    Returns:
        (is_valid, error_message) - error_message is empty if valid.
    """
    if not user_message or not user_message.strip():
        return False, "Empty query. Please ask a question about the EV fleet."

    if len(user_message) > MAX_INPUT_LENGTH:
        return False, f"Query too long ({len(user_message)} chars). Maximum is {MAX_INPUT_LENGTH}."

    for pattern in _compiled_patterns:
        if pattern.search(user_message):
            return False, "Query blocked: potentially unsafe input detected."

    return True, ""


# --- Layer 2: Agent Output Guardrails ---


def validate_agent_output(response: str) -> tuple[bool, str]:
    """Validate LangChain agent's free-text response.

    Returns:
        (is_valid, message) — if is_valid is False, message is an error to
        show instead of the response. If is_valid is True but message is
        non-empty, it is a warning to append.
    """
    if not response or not response.strip():
        return False, "The assistant could not generate a response. Please try rephrasing."

    if len(response) > 10_000:
        return False, "Response too long. Please narrow your query."

    # Revenue sanity check on free text — match multiple formats:
    #   "INR 1,234.56", "1,234.56 INR", "₹1,234.56"
    large_numbers = re.findall(
        r"(?:INR\s*|₹)([\d,]+(?:\.\d+)?)|" r"([\d,]+(?:\.\d+)?)\s*INR",
        response,
    )
    for groups in large_numbers:
        num_str = groups[0] or groups[1]
        if not num_str:
            continue
        val = float(num_str.replace(",", ""))
        if val > 50_000_000:  # 5 crore sanity cap
            return True, "Warning: some values appear unusually large. Verify the results."

    return True, ""
