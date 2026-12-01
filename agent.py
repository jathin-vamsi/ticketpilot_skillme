import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from groq import Groq

DEFAULT_MODEL = "openai/gpt-oss-20b"
MAX_TOOL_ROUNDS = 5
MAX_COMPLETION_TOKENS = 400
LOGGER = logging.getLogger("ticketpilot")

ORDERS: dict[str, dict[str, Any]] = {
    "A123": {
        "order_id": "A123",
        "status": "shipped",
        "carrier": "BlueDart",
        "eta": "2026-12-03",
        "last_update": "Departed Bengaluru hub",
        "payment_captured": True,
    },
    "B456": {
        "order_id": "B456",
        "status": "processing",
        "carrier": "Delhivery",
        "eta": "2026-12-06",
        "last_update": "Payment confirmed",
        "payment_captured": True,
    },
    "C789": {
        "order_id": "C789",
        "status": "delivered",
        "carrier": "India Post",
        "eta": "2026-11-29",
        "last_update": "Delivered to reception",
        "payment_captured": True,
    },
    "D012": {
        "order_id": "D012",
        "status": "out_for_delivery",
        "carrier": "Ekart",
        "eta": "2026-12-01",
        "last_update": "With delivery agent",
        "payment_captured": True,
    },
    "E345": {
        "order_id": "E345",
        "status": "cancelled",
        "carrier": None,
        "eta": None,
        "last_update": "Cancelled by customer",
        "payment_captured": True,
    },
    "F678": {
        "order_id": "F678",
        "status": "shipped",
        "carrier": "BlueDart",
        "eta": "2026-12-04",
        "last_update": "Departed Mumbai hub",
        "payment_captured": True,
    },
}

SYSTEM_PROMPT = """You are TicketPilot, a support-ticket triage agent.
For every ticket, call classify_ticket_category with the subject and body.
For order status, shipping, ETA, delivery, cancellation, or refund questions
with an order ID, call lookup_order_status. For each refund request with an
order ID, also call check_refund_eligibility before giving a decision. Call
independent tools together when possible. Use tool results as the only source
of order and refund facts. Never invent dates, status, or eligibility.
Eligibility does not mean a refund has been issued. If an order ID or critical
detail is missing, ask the customer for it or escalate when appropriate.
Respond briefly and empathetically. Never claim an action was completed
unless a tool result confirms it."""


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Return shipping details for an order, or a not_found record."""
    if not isinstance(order_id, str):
        raise TypeError("order_id must be a string.")
    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is not None:
        return dict(order)
    return {
        "order_id": normalized_id,
        "status": "not_found",
        "message": "No order with this ID exists.",
    }


def classify_ticket_category(text: str) -> dict[str, str]:
    """Classify ticket text deterministically, prioritizing product defects."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    normalized_text = text.casefold()
    keywords = {
        "bug": ("damaged", "broken", "wrong item", "defective", "error"),
        "billing": (
            "invoice",
            "charged twice",
            "duplicate charge",
            "double billed",
            "charged",
            "charge",
            "payment",
            "billed",
            "refund",
        ),
        "shipping": (
            "delivery",
            "tracking",
            "shipped",
            "package",
            "eta",
            "arrived",
        ),
    }
    for category, terms in keywords.items():
        if any(term in normalized_text for term in terms):
            return {"category": category}
    return {"category": "other"}


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Apply the local refund policy without claiming a refund was issued."""
    if not isinstance(order_id, str):
        raise TypeError("order_id must be a string.")
    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)
    if order is None:
        return {
            "order_id": normalized_id,
            "eligible": None,
            "reason": "The order could not be found, so eligibility cannot be assessed.",
            "next_step": "Confirm the order ID with the customer.",
        }

    status = order["status"]
    if status == "delivered":
        return {
            "order_id": normalized_id,
            "eligible": True,
            "reason": "Delivered orders are eligible for a refund request.",
            "next_step": "The customer can request a return or refund.",
        }
    if status == "cancelled":
        captured = bool(order["payment_captured"])
        return {
            "order_id": normalized_id,
            "eligible": captured,
            "reason": (
                "The cancelled order has a captured payment."
                if captured
                else "No payment was captured for the cancelled order."
            ),
            "next_step": (
                "A refund can be requested for the captured payment."
                if captured
                else "No refund is needed unless a payment appears."
            ),
        }
    if status == "processing":
        return {
            "order_id": normalized_id,
            "eligible": True,
            "reason": "The order is still processing and can be cancelled.",
            "next_step": "Request cancellation before the order ships.",
        }
    return {
        "order_id": normalized_id,
        "eligible": False,
        "reason": f"The order is {status.replace('_', ' ')} and is not yet eligible.",
        "next_step": "Contact support after delivery to request a return.",
    }


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Mark a ticket for human review when it cannot be resolved safely."""
    if not isinstance(reason, str):
        raise TypeError("reason must be a string.")
    return {"escalated": True, "reason": reason.strip()}


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": (
                "Look up current shipping status, carrier, ETA, and payment "
                "capture for one order. Use for order-status and delivery questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, for example A123.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_ticket_category",
            "description": "Classify ticket text as billing, shipping, bug, or other.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": (
                "Check refund eligibility under local policy. Call before "
                "answering a refund request; eligibility does not issue a refund."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, for example C789.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate a ticket that cannot be resolved safely.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]


@dataclass
class ToolCallRecord:
    round_number: int
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    duration_seconds: float


@dataclass
class AgentOutcome:
    ticket_id: str
    category: str
    category_from_tool: bool
    reply: str
    tool_calls: list[ToolCallRecord]
    rounds_used: int
    max_rounds: int
    elapsed_seconds: float
    cached_prompt_tokens: int
    escalated: bool


def load_tickets(path: Path | None = None) -> list[dict[str, Any]]:
    """Read and validate the sample ticket dataset."""
    tickets_path = path or Path(__file__).with_name("tickets.json")
    try:
        with tickets_path.open(encoding="utf-8") as tickets_file:
            tickets = json.load(tickets_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load tickets from {tickets_path}: {error}") from error

    if not isinstance(tickets, list) or not 10 <= len(tickets) <= 15:
        raise ValueError("tickets.json must contain between 10 and 15 tickets.")

    required_fields = {"id", "subject", "body", "customer_email", "order_id"}
    seen_ticket_ids: set[str] = set()
    for index, ticket in enumerate(tickets, start=1):
        if not isinstance(ticket, dict) or not required_fields.issubset(ticket):
            raise ValueError(f"Ticket {index} is missing one or more required fields.")
        if not all(
            isinstance(ticket[field], str) and ticket[field].strip()
            for field in ("id", "subject", "body", "customer_email")
        ):
            raise ValueError(f"Ticket {index} has an empty or invalid required field.")
        if ticket["order_id"] is not None and not isinstance(ticket["order_id"], str):
            raise ValueError(f"Ticket {index} has an invalid order_id.")
        if isinstance(ticket["order_id"], str) and not ticket["order_id"].strip():
            raise ValueError(f"Ticket {index} has an empty order_id; use null if absent.")
        if ticket["id"] in seen_ticket_ids:
            raise ValueError(f"Ticket {index} duplicates ticket ID {ticket['id']}.")
        seen_ticket_ids.add(ticket["id"])
    return tickets


def _value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _cached_prompt_tokens(usage: Any) -> int:
    details = _value(usage, "prompt_tokens_details", {})
    cached_tokens = _value(details, "cached_tokens", 0)
    return cached_tokens if isinstance(cached_tokens, int) else 0


def _tool_message(call: Any) -> dict[str, Any]:
    function = _value(call, "function", {})
    return {
        "id": _value(call, "id"),
        "type": "function",
        "function": {
            "name": _value(function, "name"),
            "arguments": _value(function, "arguments", ""),
        },
    }


def _execute_tool(
    name: str, raw_arguments: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        LOGGER.warning("tool %s returned malformed JSON arguments", name)
        return {}, {"error": "Tool arguments were not valid JSON."}
    if not isinstance(arguments, dict):
        LOGGER.warning("tool %s arguments were not a JSON object", name)
        return {}, {"error": "Tool arguments must be a JSON object."}

    handler = TOOL_REGISTRY.get(name)
    if handler is None:
        LOGGER.warning("model requested unknown tool %s", name)
        return arguments, {"error": f"Unknown tool: {name}"}
    try:
        result = handler(**arguments)
    except TypeError as error:
        LOGGER.warning("tool %s rejected its arguments: %s", name, error)
        return arguments, {"error": f"Invalid arguments for {name}: {error}"}
    return arguments, result


def run_ticket(
    client: Any,
    ticket: dict[str, Any],
    model: str = DEFAULT_MODEL,
    max_rounds: int = MAX_TOOL_ROUNDS,
) -> AgentOutcome:
    """Run the bounded, multi-round tool-calling loop for one ticket."""
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1.")

    started_at = time.perf_counter()
    ticket_id = ticket["id"]
    ticket_text = f"Subject: {ticket['subject']}\nBody: {ticket['body']}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(ticket, ensure_ascii=False)},
    ]
    records: list[ToolCallRecord] = []
    category: str | None = None
    reply = ""
    rounds_used = 0
    cached_prompt_tokens = 0
    escalated = False

    for round_number in range(1, max_rounds + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            parallel_tool_calls=True,
            temperature=0,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
        rounds_used = round_number
        choices = _value(response, "choices", [])
        if not choices:
            raise ValueError(f"Groq returned no choices for ticket {ticket_id}.")
        assistant_message = _value(choices[0], "message", {})
        cached_prompt_tokens += _cached_prompt_tokens(_value(response, "usage"))
        tool_calls = _value(assistant_message, "tool_calls", []) or []

        if not tool_calls:
            reply = _value(assistant_message, "content", "") or ""
            break

        messages.append(
            {
                "role": "assistant",
                "content": _value(assistant_message, "content"),
                "tool_calls": [_tool_message(call) for call in tool_calls],
            }
        )
        for call in tool_calls:
            function = _value(call, "function", {})
            name = _value(function, "name", "")
            raw_arguments = _value(function, "arguments", "")
            tool_started_at = time.perf_counter()
            arguments, result = _execute_tool(name, raw_arguments)
            duration_seconds = time.perf_counter() - tool_started_at
            records.append(
                ToolCallRecord(
                    round_number=round_number,
                    name=name,
                    arguments=arguments,
                    result=result,
                    duration_seconds=duration_seconds,
                )
            )
            if name == "classify_ticket_category" and result.get("category") in {
                "billing",
                "shipping",
                "bug",
                "other",
            }:
                category = result["category"]
            if name == "escalate_to_human" and result.get("escalated") is True:
                escalated = True
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _value(call, "id"),
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

        if round_number == max_rounds:
            LOGGER.warning(
                "tool-call limit reached for ticket %s after %s rounds",
                ticket_id,
                max_rounds,
            )
            escalated = True
            reply = (
                "I could not safely verify all the details. I’m escalating this "
                "to a support specialist for review."
            )

    if not reply.strip():
        reply = (
            "I could not safely prepare a response. Please contact a support "
            "specialist for help."
        )
        escalated = True

    category_from_tool = category is not None
    if category is None:
        category = classify_ticket_category(ticket_text)["category"]

    return AgentOutcome(
        ticket_id=ticket_id,
        category=category,
        category_from_tool=category_from_tool,
        reply=reply.strip(),
        tool_calls=records,
        rounds_used=rounds_used,
        max_rounds=max_rounds,
        elapsed_seconds=time.perf_counter() - started_at,
        cached_prompt_tokens=cached_prompt_tokens,
        escalated=escalated,
    )


def print_outcome(ticket: dict[str, Any], outcome: AgentOutcome) -> None:
    print(f"\n[{ticket['id']}] {ticket['subject']}")
    category_source = "" if outcome.category_from_tool else " (local fallback)"
    print(f"Category: {outcome.category}{category_source}")
    for round_number in range(1, outcome.rounds_used + 1):
        round_records = [
            record
            for record in outcome.tool_calls
            if record.round_number == round_number
        ]
        if not round_records:
            continue
        print(f"Round {round_number}:")
        for record in round_records:
            arguments = json.dumps(record.arguments, ensure_ascii=False)
            result = json.dumps(record.result, ensure_ascii=False)
            print(f"  -> {record.name}({arguments})")
            print(f"  <- {result}")
    print(f"Final reply:\n{outcome.reply}")
    print(f"Rounds used: {outcome.rounds_used} / {outcome.max_rounds}")
    print(f"Tools called: {len(outcome.tool_calls)}")
    print(f"Latency: {outcome.elapsed_seconds:.2f}s")
    print(f"Cached prompt tokens: {outcome.cached_prompt_tokens}")
    if outcome.escalated:
        print("Outcome: escalated for human review")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("Set GROQ_API_KEY in .env or your environment before running.")

    tickets = load_tickets()
    model = os.getenv("TICKETPILOT_MODEL", DEFAULT_MODEL)
    client = Groq(api_key=api_key)
    for ticket in tickets:
        outcome = run_ticket(client, ticket, model=model)
        print_outcome(ticket, outcome)


if __name__ == "__main__":
    main()
