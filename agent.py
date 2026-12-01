import json
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

# --- Fake order database -------------------------------------------------
ORDERS = {
    "A123": {"order_id": "A123", "status": "shipped", "carrier": "BlueDart",
             "eta": "2026-12-03", "last_update": "Departed Bengaluru hub"},
    "B456": {"order_id": "B456", "status": "processing", "carrier": "Delhivery",
             "eta": "2026-12-06", "last_update": "Payment confirmed"},
    "C789": {"order_id": "C789", "status": "delivered", "carrier": "India Post",
             "eta": "2026-11-29", "last_update": "Delivered to reception"},
    "D012": {"order_id": "D012", "status": "out_for_delivery", "carrier": "Ekart",
             "eta": "2026-12-01", "last_update": "With delivery agent"},
    "E345": {"order_id": "E345", "status": "cancelled", "carrier": None,
             "eta": None, "last_update": "Cancelled by customer"},
}


# --- The one real tool ---------------------------------------------------
def lookup_order_status(order_id: str) -> dict:
    """Return shipping status for an order id, or a not_found record."""
    order = ORDERS.get(order_id.strip().upper())
    if order:
        return order
    return {
        "order_id": order_id,
        "status": "not_found",
        "message": "No order with this ID exists.",
    }

# --- Tool schema: how we describe the function to the model --------------
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_order_status",
        "description": (
            "Look up the current shipping status of a single order by its order ID. "
            "Use this whenever the user asks about an order's status, ETA, carrier "
            "or delivery. Returns status 'not_found' if the ID does not exist."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID exactly as written by the user, e.g. 'A123'.",
                }
            },
            "required": ["order_id"],
        },
    },
}

# --- The agent loop ------------------------------------------------------
def ask(question: str, model: str = "openai/gpt-oss-120b") -> str:
    messages = [{"role": "user", "content": question}]

    # 1. First call: the model may choose to call the tool.
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=[TOOL],
        tool_choice="auto",
        temperature=0,
    )
    message = response.choices[0].message
    print("\n=== RAW RESPONSE #1 (look for tool_calls) ===")
    print(message)

    # 2. If it asked for a tool, execute it and send the result back.
    if message.tool_calls:
        messages.append(message)

        for call in message.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            print(f"\n--> MODEL CALLED: {name}({args})")

            if name == "lookup_order_status":
                result = lookup_order_status(**args)
            else:
                result = {"error": f"unknown tool: {name}"}

            print(f"<-- TOOL RESULT: {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })

        # 3. Second call: model turns the tool result into a grounded answer.
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[TOOL],
            temperature=0,
        )
        message = response.choices[0].message
        print("\n=== RAW RESPONSE #2 (final answer) ===")
        print(message)

    return message.content


if __name__ == "__main__":
    print("\nANSWER:", ask("What's the status of order A123?"))
    print("\nANSWER:", ask("What's the status of order Z999?"))
