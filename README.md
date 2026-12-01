# TicketPilot — Week 1: Tool-Calling LLM

An order-status support agent that answers by **calling a real Python function**
(tool calling) instead of guessing. Built for the SkillMe AI Engineering
internship, Week 1.

## How it works

1. The question and the `lookup_order_status` tool schema go to Groq (`openai/gpt-oss-120b`).
2. The model returns a `tool_call` like `{"order_id": "A123"}` instead of an answer.
3. `agent.py` runs the real `lookup_order_status()` function.
4. The result goes back to the model as a `tool` message.
5. The model writes a final answer grounded in the returned data.

## Setup and run

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env     # then put your GROQ_API_KEY in .env
    python agent.py

## What it looks like

    $ python agent.py

    === RAW RESPONSE #1 (look for tool_calls) ===
    ... tool_calls=[... function=Function(arguments='{"order_id":"A123"}',
        name='lookup_order_status') ...]

    --> MODEL CALLED: lookup_order_status({'order_id': 'A123'})
    <-- TOOL RESULT: {'order_id': 'A123', 'status': 'shipped',
        'carrier': 'BlueDart', 'eta': '2026-12-03', ...}

    === RAW RESPONSE #2 (final answer) ===
    Order A123 Status:
    - Current Status: Shipped
    - Carrier: BlueDart
    - Estimated Delivery (ETA): December 3, 2026

Unknown IDs are handled honestly:

    > What's the status of order Z999?
    I couldn't find any order with the ID Z999.

## Why this matters

- Known ID -> correct, tool-grounded answer (not a guess).
- Unknown ID -> tool returns `not_found` and the model reports that honestly.
- The API key lives only in `.env` (git-ignored) and never appears in code or history.
- The raw API responses are printed, so the tool-call step is visible before the answer.

## Files

- `agent.py` — tool function, JSON schema, and the agent loop
- `requirements.txt` — dependencies
- `.env.example` — which environment variables are needed
