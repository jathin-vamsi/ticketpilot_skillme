# TicketPilot — Week 2: Multi-Tool Triage Agent

TicketPilot extends the Week 1 Groq order-status tool caller into a support
ticket triage workflow. It reads a local ticket dataset, lets the model decide
which Python tools to call, returns their results to the model, and drafts a
short response grounded in those results.

## What this demonstrates

- A local tool registry for order lookup, category classification, refund
  eligibility, and human escalation.
- Multiple model/tool rounds, including parallel calls when tools are
  independent.
- A Python-enforced five-round cap with a warning and safe escalation reply.
- A structured trace for every ticket: category, round-by-round tool arguments
  and results, final reply, duration, and cached prompt tokens when reported by
  Groq.
- A 12-ticket dataset covering shipping, refunds, billing, defects, an unknown
  order, and a ticket with missing order details.

The fixed system prompt and tool schemas are reused for every ticket. Ticket
data is passed in the user message. The agent must use tool results as the
source of order facts. Refund eligibility means a refund may be requested; it
does not mean one was processed.

## Tools and policy

| Tool | Purpose |
| --- | --- |
| `lookup_order_status(order_id)` | Return local status, carrier, ETA, and payment-capture state, or `not_found`. |
| `classify_ticket_category(text)` | Apply deterministic keyword rules for `billing`, `shipping`, `bug`, or `other`. |
| `check_refund_eligibility(order_id)` | Return eligibility, reason, and next step under the local policy. |
| `escalate_to_human(reason)` | Mark an unresolved case for human review. |

Refund policy: delivered orders may request a refund; cancelled orders are
eligible only if payment was captured; processing orders may be cancelled;
shipped and out-for-delivery orders are not yet eligible; unknown orders cannot
be assessed.

## Setup and run

The project uses the existing Groq SDK and `python-dotenv`; no agent framework
or additional dependency is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Groq API key to `.env`, then run all sample tickets:

```bash
python agent.py
```

The default model is `openai/gpt-oss-20b`. Set `TICKETPILOT_MODEL` to select
another Groq-supported model. Keep `.env` private; never paste or commit the API
key.

## Example output shape

The actual wording and number of tool rounds depend on the model response:

```text
[T-004] Refund for my headphones
Category: billing
Round 1:
  -> classify_ticket_category({"text": "..."})
  <- {"category": "billing"}
  -> lookup_order_status({"order_id": "C789"})
  <- {"order_id": "C789", "status": "delivered", ...}
Round 2:
  -> check_refund_eligibility({"order_id": "C789"})
  <- {"eligible": true, ...}
Final reply:
...
Rounds used: 2 / 5
Tools called: 3
Latency: <measured at runtime>
Cached prompt tokens: <reported by Groq, or 0>
```

## Manual review and correction

Reviewing the overlapping signals in T-010 (`wrong item` and `package`) showed
why first-match keyword ordering matters: if `package` is checked first, this
product-defect report can be mislabeled as shipping. The classifier now checks
product-defect terms before shipping terms, so T-010 is categorized as `bug`.
The offline test suite verifies that case. It also checks the billing phrases
“charged twice” and “duplicate charge”.

## Tests

The unit tests use a fake Groq client, so they need no API key and do not make
network requests:

```bash
python -m unittest -v
python -m py_compile agent.py test_agent.py
```

They cover all 12 tickets with simulated model responses, category and refund
rules, multi-round and parallel tool calls, malformed JSON, unknown tool names,
and the five-round cutoff. A live all-ticket run is performed by `python
agent.py` after configuring `GROQ_API_KEY`; live model results and cached-token
counts should be recorded from that run rather than inferred from the offline
tests.
