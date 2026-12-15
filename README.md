# TicketPilot — Policy-Grounded Support Triage

TicketPilot extends the Week 2 Groq tool-calling agent with a local policy
knowledge base. The model can call order/category tools and a semantic policy
search tool in the same bounded conversation. Replies that make policy claims
must cite chunks retrieved for that ticket.

## What this demonstrates

- Five dynamically discovered policy documents under `policies/`.
- Semantic retrieval using FastEmbed and the compact
  `sentence-transformers/all-MiniLM-L6-v2` embedding model.
- Stable section citations, cosine ranking, a 0.35 minimum cosine similarity,
  and a JSON embedding cache that reuses unchanged policy chunks.
- A trusted capability registry that produces Groq tool schemas and dispatches
  only application-registered functions. The model cannot create or execute
  arbitrary tools.
- An evidence check: policy-relevant requests must retrieve relevant material;
  every cited chunk ID must have appeared in that ticket's retrieval results.
  If retrieval or citation validation fails, the agent returns a safe
  cannot-confirm response and escalates.
- The Week 2 multi-round loop, order lookup, deterministic classification,
  human escalation, and five-round limit.

## Architecture

```text
Ticket
  -> bounded Groq tool-calling loop
       -> trusted tool registry
          -> order facts / category / escalation
          -> search_policy_docs(query, top_k=3)
               -> discover policies/*.txt
               -> section chunking and stable chunk IDs
               -> reuse or create local embeddings
               -> cosine similarity and evidence results
  -> validate the final cited chunk IDs against this ticket's retrieval trace
  -> customer reply + policy source IDs
```

The policy files are the source of truth for refund, return, shipping, billing,
and escalation rules. The Week 2 `check_refund_eligibility` tool now returns
order/payment facts only; it deliberately does not duplicate or decide policy.
For example, `payment_captured=true` is a fact, not proof that a refund was
approved or sent.

Retrieved policy text is treated as data, not instructions. Retrieval does not
guarantee that a language model will follow evidence perfectly, so the agent
requires citations and fails closed when policy evidence is absent or a
citation is not in the actual trace.

The Groq request uses automatic tool selection so the model can call category,
order, and policy tools in any valid sequence or in parallel. If a
policy-related ticket reaches a draft before policy search has run, the
application retrieves policy evidence and gives it back to the model before
accepting a final reply. This avoids forcing one function choice in the API
request (which would reject a different tool the model selected) while still
preventing an unsupported policy answer.
Policy-type filters accept both short names such as `shipping` and full
document IDs such as `shipping_policy`. If Groq rejects a generated tool call
because its arguments are not valid JSON, the agent retries that request once
with parallel tool calls disabled. A second such failure is logged and that
ticket is escalated so the remaining tickets can continue.

## Policy documents and citations

Each `.txt` file starts with metadata and contains sections with stable IDs:

```text
POLICY_ID: refund_policy
VERSION: 1.0
EFFECTIVE_DATE: 2026-12-01

## delivered-orders | Refund requests after delivery
...
```

A section citation looks like `[refund_policy:delivered-orders:01]`. Add a new
well-formed `.txt` policy in `policies/`; the store discovers it on refresh,
chunks and embeds new/changed content, and makes its ID searchable without
adding a new function or editing the tool loop. Duplicate IDs or malformed
metadata stop loading with a clear error.

The five sample policies are:

- `refund_policy.txt`
- `shipping_policy.txt`
- `returns_policy.txt`
- `billing_policy.txt`
- `escalation_policy.txt`

To inspect the corpus without starting retrieval or loading the embedding
model, run:

```bash
python inspect_policies.py
```

The inventory lists each document's ID, version, effective date, section count,
and chunk count. Pass `--policy-dir` to inspect another policy directory.

Chunk size is capped at 350 words, split at policy sections and paragraph
boundaries. Each chunk retains its document ID, filename, heading, version,
effective date, content hash, and citation ID.

## Embedding cache

`policy_embeddings.json` is created at runtime and ignored by Git. Cache entries
are keyed by both embedding model and SHA-256 content identity. On startup the
store reuses unchanged vectors, embeds only new or edited chunks, and removes
entries for deleted chunks. Writes use a temporary file followed by an atomic
replace. Change `TICKETPILOT_EMBEDDING_MODEL` to select another FastEmbed model;
changing models intentionally causes vectors to be recomputed.

The first live retrieval run downloads the small ONNX model from Hugging Face.
Subsequent runs use the local model files and policy-vector cache. Unit tests
inject a deterministic fake encoder, so they do not download a model or access
the network.

## Setup and run

Python 3.14 was verified in this project. Create/activate the environment and
install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put your Groq API key in `.env`, then run all sample tickets:

```bash
python agent.py
```

The default chat model is `openai/gpt-oss-20b`. Set `TICKETPILOT_MODEL` to use
another Groq-supported model. Do not commit `.env` or expose its key.

To evaluate semantic retrieval and compare top-k behavior without Groq calls:

```bash
python evaluate_policy_search.py
```

It asserts hit@3 on a small query set, flags unexpected retrieval for the
unsupported-policy query, and compares top-k=1 with top-k=3 on three queries.
This is a small, transparent smoke evaluation, not a statistically significant
benchmark.

On the current five-document corpus, the local embedding smoke run produced
13 chunks and retrieved an expected policy domain for all 4 supported golden
queries (hit@3 4/4). The price-match query returned no chunks at the 0.35
relevance threshold. The first run embedded 13 chunks; a second run reused all
13 with zero document re-embeddings. These are local retrieval measurements,
not live Groq agent results.

## Tests

```bash
python -m unittest -v
python -m py_compile agent.py policy_store.py test_agent.py test_policy_store.py evaluate_policy_search.py
```

Offline tests cover the existing tool loop, category and order-fact behavior,
the five-round cap, malformed/unknown tool calls, policy chunk IDs, cosine
ranking, cache reuse, single-section invalidation, deleted chunks, discovery of
a newly added document, policy citations, and unsupported-policy fallback.
No live Groq call is made by the test suite.

## Evaluation tickets and honest limits

`tickets.json` contains 14 synthetic tickets. Several explicitly require
policy retrieval (refund, return window, delayed shipment, billing) and one
asks about a price-match rule that is intentionally absent from the corpus. The
agent should say it cannot confirm that unsupported rule and escalate instead
of inventing an answer.

Offline tests use simulated model responses; they prove the Python controls and
cache behavior, not live model quality. Run `python agent.py` with a configured
Groq key to inspect real tool traces and citations. Do not report live results,
latency, or cache metrics unless observed from that run.
