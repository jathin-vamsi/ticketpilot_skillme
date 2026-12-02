import json
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace

import agent
import httpx
from groq import BadRequestError


def tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def response(message: SimpleNamespace, cached_tokens: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens)
        ),
    )


def assistant_with_tools(*calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(content=None, tool_calls=list(calls))


def final_response(reply: str, policy_sources: list[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        content=json.dumps(
            {"reply": reply, "policy_sources": policy_sources or []}
        ),
        tool_calls=[],
    )


class FakePolicyStore:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search_policy_docs(
        self,
        query: str,
        top_k: int = 3,
        policy_types: list[str] | None = None,
    ) -> dict[str, object]:
        self.queries.append(query)
        normalized = query.casefold()
        if "price match" in normalized:
            results: list[dict[str, str]] = []
        elif "return" in normalized:
            results = [
                {
                    "chunk_id": "returns_policy:return-window:01",
                    "document": "returns_policy.txt",
                    "content": "Returns may be requested within 30 days.",
                }
            ]
        elif any(term in normalized for term in ("damaged", "defective", "wrong item")):
            results = [
                {
                    "chunk_id": "returns_policy:damaged-or-incorrect:01",
                    "document": "returns_policy.txt",
                    "content": "Damaged or incorrect items are reviewed by support.",
                }
            ]
        elif "charge" in normalized or "billing" in normalized:
            results = [
                {
                    "chunk_id": "billing_policy:duplicate-charge:01",
                    "document": "billing_policy.txt",
                    "content": "Suspected duplicates are reviewed by billing support.",
                }
            ]
        elif "invoice" in normalized or "receipt" in normalized:
            results = [
                {
                    "chunk_id": "billing_policy:invoices-and-receipts:01",
                    "document": "billing_policy.txt",
                    "content": "Invoice requests must be referred to support.",
                }
            ]
        elif "ship" in normalized or "delivery" in normalized:
            results = [
                {
                    "chunk_id": "shipping_policy:delayed-shipments:01",
                    "document": "shipping_policy.txt",
                    "content": "Late shipments should be referred to support.",
                }
            ]
        else:
            results = [
                {
                    "chunk_id": "refund_policy:delivered-orders:01",
                    "document": "refund_policy.txt",
                    "content": "Delivered orders may be eligible for a refund request.",
                }
            ]
        return {
            "query": query,
            "results": results[:top_k],
            "no_relevant_policy": not results,
        }


class FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.requests.append(kwargs)
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def tool_argument_parse_error() -> BadRequestError:
    return BadRequestError(
        "Bad request",
        response=httpx.Response(
            400,
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={
            "error": {
                "code": "tool_use_failed",
                "message": "Failed to parse tool call arguments as JSON",
            }
        },
    )


class AgentTests(unittest.TestCase):
    def test_dataset_has_fourteen_valid_tickets(self) -> None:
        tickets = agent.load_tickets()
        self.assertEqual(len(tickets), 14)
        self.assertTrue(all("body" in ticket for ticket in tickets))

    def test_dataset_loader_reports_missing_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "Could not load tickets"):
            agent.load_tickets(Path(__file__).with_name("missing-tickets.json"))

    def test_all_tickets_get_category_and_reply_offline(self) -> None:
        tickets = agent.load_tickets()
        responses = []
        policy_store = FakePolicyStore()
        requests_expected = 0
        for ticket in tickets:
            text = f"Subject: {ticket['subject']}\nBody: {ticket['body']}"
            if agent.policy_required_for(text):
                responses.append(
                    response(
                        assistant_with_tools(
                            tool_call(
                                f"{ticket['id']}-policy",
                                "search_policy_docs",
                                json.dumps({"query": text}),
                            )
                        )
                    )
                )
                requests_expected += 1
            responses.extend(
                [
                    response(
                        assistant_with_tools(
                            tool_call(
                                f"{ticket['id']}-category",
                                "classify_ticket_category",
                                json.dumps({"text": text}),
                            )
                        )
                    ),
                ]
            )
            requests_expected += 1
            sources = []
            if agent.policy_required_for(text) and "price match" not in text.casefold():
                result = policy_store.search_policy_docs(text)["results"][0]
                sources = [result["chunk_id"]]
            responses.append(
                response(
                    final_response(
                        "I could not confirm the requested policy from available documents."
                        if "price match" in text.casefold()
                        else "Thanks for contacting support. We are reviewing your request.",
                        sources,
                    )
                )
            )
            requests_expected += 1
        client = FakeClient(responses)

        outcomes = [
            agent.run_ticket(client, ticket, policy_store=policy_store)
            for ticket in tickets
        ]

        self.assertEqual(len(outcomes), 14)
        self.assertTrue(all(outcome.category_from_tool for outcome in outcomes))
        self.assertTrue(all(outcome.reply for outcome in outcomes))
        self.assertEqual(len(client.requests), requests_expected)
        policy_outcomes = [
            outcome for outcome in outcomes
            if agent.policy_required_for(
                f"{next(ticket for ticket in tickets if ticket['id'] == outcome.ticket_id)['subject']} "
                f"{next(ticket for ticket in tickets if ticket['id'] == outcome.ticket_id)['body']}"
            )
        ]
        self.assertGreaterEqual(
            sum(
                any(call.name == "search_policy_docs" for call in outcome.tool_calls)
                for outcome in policy_outcomes
            ),
            3,
        )
        unknown_policy = outcomes[-1]
        self.assertTrue(unknown_policy.escalated)
        self.assertIn("could not confirm", unknown_policy.reply)

    def test_classifier_handles_keyword_overlap_and_billing_correction(self) -> None:
        self.assertEqual(
            agent.classify_ticket_category(
                "The package contained the wrong item and was defective."
            )["category"],
            "bug",
        )
        self.assertEqual(
            agent.classify_ticket_category(
                "My card was charged twice; this is a duplicate charge."
            )["category"],
            "billing",
        )
        self.assertEqual(
            agent.classify_ticket_category("The delivery package is late.")[
                "category"
            ],
            "shipping",
        )
        self.assertEqual(
            agent.classify_ticket_category("Can you tell me your opening hours?")[
                "category"
            ],
            "other",
        )

    def test_refund_rules_cover_statuses_and_unknown_orders(self) -> None:
        self.assertEqual(agent.check_refund_eligibility("C789")["status"], "delivered")
        self.assertTrue(
            agent.check_refund_eligibility("C789")["payment_captured"]
        )
        self.assertEqual(
            agent.check_refund_eligibility("A123")["status"], "shipped"
        )
        self.assertEqual(
            agent.check_refund_eligibility("Z999")["policy_decision"],
            "not_assessed",
        )
        self.assertNotIn("eligible", agent.check_refund_eligibility("C789"))

    def test_loop_runs_multiple_rounds_and_parallel_tools(self) -> None:
        ticket = agent.load_tickets()[3]
        policy_store = FakePolicyStore()
        client = FakeClient(
            [
                response(
                    assistant_with_tools(
                        tool_call(
                            "call-policy",
                            "search_policy_docs",
                            json.dumps({"query": "refund for delivered order"}),
                        ),
                    ),
                    cached_tokens=12,
                ),
                response(
                    assistant_with_tools(
                        tool_call(
                            "call-category",
                            "classify_ticket_category",
                            json.dumps({"text": "Refund for headphones"}),
                        ),
                        tool_call(
                            "call-order",
                            "lookup_order_status",
                            json.dumps({"order_id": "C789"}),
                        ),
                        tool_call(
                            "call-refund-facts",
                            "check_refund_eligibility",
                            json.dumps({"order_id": "C789"}),
                        )
                    )
                ),
                response(
                    final_response(
                        "Order C789 was delivered. The policy permits a refund request.",
                        ["refund_policy:delivered-orders:01"],
                    )
                ),
            ]
        )

        outcome = agent.run_ticket(client, ticket, policy_store=policy_store)

        self.assertEqual(outcome.rounds_used, 3)
        self.assertEqual(outcome.category, "billing")
        self.assertTrue(outcome.category_from_tool)
        self.assertEqual(len(outcome.tool_calls), 4)
        self.assertEqual(outcome.cached_prompt_tokens, 12)
        self.assertTrue(
            all(request["parallel_tool_calls"] for request in client.requests)
        )
        self.assertEqual(client.requests[0]["tool_choice"], "auto")
        self.assertEqual(
            outcome.policy_sources,
            ["refund_policy:delivered-orders:01"],
        )
        self.assertEqual(client.requests[1]["messages"][-1]["role"], "tool")

    def test_policy_gate_allows_category_tool_then_retrieves_before_final(self) -> None:
        ticket = agent.load_tickets()[1]
        client = FakeClient(
            [
                response(
                    assistant_with_tools(
                        tool_call(
                            "category-first",
                            "classify_ticket_category",
                            json.dumps(
                                {
                                    "text": (
                                        f"{ticket['subject']} {ticket['body']}"
                                    )
                                }
                            ),
                        )
                    )
                ),
                response(
                    final_response(
                        "The policy says support should review the delay.",
                        ["shipping_policy:delayed-shipments:01"],
                    )
                ),
                response(
                    final_response(
                        "The shipment is delayed. Support can review the carrier status.",
                        ["shipping_policy:delayed-shipments:01"],
                    )
                ),
            ]
        )

        outcome = agent.run_ticket(
            client, ticket, policy_store=FakePolicyStore()
        )

        self.assertEqual([request["tool_choice"] for request in client.requests], [
            "auto",
            "auto",
            "auto",
        ])
        self.assertEqual(
            [call.name for call in outcome.tool_calls],
            ["classify_ticket_category", "search_policy_docs"],
        )
        self.assertEqual(outcome.policy_sources, [
            "shipping_policy:delayed-shipments:01"
        ])
        self.assertEqual(outcome.rounds_used, 3)

    def test_malformed_and_unknown_tool_calls_do_not_crash(self) -> None:
        ticket = agent.load_tickets()[0]
        client = FakeClient(
            [
                response(
                    assistant_with_tools(
                        tool_call("bad-json", "lookup_order_status", "{"),
                        tool_call("unknown", "not_a_tool", "{}"),
                    )
                ),
                response(
                    SimpleNamespace(content="Please contact support.", tool_calls=[])
                ),
            ]
        )

        outcome = agent.run_ticket(
            client, ticket, policy_store=FakePolicyStore()
        )

        self.assertEqual(len(outcome.tool_calls), 2)
        self.assertIn("valid JSON", outcome.tool_calls[0].result["error"])
        self.assertIn("Unknown tool", outcome.tool_calls[1].result["error"])
        self.assertEqual(outcome.rounds_used, 2)

    def test_invalid_groq_tool_arguments_retry_sequentially(self) -> None:
        ticket = agent.load_tickets()[0]
        client = FakeClient(
            [
                tool_argument_parse_error(),
                response(
                    assistant_with_tools(
                        tool_call(
                            "category",
                            "classify_ticket_category",
                            json.dumps({"text": ticket["body"]}),
                        )
                    )
                ),
                response(final_response("Your package is being checked.")),
            ]
        )

        with self.assertLogs(agent.LOGGER, level=logging.WARNING):
            outcome = agent.run_ticket(
                client, ticket, policy_store=FakePolicyStore()
            )

        self.assertEqual(len(client.requests), 3)
        self.assertTrue(client.requests[0]["parallel_tool_calls"])
        self.assertFalse(client.requests[1]["parallel_tool_calls"])
        self.assertTrue(client.requests[2]["parallel_tool_calls"])
        self.assertEqual(outcome.rounds_used, 2)
        self.assertTrue(outcome.category_from_tool)
        self.assertEqual(outcome.reply, "Your package is being checked.")

    def test_repeated_groq_tool_parse_error_escalates_ticket(self) -> None:
        ticket = agent.load_tickets()[0]
        client = FakeClient([tool_argument_parse_error(), tool_argument_parse_error()])

        with self.assertLogs(agent.LOGGER, level=logging.ERROR):
            outcome = agent.run_ticket(
                client, ticket, policy_store=FakePolicyStore()
            )

        self.assertEqual(len(client.requests), 2)
        self.assertEqual(outcome.rounds_used, 1)
        self.assertTrue(outcome.escalated)
        self.assertIn("escalating", outcome.reply)

    def test_invalid_tool_argument_types_are_returned_as_tool_errors(self) -> None:
        ticket = agent.load_tickets()[0]
        client = FakeClient(
            [
                response(
                    assistant_with_tools(
                        tool_call(
                            "wrong-type",
                            "lookup_order_status",
                            json.dumps({"order_id": None}),
                        )
                    )
                ),
                response(
                    SimpleNamespace(content="Please confirm the order ID.", tool_calls=[])
                ),
            ]
        )

        outcome = agent.run_ticket(
            client, ticket, policy_store=FakePolicyStore()
        )

        self.assertIn("must be a string", outcome.tool_calls[0].result["error"])
        self.assertEqual(outcome.rounds_used, 2)

    def test_tool_call_cap_escalates_after_five_rounds(self) -> None:
        ticket = agent.load_tickets()[-1]
        repeated_tool_response = response(
            assistant_with_tools(
                tool_call(
                    "repeat",
                    "classify_ticket_category",
                    json.dumps({"text": ticket["body"]}),
                )
            )
        )
        client = FakeClient(
            [repeated_tool_response for _ in range(agent.MAX_TOOL_ROUNDS)]
        )

        with self.assertLogs(agent.LOGGER, level=logging.WARNING) as captured:
            outcome = agent.run_ticket(
                client, ticket, policy_store=FakePolicyStore()
            )

        self.assertEqual(outcome.rounds_used, agent.MAX_TOOL_ROUNDS)
        self.assertEqual(len(client.requests), agent.MAX_TOOL_ROUNDS)
        self.assertTrue(outcome.escalated)
        self.assertIn("tool-call limit reached", captured.output[0])

    def test_unretrieved_citation_is_rejected(self) -> None:
        ticket = agent.load_tickets()[3]
        client = FakeClient(
            [
                response(
                    assistant_with_tools(
                        tool_call(
                            "policy",
                            "search_policy_docs",
                            json.dumps({"query": "refund"}),
                        )
                    )
                ),
                response(
                    assistant_with_tools(
                        tool_call(
                            "category",
                            "classify_ticket_category",
                            json.dumps({"text": "refund"}),
                        )
                    )
                ),
                response(
                    final_response(
                        "Your refund is approved.",
                        ["refund_policy:unretrieved:01"],
                    )
                ),
            ]
        )

        outcome = agent.run_ticket(
            client, ticket, policy_store=FakePolicyStore()
        )

        self.assertTrue(outcome.escalated)
        self.assertEqual(outcome.policy_sources, [])
        self.assertIn("could not confirm", outcome.reply)


if __name__ == "__main__":
    unittest.main()
