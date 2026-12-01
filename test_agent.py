import json
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace

import agent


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


class FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.requests.append(kwargs)
        return next(self.responses)


class AgentTests(unittest.TestCase):
    def test_dataset_has_twelve_valid_tickets(self) -> None:
        tickets = agent.load_tickets()
        self.assertEqual(len(tickets), 12)
        self.assertTrue(all("body" in ticket for ticket in tickets))

    def test_dataset_loader_reports_missing_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "Could not load tickets"):
            agent.load_tickets(Path(__file__).with_name("missing-tickets.json"))

    def test_all_tickets_get_category_and_reply_offline(self) -> None:
        tickets = agent.load_tickets()
        responses = []
        for ticket in tickets:
            text = f"Subject: {ticket['subject']}\nBody: {ticket['body']}"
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
                    response(
                        SimpleNamespace(
                            content="Thanks for contacting support. We are reviewing your request.",
                            tool_calls=[],
                        )
                    ),
                ]
            )
        client = FakeClient(responses)

        outcomes = [agent.run_ticket(client, ticket) for ticket in tickets]

        self.assertEqual(len(outcomes), 12)
        self.assertTrue(all(outcome.category_from_tool for outcome in outcomes))
        self.assertTrue(all(outcome.reply for outcome in outcomes))
        self.assertEqual(len(client.requests), 24)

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
        self.assertTrue(agent.check_refund_eligibility("C789")["eligible"])
        self.assertTrue(agent.check_refund_eligibility("B456")["eligible"])
        self.assertTrue(agent.check_refund_eligibility("E345")["eligible"])
        self.assertFalse(agent.check_refund_eligibility("A123")["eligible"])
        self.assertFalse(agent.check_refund_eligibility("D012")["eligible"])
        self.assertIsNone(agent.check_refund_eligibility("Z999")["eligible"])

    def test_loop_runs_multiple_rounds_and_parallel_tools(self) -> None:
        ticket = agent.load_tickets()[3]
        client = FakeClient(
            [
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
                    ),
                    cached_tokens=12,
                ),
                response(
                    assistant_with_tools(
                        tool_call(
                            "call-refund",
                            "check_refund_eligibility",
                            json.dumps({"order_id": "C789"}),
                        )
                    )
                ),
                response(
                    SimpleNamespace(
                        content=(
                            "Order C789 was delivered and is eligible for a refund request."
                        ),
                        tool_calls=None,
                    )
                ),
            ]
        )

        outcome = agent.run_ticket(client, ticket)

        self.assertEqual(outcome.rounds_used, 3)
        self.assertEqual(outcome.category, "billing")
        self.assertTrue(outcome.category_from_tool)
        self.assertEqual(len(outcome.tool_calls), 3)
        self.assertEqual(outcome.cached_prompt_tokens, 12)
        self.assertTrue(
            all(request["parallel_tool_calls"] for request in client.requests)
        )
        self.assertEqual(client.requests[1]["messages"][-1]["role"], "tool")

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

        outcome = agent.run_ticket(client, ticket)

        self.assertEqual(len(outcome.tool_calls), 2)
        self.assertIn("valid JSON", outcome.tool_calls[0].result["error"])
        self.assertIn("Unknown tool", outcome.tool_calls[1].result["error"])
        self.assertEqual(outcome.rounds_used, 2)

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

        outcome = agent.run_ticket(client, ticket)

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
            outcome = agent.run_ticket(client, ticket)

        self.assertEqual(outcome.rounds_used, agent.MAX_TOOL_ROUNDS)
        self.assertEqual(len(client.requests), agent.MAX_TOOL_ROUNDS)
        self.assertTrue(outcome.escalated)
        self.assertIn("tool-call limit reached", captured.output[0])


if __name__ == "__main__":
    unittest.main()
