import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from inspect_policies import inventory_policies, main


def write_policy(
    directory: Path,
    filename: str,
    policy_id: str,
    sections: list[tuple[str, str, str]],
) -> None:
    lines = [
        f"POLICY_ID: {policy_id}",
        "VERSION: 2.1",
        "EFFECTIVE_DATE: 2026-12-01",
        "",
    ]
    for section_id, title, content in sections:
        lines.extend([f"## {section_id} | {title}", content, ""])
    (directory / filename).write_text("\n".join(lines), encoding="utf-8")


class PolicyInventoryTests(unittest.TestCase):
    def test_inventory_summarizes_each_file_and_its_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            policy_dir = Path(temporary_directory)
            write_policy(
                policy_dir,
                "z_shipping.txt",
                "shipping_policy",
                [
                    ("delays", "Delays", "Contact support."),
                    ("tracking", "Tracking", "Check status."),
                ],
            )
            write_policy(
                policy_dir,
                "a_refunds.txt",
                "refund_policy",
                [("refunds", "Refunds", "Refunds require review.")],
            )

            inventory = inventory_policies(policy_dir)

        self.assertEqual(
            [policy.filename for policy in inventory],
            ["a_refunds.txt", "z_shipping.txt"],
        )
        self.assertEqual(
            inventory[0].document_id,
            "refund_policy",
        )
        self.assertEqual(inventory[0].version, "2.1")
        self.assertEqual(inventory[0].effective_date, "2026-12-01")
        self.assertEqual(inventory[0].section_count, 1)
        self.assertEqual(inventory[0].chunk_count, 1)
        self.assertEqual(inventory[1].section_count, 2)
        self.assertEqual(inventory[1].chunk_count, 2)

    def test_command_lists_project_policies_without_retrieval(self) -> None:
        output = io.StringIO()
        with patch("sys.argv", ["inspect_policies.py"]), redirect_stdout(output):
            main()

        report = output.getvalue()
        self.assertIn("5 policy documents", report)
        for policy_id in (
            "billing_policy",
            "escalation_policy",
            "refund_policy",
            "returns_policy",
            "shipping_policy",
        ):
            self.assertIn(policy_id, report)

    def test_inventory_rejects_missing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing"

            with self.assertRaisesRegex(ValueError, "Policy directory does not exist"):
                inventory_policies(missing)

    def test_inventory_rejects_directory_without_policy_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "No .txt policy documents found"):
                inventory_policies(Path(temporary_directory))


if __name__ == "__main__":
    unittest.main()
