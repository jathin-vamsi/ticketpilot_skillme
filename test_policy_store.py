import tempfile
import unittest
from pathlib import Path

from policy_store import PolicyStore, cosine_similarity, parse_policy_document


class FakeEncoder:
    model_name = "fake-semantic-v1"

    def __init__(self) -> None:
        self.document_batches: list[list[str]] = []
        self.query_count = 0

    @staticmethod
    def vector(text: str) -> list[float]:
        normalized = text.casefold()
        if "refund_policy" in normalized:
            return [1, 0, 0, 0, 0, 0]
        if "shipping_policy" in normalized:
            return [0, 1, 0, 0, 0, 0]
        if "billing_policy" in normalized:
            return [0, 0, 1, 0, 0, 0]
        if "pricing_policy" in normalized:
            return [0, 0, 0, 1, 0, 0]
        if "returns_policy" in normalized:
            return [0, 0, 0, 0, 1, 0]
        if "escalation_policy" in normalized:
            return [0, 0, 0, 0, 0, 1]
        if "price match" in normalized or "price-match" in normalized:
            return [0, 0, 0, 1, 0, 0]
        if "refund" in normalized or "cancel" in normalized:
            return [1, 0, 0, 0, 0, 0]
        if "return" in normalized:
            return [0, 0, 0, 0, 1, 0]
        if any(term in normalized for term in ("shipping", "delivery", "tracking")):
            return [0, 1, 0, 0, 0, 0]
        if any(term in normalized for term in ("billing", "charge", "invoice")):
            return [0, 0, 1, 0, 0, 0]
        if "escalat" in normalized or "support" in normalized:
            return [0, 0, 0, 0, 0, 1]
        return [0, 0, 0, 0, 0, 1]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return [self.vector(text) for text in texts]

    def encode_query(self, text: str) -> list[float]:
        self.query_count += 1
        return self.vector(text)


class OtherFakeEncoder(FakeEncoder):
    model_name = "fake-semantic-v2"


def write_policy(
    directory: Path,
    filename: str,
    policy_id: str,
    sections: list[tuple[str, str, str]],
) -> Path:
    lines = [
        f"POLICY_ID: {policy_id}",
        "VERSION: 1.0",
        "EFFECTIVE_DATE: 2026-12-01",
        "",
    ]
    for section_id, title, content in sections:
        lines.extend([f"## {section_id} | {title}", content, ""])
    path = directory / filename
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class PolicyStoreTests(unittest.TestCase):
    def test_project_policy_documents_parse_with_stable_citations(self) -> None:
        policy_dir = Path(__file__).with_name("policies")
        chunks = [
            chunk
            for path in sorted(policy_dir.glob("*.txt"))
            for chunk in parse_policy_document(path)
        ]

        self.assertEqual(len(list(policy_dir.glob("*.txt"))), 5)
        self.assertIn("refund_policy:delivered-orders:01", {
            chunk.chunk_id for chunk in chunks
        })
        self.assertTrue(all(chunk.version == "1.0" for chunk in chunks))

    def test_cache_reuses_unchanged_embeddings_on_second_load(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            policies = root / "policies"
            policies.mkdir()
            write_policy(
                policies,
                "refund_policy.txt",
                "refund_policy",
                [
                    ("delivered-orders", "Delivered orders", "Refunds may be requested."),
                    ("processing-orders", "Processing orders", "Cancellation may be requested."),
                ],
            )
            first_encoder = FakeEncoder()
            first_store = PolicyStore(
                policies, root / "cache.json", encoder=first_encoder
            )

            second_encoder = FakeEncoder()
            second_store = PolicyStore(
                policies, root / "cache.json", encoder=second_encoder
            )

            self.assertEqual(first_store.cache_stats["embedded_chunks"], 2)
            self.assertEqual(second_store.cache_stats["reused_chunks"], 2)
            self.assertEqual(second_store.cache_stats["embedded_chunks"], 0)
            self.assertEqual(second_encoder.document_batches, [])

    def test_editing_one_section_reembeds_only_that_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            policies = root / "policies"
            policies.mkdir()
            path = write_policy(
                policies,
                "refund_policy.txt",
                "refund_policy",
                [
                    ("delivered-orders", "Delivered orders", "Refunds may be requested."),
                    ("processing-orders", "Processing orders", "Cancellation may be requested."),
                ],
            )
            cache_path = root / "cache.json"
            PolicyStore(policies, cache_path, encoder=FakeEncoder())
            text = path.read_text(encoding="utf-8")
            path.write_text(
                text.replace(
                    "Cancellation may be requested.",
                    "Cancellation must be confirmed by support.",
                ),
                encoding="utf-8",
            )

            changed_encoder = FakeEncoder()
            changed_store = PolicyStore(
                policies, cache_path, encoder=changed_encoder
            )

            self.assertEqual(changed_store.cache_stats["embedded_chunks"], 1)
            self.assertEqual(changed_store.cache_stats["reused_chunks"], 1)
            self.assertEqual(len(changed_encoder.document_batches[0]), 1)

    def test_changing_embedding_model_rebuilds_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            policies = root / "policies"
            policies.mkdir()
            write_policy(
                policies,
                "refund_policy.txt",
                "refund_policy",
                [("refunds", "Refunds", "Refund rules apply.")],
            )
            cache_path = root / "cache.json"
            PolicyStore(policies, cache_path, encoder=FakeEncoder())

            new_encoder = OtherFakeEncoder()
            store = PolicyStore(policies, cache_path, encoder=new_encoder)

            self.assertEqual(store.cache_stats["embedded_chunks"], 1)
            self.assertEqual(store.cache_stats["reused_chunks"], 0)
            self.assertEqual(len(new_encoder.document_batches[0]), 1)

    def test_deleted_policy_chunks_are_removed_from_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            policies = root / "policies"
            policies.mkdir()
            write_policy(
                policies,
                "refund_policy.txt",
                "refund_policy",
                [("refunds", "Refunds", "Refund rules apply.")],
            )
            deleted = write_policy(
                policies,
                "shipping_policy.txt",
                "shipping_policy",
                [("shipping", "Shipping", "Shipping rules apply.")],
            )
            cache_path = root / "cache.json"
            PolicyStore(policies, cache_path, encoder=FakeEncoder())
            deleted.unlink()

            store = PolicyStore(policies, cache_path, encoder=FakeEncoder())

            self.assertEqual(store.cache_stats["removed_chunks"], 1)
            self.assertEqual(len(store.chunks), 1)

    def test_new_policy_file_is_discovered_without_code_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            policies = root / "policies"
            policies.mkdir()
            write_policy(
                policies,
                "refund_policy.txt",
                "refund_policy",
                [("refunds", "Refunds", "Refund rules apply.")],
            )
            encoder = FakeEncoder()
            store = PolicyStore(policies, root / "cache.json", encoder=encoder)
            write_policy(
                policies,
                "pricing_policy.txt",
                "pricing_policy",
                [("price-matching", "Price matching", "Price match is not covered.")],
            )

            result = store.search_policy_docs(
                "price match", policy_types=["pricing_policy"]
            )

            self.assertEqual(
                result["results"][0]["chunk_id"],
                "pricing_policy:price-matching:01",
            )
            self.assertEqual(store.cache_stats["embedded_chunks"], 1)

    def test_semantic_queries_retrieve_expected_domains_and_unknown_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = PolicyStore(
                Path(__file__).with_name("policies"),
                Path(temporary_directory) / "cache.json",
                encoder=FakeEncoder(),
            )
            refund = store.search_policy_docs("refund for a delivered order")
            shipping = store.search_policy_docs("shipping delivery tracking")
            unknown = store.search_policy_docs("price match")

        self.assertTrue(refund["results"][0]["chunk_id"].startswith("refund_policy:"))
        self.assertTrue(shipping["results"][0]["chunk_id"].startswith("shipping_policy:"))
        self.assertTrue(unknown["no_relevant_policy"])

    def test_policy_type_filter_accepts_short_and_full_document_ids(self) -> None:
        policy_dir = Path(__file__).with_name("policies")
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = PolicyStore(
                policy_dir,
                Path(temporary_directory) / "cache.json",
                encoder=FakeEncoder(),
            )
            short_name = store.search_policy_docs(
                "shipping delivery tracking",
                policy_types=["shipping"],
            )
            full_id = store.search_policy_docs(
                "shipping delivery tracking",
                policy_types=["shipping_policy"],
            )

        self.assertTrue(short_name["results"])
        self.assertTrue(full_id["results"])
        self.assertTrue(
            all(
                result["document_id"] == "shipping_policy"
                for result in short_name["results"]
            )
        )
        self.assertEqual(
            [result["chunk_id"] for result in short_name["results"]],
            [result["chunk_id"] for result in full_id["results"]],
        )

    def test_cosine_similarity_requires_matching_vector_dimensions(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
