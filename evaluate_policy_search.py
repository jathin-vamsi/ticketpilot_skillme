from pathlib import Path

from policy_store import DEFAULT_MODEL, PolicyStore

GOLDEN_QUERIES = (
    (
        "Refund request for a delivered order",
        {"refund_policy"},
    ),
    (
        "What should support do about a delayed shipment with no tracking update?",
        {"shipping_policy"},
    ),
    (
        "Return window and product condition after delivery",
        {"returns_policy", "refund_policy"},
    ),
    (
        "How should a duplicate payment charge be handled?",
        {"billing_policy"},
    ),
    (
        "Does the company have a price-match guarantee?",
        set(),
    ),
)

TOP_K_COMPARISONS = (
    (
        "Refund eligibility while an order is in transit",
        {"refund_policy", "shipping_policy"},
    ),
    (
        "Return options for a damaged or incorrect item",
        {"returns_policy"},
    ),
    (
        "Delivery delay and tracking escalation",
        {"shipping_policy"},
    ),
)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    store = PolicyStore(
        policy_dir=project_dir / "policies",
        cache_path=project_dir / "policy_embeddings.json",
        model_name=DEFAULT_MODEL,
    )
    print(f"Embedding model: {store.model_name}")
    print(f"Initial cache state: {store.cache_stats}")

    hits = 0
    supported_queries = 0
    for query, expected_documents in GOLDEN_QUERIES:
        result = store.search_policy_docs(query, top_k=3)
        actual_documents = {
            entry["document_id"] for entry in result["results"]
        }
        if expected_documents:
            supported_queries += 1
            hit = bool(expected_documents & actual_documents)
            hits += int(hit)
            print(
                f"hit@3={hit} expected={sorted(expected_documents)} "
                f"actual={sorted(actual_documents)} query={query!r}"
            )
        else:
            unexpected = bool(result["results"])
            print(
                f"unsupported_query_has_results={unexpected} "
                f"actual={sorted(actual_documents)} query={query!r}"
            )
            if unexpected:
                raise SystemExit(
                    "Unsupported-policy query retrieved evidence above the "
                    "relevance threshold; review the corpus or threshold."
                )
    print(f"Supported-query hit@3: {hits}/{supported_queries}")
    if hits != supported_queries:
        raise SystemExit("A supported golden query missed its expected policy at top_k=3.")

    for query, expected_documents in TOP_K_COMPARISONS:
        top_one = store.search_policy_docs(query, top_k=1)["results"]
        top_three = store.search_policy_docs(query, top_k=3)["results"]
        hit_at_one = bool(
            top_one and top_one[0]["document_id"] in expected_documents
        )
        print(f"\nTop-k comparison: {query}")
        print(
            f"  hit@1={hit_at_one} top_k=1:",
            [entry["chunk_id"] for entry in top_one],
        )
        print("  top_k=3:", [entry["chunk_id"] for entry in top_three])
        if not hit_at_one:
            raise SystemExit(f"Top-1 retrieval missed expected policy for {query!r}.")


if __name__ == "__main__":
    main()
