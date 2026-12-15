#!/usr/bin/env python3
"""List policy documents and the sections/chunks parsed from each one."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from policy_store import parse_policy_document

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PolicyInventory:
    document_id: str
    filename: str
    version: str
    effective_date: str
    section_count: int
    chunk_count: int


def inventory_policies(policy_dir: Path) -> list[PolicyInventory]:
    """Parse policy files and summarize their metadata and retrieval chunks."""
    if not policy_dir.is_dir():
        raise ValueError(f"Policy directory does not exist: {policy_dir}")

    policy_paths = sorted(policy_dir.glob("*.txt"))
    if not policy_paths:
        raise ValueError(f"No .txt policy documents found in {policy_dir}")

    inventory = []
    seen_document_ids: set[str] = set()
    for path in policy_paths:
        chunks = parse_policy_document(path)
        document_id = chunks[0].document_id
        if document_id in seen_document_ids:
            raise ValueError(
                f"Policy corpus contains duplicate document ID: {document_id}"
            )
        seen_document_ids.add(document_id)
        inventory.append(
            PolicyInventory(
                document_id=document_id,
                filename=path.name,
                version=chunks[0].version,
                effective_date=chunks[0].effective_date,
                section_count=len(
                    {chunk.chunk_id.rsplit(":", 1)[0] for chunk in chunks}
                ),
                chunk_count=len(chunks),
            )
        )
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=PROJECT_DIR / "policies",
        help="directory containing policy .txt files (default: ./policies)",
    )
    args = parser.parse_args()

    try:
        policies = inventory_policies(args.policy_dir)
    except ValueError as error:
        parser.error(str(error))

    print("POLICY ID          VERSION  EFFECTIVE DATE  SECTIONS  CHUNKS  FILE")
    for policy in policies:
        print(
            f"{policy.document_id:<18} {policy.version:<8} "
            f"{policy.effective_date:<15} {policy.section_count:<9} "
            f"{policy.chunk_count:<7} {policy.filename}"
        )
    print(f"\n{len(policies)} policy documents")


if __name__ == "__main__":
    main()
