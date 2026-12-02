import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

LOGGER = logging.getLogger("ticketpilot.policy_store")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CHUNK_WORDS = 350
CHUNK_OVERLAP_WORDS = 40
DEFAULT_MIN_SCORE = 0.35
_SECTION_PATTERN = re.compile(r"^## ([a-z0-9-]+) \| (.+)$")


def _normalize_policy_type(value: str) -> str:
    normalized = value.strip().casefold().replace("-", "_").replace(" ", "_")
    return normalized.removesuffix(".txt").removesuffix("_policy")


class EmbeddingEncoder(Protocol):
    model_name: str

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def encode_query(self, text: str) -> list[float]:
        ...


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    document_id: str
    filename: str
    heading: str
    version: str
    effective_date: str
    content: str
    content_hash: str

    @property
    def embedding_text(self) -> str:
        return f"{self.document_id} — {self.heading}\n{self.content}"


class FastEmbedEncoder:
    """Local ONNX sentence embeddings, loaded only when a cache miss needs them."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
    ) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise RuntimeError(
                "FastEmbed is required for policy search; install requirements.txt."
            ) from error

        self.model_name = model_name
        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
        )

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def encode_query(self, text: str) -> list[float]:
        return next(vector.tolist() for vector in self._model.query_embed(text))


def _normalize(vector: list[float]) -> list[float]:
    if not vector:
        raise ValueError("Embedding model returned an empty vector.")
    if any(not math.isfinite(value) for value in vector):
        raise ValueError("Embedding model returned a non-finite value.")
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0:
        raise ValueError("Embedding model returned a zero vector.")
    return [value / magnitude for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Cannot compare embeddings with different dimensions.")
    return sum(a * b for a, b in zip(left, right, strict=True))


def _split_long_paragraph(text: str, max_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]

    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        pieces.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - min(CHUNK_OVERLAP_WORDS, max_words // 4)
    return pieces


def _chunk_section(
    document_id: str,
    filename: str,
    version: str,
    effective_date: str,
    section_id: str,
    heading: str,
    body: str,
) -> list[PolicyChunk]:
    paragraphs = [part.strip() for part in body.split("\n\n") if part.strip()]
    if not paragraphs:
        raise ValueError(f"{filename} section {section_id!r} is empty.")

    content_pieces: list[str] = []
    current: list[str] = []
    current_words = 0
    for paragraph in paragraphs:
        split_paragraphs = _split_long_paragraph(paragraph, MAX_CHUNK_WORDS)
        for split_paragraph in split_paragraphs:
            word_count = len(split_paragraph.split())
            if current and current_words + word_count > MAX_CHUNK_WORDS:
                content_pieces.append("\n\n".join(current))
                current = []
                current_words = 0
            current.append(split_paragraph)
            current_words += word_count
    if current:
        content_pieces.append("\n\n".join(current))

    chunks: list[PolicyChunk] = []
    for index, content in enumerate(content_pieces, start=1):
        chunk_id = f"{document_id}:{section_id}:{index:02d}"
        hash_input = "\0".join(
            (document_id, version, effective_date, heading, content)
        )
        content_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
        chunks.append(
            PolicyChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                filename=filename,
                heading=heading,
                version=version,
                effective_date=effective_date,
                content=content,
                content_hash=content_hash,
            )
        )
    return chunks


def parse_policy_document(path: Path) -> list[PolicyChunk]:
    """Parse a text policy with stable metadata and explicitly named sections."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Could not read policy document {path}: {error}") from error

    lines = text.splitlines()
    metadata: dict[str, str] = {}
    line_index = 0
    while line_index < len(lines) and lines[line_index].strip():
        if ":" not in lines[line_index]:
            raise ValueError(
                f"{path.name} metadata must use KEY: value lines before sections."
            )
        key, value = lines[line_index].split(":", 1)
        metadata[key.strip().upper()] = value.strip()
        line_index += 1

    required_metadata = {"POLICY_ID", "VERSION", "EFFECTIVE_DATE"}
    if not required_metadata.issubset(metadata):
        missing = ", ".join(sorted(required_metadata - metadata.keys()))
        raise ValueError(f"{path.name} is missing policy metadata: {missing}")
    document_id = metadata["POLICY_ID"]
    if not re.fullmatch(r"[a-z0-9_-]+", document_id):
        raise ValueError(f"{path.name} has an invalid POLICY_ID.")
    try:
        date.fromisoformat(metadata["EFFECTIVE_DATE"])
    except ValueError as error:
        raise ValueError(f"{path.name} has an invalid EFFECTIVE_DATE.") from error

    sections: list[tuple[str, str, list[str]]] = []
    for line in lines[line_index:]:
        match = _SECTION_PATTERN.match(line.strip())
        if match:
            sections.append((match.group(1), match.group(2).strip(), []))
        elif line.strip():
            if not sections:
                raise ValueError(f"{path.name} has content before its first section.")
            sections[-1][2].append(line.rstrip())

    if not sections:
        raise ValueError(f"{path.name} contains no '## id | Heading' sections.")

    chunks: list[PolicyChunk] = []
    seen_sections: set[str] = set()
    for section_id, heading, body_lines in sections:
        if section_id in seen_sections:
            raise ValueError(f"{path.name} repeats section ID {section_id!r}.")
        seen_sections.add(section_id)
        chunks.extend(
            _chunk_section(
                document_id=document_id,
                filename=path.name,
                version=metadata["VERSION"],
                effective_date=metadata["EFFECTIVE_DATE"],
                section_id=section_id,
                heading=heading,
                body="\n".join(body_lines).strip(),
            )
        )
    return chunks


class PolicyStore:
    """Discover policy text and retrieve semantically similar, cited chunks."""

    def __init__(
        self,
        policy_dir: Path,
        cache_path: Path,
        encoder: EmbeddingEncoder | None = None,
        model_name: str = DEFAULT_MODEL,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1.")
        self.policy_dir = policy_dir
        self.cache_path = cache_path
        self.model_name = encoder.model_name if encoder else model_name
        self.encoder = encoder
        self.min_score = min_score
        self.chunks: list[PolicyChunk] = []
        self.embeddings: dict[str, list[float]] = {}
        self.cache_stats = {
            "embedded_chunks": 0,
            "reused_chunks": 0,
            "removed_chunks": 0,
        }
        self.refresh()

    def _get_encoder(self) -> EmbeddingEncoder:
        if self.encoder is None:
            self.encoder = FastEmbedEncoder(self.model_name)
        return self.encoder

    def _cache_key(self, content_hash: str) -> str:
        return hashlib.sha256(
            f"{self.model_name}\0{content_hash}".encode("utf-8")
        ).hexdigest()

    def _read_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            LOGGER.warning("Ignoring unreadable embedding cache %s: %s", self.cache_path, error)
            return {}
        if not isinstance(cached, dict) or cached.get("schema_version") != 1:
            LOGGER.warning("Ignoring unsupported embedding cache format: %s", self.cache_path)
            return {}
        if cached.get("model_name") != self.model_name:
            LOGGER.info(
                "Embedding cache model changed from %s to %s; recomputing vectors.",
                cached.get("model_name"),
                self.model_name,
            )
            return {}
        entries = cached.get("entries")
        if not isinstance(entries, dict):
            LOGGER.warning("Ignoring malformed embedding cache entries: %s", self.cache_path)
            return {}
        return entries

    def _write_cache(self, entries: dict[str, dict[str, Any]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.cache_path.with_name(self.cache_path.name + ".tmp")
        payload = {
            "schema_version": 1,
            "model_name": self.model_name,
            "entries": entries,
        }
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary_path, self.cache_path)

    def refresh(self) -> None:
        if not self.policy_dir.is_dir():
            raise ValueError(f"Policy directory does not exist: {self.policy_dir}")
        policy_paths = sorted(self.policy_dir.glob("*.txt"))
        if not policy_paths:
            raise ValueError(f"No .txt policy documents found in {self.policy_dir}")

        discovered_chunks = [
            chunk
            for path in policy_paths
            for chunk in parse_policy_document(path)
        ]
        chunk_ids = [chunk.chunk_id for chunk in discovered_chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Policy corpus contains duplicate chunk IDs.")

        old_cache = self._read_cache()
        valid_entries: dict[str, dict[str, Any]] = {}
        resolved: dict[str, list[float]] = {}
        missing: list[PolicyChunk] = []
        dimensions: set[int] = set()

        for chunk in discovered_chunks:
            key = self._cache_key(chunk.content_hash)
            entry = old_cache.get(key)
            embedding = entry.get("embedding") if isinstance(entry, dict) else None
            if (
                isinstance(entry, dict)
                and entry.get("content_hash") == chunk.content_hash
                and isinstance(embedding, list)
                and embedding
                and all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in embedding
                )
            ):
                try:
                    vector = _normalize([float(value) for value in embedding])
                except ValueError:
                    LOGGER.warning(
                        "Discarding invalid cached embedding for %s.", chunk.chunk_id
                    )
                    missing.append(chunk)
                    continue
                if dimensions and len(vector) not in dimensions:
                    LOGGER.warning("Discarding cache vector with mismatched dimensions.")
                    missing.append(chunk)
                    continue
                dimensions.add(len(vector))
                resolved[chunk.chunk_id] = vector
                valid_entries[key] = {
                    "content_hash": chunk.content_hash,
                    "embedding": vector,
                }
            else:
                missing.append(chunk)

        if missing:
            encoder = self._get_encoder()
            generated = encoder.encode_documents(
                [chunk.embedding_text for chunk in missing]
            )
            if len(generated) != len(missing):
                raise ValueError("Embedding model returned the wrong number of vectors.")
            for chunk, raw_vector in zip(missing, generated, strict=True):
                vector = _normalize([float(value) for value in raw_vector])
                if dimensions and len(vector) not in dimensions:
                    raise ValueError("Embedding model returned inconsistent vector sizes.")
                dimensions.add(len(vector))
                resolved[chunk.chunk_id] = vector
                valid_entries[self._cache_key(chunk.content_hash)] = {
                    "content_hash": chunk.content_hash,
                    "embedding": vector,
                }

        removed_count = len(set(old_cache) - set(valid_entries))
        self.cache_stats = {
            "embedded_chunks": len(missing),
            "reused_chunks": len(discovered_chunks) - len(missing),
            "removed_chunks": removed_count,
        }
        if missing or removed_count or not self.cache_path.exists():
            self._write_cache(valid_entries)
        self.chunks = discovered_chunks
        self.embeddings = resolved

    def search_policy_docs(
        self,
        query: str,
        top_k: int = 3,
        policy_types: list[str] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise ValueError("top_k must be an integer between 1 and 10.")
        if policy_types is not None and (
            not isinstance(policy_types, list)
            or any(not isinstance(value, str) for value in policy_types)
        ):
            raise ValueError("policy_types must be a list of strings.")

        self.refresh()
        allowed_types = (
            {_normalize_policy_type(value) for value in policy_types}
            if policy_types
            else None
        )
        query_vector = _normalize(self._get_encoder().encode_query(query))
        scored: list[tuple[float, PolicyChunk]] = []
        for chunk in self.chunks:
            if (
                allowed_types
                and _normalize_policy_type(chunk.document_id) not in allowed_types
            ):
                continue
            score = cosine_similarity(query_vector, self.embeddings[chunk.chunk_id])
            if score >= self.min_score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        results = [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "document": chunk.filename,
                "heading": chunk.heading,
                "version": chunk.version,
                "effective_date": chunk.effective_date,
                "score": round(score, 4),
                "content": chunk.content,
            }
            for score, chunk in scored[:top_k]
        ]
        return {
            "query": query,
            "results": results,
            "no_relevant_policy": not results,
            "cache": dict(self.cache_stats),
        }
