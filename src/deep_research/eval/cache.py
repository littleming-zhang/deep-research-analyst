"""Persistent SQLite caches for Embedding/Rerank APIs + deterministic offline providers.

Why this matters:
- Running 8-10 ablation variants over 34 documents (34k chunks) and 120 queries would otherwise
  pay for identical DashScope Embedding & Rerank API calls repeatedly.
- SQLite binary float32 storage makes repeated ablation runs instant and zero-cost on cache hits.
- Offline HashingEmbeddingProvider + LexicalOverlapReranker enable 100% offline smoke tests & CI.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from deep_research.eval.matcher import tokenize_for_match
from deep_research.services.rag import EmbeddingProvider, RerankerProvider


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    api_calls: int = 0


def _sha256_str(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pack_vector(vec: list[float]) -> bytes:
    arr = array.array("f", vec)
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> list[float]:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr.tolist()


class _SQLiteCacheStore:
    """Thread-safe SQLite KV store backing both Embedding and Rerank caches."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                cache_key TEXT PRIMARY KEY,
                vector BLOB NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rerank_cache (
                cache_key TEXT PRIMARY KEY,
                result_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get_embeddings(self, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        out: dict[str, list[float]] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"SELECT cache_key, vector FROM embedding_cache WHERE cache_key IN ({placeholders})",
                    batch,
                )
                for k, blob in cur.fetchall():
                    out[str(k)] = _unpack_vector(blob)
        return out

    def put_embeddings(self, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        packed = [(k, _pack_vector(v)) for k, v in items]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (cache_key, vector) VALUES (?, ?)",
                packed,
            )
            self._conn.commit()

    def get_rerank(self, key: str) -> list[tuple[int, float]] | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT result_json FROM rerank_cache WHERE cache_key = ?",
                (key,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        raw = json.loads(row[0])
        return [(int(idx), float(score)) for idx, score in raw]

    def put_rerank(self, key: str, results: list[tuple[int, float]]) -> None:
        payload = json.dumps([[idx, score] for idx, score in results])
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO rerank_cache (cache_key, result_json) VALUES (?, ?)",
                (key, payload),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class CachedEmbeddingProvider:
    """Drop-in persistent SQLite caching wrapper around any EmbeddingProvider."""

    def __init__(
        self,
        inner: EmbeddingProvider,
        cache_path: str | Path = "data/eval/api_cache.sqlite",
        model_tag: str = "text-embedding-v3",
        store: _SQLiteCacheStore | None = None,
        batch_size: int = 10,
        max_workers: int = 4,
    ) -> None:
        self.inner = inner
        self.model_tag = model_tag
        self.batch_size = max(1, batch_size)
        self.max_workers = max(1, max_workers)
        self._owns_store = store is None
        self._store = store or _SQLiteCacheStore(cache_path)
        self.stats = CacheStats()

    def _key(self, text: str) -> str:
        return _sha256_str(f"emb:{self.model_tag}\0{text}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        keys = [self._key(t) for t in texts]
        unique_keys = list(dict.fromkeys(keys))
        cached = self._store.get_embeddings(unique_keys)

        miss_texts: list[str] = []
        miss_keys: list[str] = []
        seen_miss: set[str] = set()
        for text, key in zip(texts, keys, strict=True):
            if key in cached:
                self.stats.hits += 1
            else:
                self.stats.misses += 1
                if key not in seen_miss:
                    seen_miss.add(key)
                    miss_keys.append(key)
                    miss_texts.append(text)

        if miss_texts:
            batches = [
                (
                    miss_keys[i : i + self.batch_size],
                    miss_texts[i : i + self.batch_size],
                )
                for i in range(0, len(miss_texts), self.batch_size)
            ]
            self.stats.api_calls += len(batches)

            if self.max_workers <= 1 or len(batches) <= 1:
                for b_keys, b_texts in batches:
                    vecs = self.inner.embed_documents(b_texts)
                    to_save = list(zip(b_keys, vecs, strict=True))
                    self._store.put_embeddings(to_save)
                    for k, v in to_save:
                        cached[k] = v
            else:
                def _run_batch(pair: tuple[list[str], list[str]]) -> list[tuple[str, list[float]]]:
                    b_keys, b_texts = pair
                    vecs = self.inner.embed_documents(b_texts)
                    return list(zip(b_keys, vecs, strict=True))

                # Flush each completed batch to SQLite immediately so progress persists even on failure
                wave_size = self.max_workers * 4
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    for w_start in range(0, len(batches), wave_size):
                        wave = batches[w_start : w_start + wave_size]
                        futures = [pool.submit(_run_batch, pair) for pair in wave]
                        first_err: Exception | None = None
                        for fut in as_completed(futures):
                            try:
                                batch_items = fut.result()
                            except Exception as exc:  # noqa: BLE001
                                if first_err is None:
                                    first_err = exc
                                continue
                            self._store.put_embeddings(batch_items)
                            for k, v in batch_items:
                                cached[k] = v
                        if first_err is not None:
                            raise first_err

        return [cached[k] for k in keys]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]

    def snapshot_stats(self) -> dict[str, int]:
        return {"hits": self.stats.hits, "misses": self.stats.misses, "api_calls": self.stats.api_calls}

    def close(self) -> None:
        if self._owns_store:
            self._store.close()


class CachedRerankerProvider:
    """Drop-in persistent SQLite caching wrapper around any RerankerProvider."""

    def __init__(
        self,
        inner: RerankerProvider,
        cache_path: str | Path = "data/eval/api_cache.sqlite",
        model_tag: str = "gte-rerank",
        store: _SQLiteCacheStore | None = None,
    ) -> None:
        self.inner = inner
        self.model_tag = model_tag
        self._owns_store = store is None
        self._store = store or _SQLiteCacheStore(cache_path)
        self.stats = CacheStats()

    def _key(self, query: str, documents: list[str], top_n: int) -> str:
        doc_sigs = [_sha256_str(d)[:16] for d in documents]
        raw = f"rerank:{self.model_tag}\0{top_n}\0{query}\0" + "|".join(doc_sigs)
        return _sha256_str(raw)

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        key = self._key(query, documents, top_n)
        cached = self._store.get_rerank(key)
        if cached is not None:
            self.stats.hits += 1
            return cached

        self.stats.misses += 1
        self.stats.api_calls += 1
        results = self.inner.rerank(query=query, documents=documents, top_n=top_n)
        self._store.put_rerank(key, results)
        return results

    def snapshot_stats(self) -> dict[str, int]:
        return {"hits": self.stats.hits, "misses": self.stats.misses, "api_calls": self.stats.api_calls}

    def close(self) -> None:
        if self._owns_store:
            self._store.close()


# ---------------------------------------------------------------------------
# Deterministic Offline Providers (Zero API Key / Zero Network Mode)
# ---------------------------------------------------------------------------


class HashingEmbeddingProvider:
    """Deterministic local feature-hashing dense embeddings (character + word n-grams).

    Enables full offline end-to-end ablation smoke testing and CI without API keys.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_for_match(text)
        if not tokens:
            vec[0] = 1.0
            return vec

        # Unigrams + bigrams for phrase sensitivity
        features = list(tokens)
        if len(tokens) >= 2:
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class LexicalOverlapReranker:
    """Deterministic offline proxy reranker using query coverage + bigram proximity."""

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        q_toks = tokenize_for_match(query)
        q_set = set(q_toks)
        q_bigrams = {f"{q_toks[i]}_{q_toks[i + 1]}" for i in range(len(q_toks) - 1)} if len(q_toks) >= 2 else set()

        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            d_toks = tokenize_for_match(doc)
            if not q_set or not d_toks:
                scored.append((idx, 0.0))
                continue
            d_set = set(d_toks)
            uni_cov = len(q_set & d_set) / len(q_set)
            if q_bigrams and len(d_toks) >= 2:
                d_bigrams = {f"{d_toks[i]}_{d_toks[i + 1]}" for i in range(len(d_toks) - 1)}
                bi_cov = len(q_bigrams & d_bigrams) / len(q_bigrams)
            else:
                bi_cov = 0.0
            # Light length normalization favoring dense, focused passages
            density_bonus = min(0.15, len(q_set & d_set) / max(len(d_toks), 1))
            score = min(1.0, 0.65 * uni_cov + 0.25 * bi_cov + density_bonus)
            scored.append((idx, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[: min(top_n, len(scored))]
