from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas import PolicyChunk, RetrievalResult

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "so",
    "that",
    "the",
    "there",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "will",
    "with",
    "would",
    "you",
    "your",
    "hi",
    "hello",
    "hey",
    "can",
    "does",
    "do",
    "did",
    "please",
    "instead",
    "also",
    "then",
    "than",
    "about",
    "been",
    "being",
    "into",
    "more",
    "very",
    "just",
    "any",
    "some",
    "plan",
    "policy",
    "policies",
    "drive",
    "safe",
    "essential",
    "comprehensive",
}

_UNIT_PATTERN = re.compile(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(cc|rs|inr|km|yr|yrs|years?|months?|days?)\b", re.IGNORECASE)
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _stem_token(tok: str) -> str:
    """Lightweight suffix normalizer so 'laptop' matches 'laptops' and 'policies' matches 'policy'."""
    if len(tok) <= 3 or tok.isdigit() or any(ch.isdigit() for ch in tok):
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in {"s", "x", "z", "h"}:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Tokenize text while aligning units ('1600 cc' <-> '1600cc') and simple plurals."""
    normalized = text.lower().replace("₹", " rs ").replace(",", "")
    tokens: list[str] = []

    # Add joined unit tokens so "1600 cc" matches "1600cc" and vice versa.
    for num, unit in _UNIT_PATTERN.findall(normalized):
        clean_num = num.replace(",", "")
        unit_lower = unit.lower()
        tokens.append(f"{clean_num}{unit_lower}")

    for tok in _TOKEN_PATTERN.findall(normalized):
        if tok in _STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        stemmed = _stem_token(tok)
        if stemmed not in _STOPWORDS:
            tokens.append(stemmed)
    return tokens


def detect_target_policies(query: str, available_policies: list[str]) -> list[str]:
    """Detect whether the user explicitly referenced Essential and/or Comprehensive."""
    q = query.lower()
    matched: list[str] = []
    for policy in available_policies:
        p_low = policy.lower()
        if "essential" in p_low and "essential" in q:
            matched.append(policy)
        elif "comprehensive" in p_low and "comprehensive" in q:
            matched.append(policy)
    return matched


class _BM25Index:
    """Compact BM25Okapi implementation with zero extra dependencies."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_dl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.doc_term_freqs = [Counter(doc) for doc in corpus_tokens]

        df: Counter[str] = Counter()
        for tf in self.doc_term_freqs:
            for term in tf:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Standard Okapi IDF with +1 smoothing to avoid negative values on tiny corpora.
            self.idf[term] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not query_tokens or self.n_docs == 0:
            return scores
        for i in range(self.n_docs):
            tf_map = self.doc_term_freqs[i]
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
            total = 0.0
            for term in query_tokens:
                tf = tf_map.get(term)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                total += idf * ((tf * (self.k1 + 1.0)) / (tf + denom_base))
            scores[i] = total
        return scores


class HybridPolicyRetriever:
    """Hybrid BM25 + TF-IDF Cosine retriever fused with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: list[PolicyChunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.policies = sorted({c.policy_name for c in chunks})

        # Index section heading + body text; policy names are handled separately via
        # detect_target_policies() so mentioning "Comprehensive plan" doesn't drown out
        # rare content words like "laptop" or "deductible".
        self._searchable_texts = [f"{c.section} | {c.text}" for c in chunks]
        self._tokenized_corpus = [tokenize(t) for t in self._searchable_texts]
        self._bm25 = _BM25Index(self._tokenized_corpus)

        if chunks:
            self._vectorizer = TfidfVectorizer(
                tokenizer=tokenize,
                preprocessor=None,
                token_pattern=None,
                ngram_range=(1, 2),
                sublinear_tf=True,
                lowercase=False,  # tokenize() already lowercases
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(self._searchable_texts)
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def retrieve(self, query: str, top_k: int = 6) -> list[RetrievalResult]:
        """Return the top_k most relevant policy chunks with policy-balanced coverage."""
        if not self.chunks or not query.strip():
            return []

        n = len(self.chunks)
        k = min(max(top_k, 1), n)

        query_tokens = tokenize(query)
        bm25_scores = self._bm25.score(query_tokens)

        tfidf_scores = np.zeros(n, dtype=np.float64)
        if self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).ravel()

        # Reciprocal Rank Fusion over BM25 and TF-IDF rankings.
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        tfidf_order = np.argsort(-tfidf_scores, kind="mergesort")

        bm25_ranks = np.empty(n, dtype=np.int64)
        tfidf_ranks = np.empty(n, dtype=np.int64)
        bm25_ranks[bm25_order] = np.arange(1, n + 1)
        tfidf_ranks[tfidf_order] = np.arange(1, n + 1)

        fused = np.zeros(n, dtype=np.float64)
        for i in range(n):
            score = 0.0
            if bm25_scores[i] > 0:
                score += 1.0 / (self.rrf_k + bm25_ranks[i])
            if tfidf_scores[i] > 0:
                score += 1.0 / (self.rrf_k + tfidf_ranks[i])
            # Small tie-breaker when both lexical signals are zero.
            if score == 0.0:
                score = 1e-6 * (1.0 - (i / max(n, 1)))
            fused[i] = score

        # Softly boost chunks from an explicitly mentioned policy.
        target_policies = detect_target_policies(query, self.policies)
        if len(target_policies) == 1:
            target = target_policies[0]
            for i, chunk in enumerate(self.chunks):
                if chunk.policy_name == target and fused[i] > 1e-5:
                    fused[i] *= 1.18

        ranked_indices = list(np.argsort(-fused, kind="mergesort"))

        # Guarantee cross-policy representation when multiple policies exist and top_k >= 4.
        selected: list[int] = []
        if len(self.policies) > 1 and k >= 4:
            if not target_policies or len(target_policies) > 1:
                # Reserve at least 1 slot for each policy's best matching chunk.
                for policy in self.policies:
                    for idx in ranked_indices:
                        if self.chunks[idx].policy_name == policy and idx not in selected:
                            selected.append(idx)
                            break
            else:
                # Even when one policy is explicitly mentioned, include 1 comparison chunk
                # from the other policy so questions like "add Zero Dep to Essential instead?"
                # also see where Zero Dep actually lives.
                other_policies = [p for p in self.policies if p != target_policies[0]]
                for idx in ranked_indices:
                    if self.chunks[idx].policy_name == target_policies[0] and idx not in selected:
                        selected.append(idx)
                        if len(selected) >= max(k - 1, 1):
                            break
                for other in other_policies:
                    for idx in ranked_indices:
                        if self.chunks[idx].policy_name == other and idx not in selected:
                            selected.append(idx)
                            break

        for idx in ranked_indices:
            if len(selected) >= k:
                break
            if idx not in selected:
                selected.append(idx)

        # Final sort by fused score descending.
        selected.sort(key=lambda idx: fused[idx], reverse=True)

        results: list[RetrievalResult] = []
        for rank, idx in enumerate(selected[:k], start=1):
            results.append(
                RetrievalResult(
                    chunk=self.chunks[idx],
                    score=round(float(fused[idx]), 5),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    tfidf_score=round(float(tfidf_scores[idx]), 4),
                    rank=rank,
                )
            )
        return results
