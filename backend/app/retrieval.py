import re
from collections import defaultdict
import faiss
import numpy as np
from rank_bm25 import BM25Plus
from .providers import LocalVectors


def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[a-z0-9_]+", text.lower())
    stop = {"the", "is", "a", "an", "how", "what", "where", "does", "in", "of", "to", "and", "it", "this"}
    return [w for token in words for w in [token, *token.split("_")] if w and w not in stop]


def matches(chunk, filters, repo):
    return chunk.repo == repo and all(not value or (value.lower() in getattr(chunk, key).lower()
        if key in {"path", "symbol"} else value == getattr(chunk, key)) for key, value in filters.items())


def retrieve(active, query, filters, provider, budget):
    meta, chunks, index = active
    eligible = {i for i, c in enumerate(chunks) if matches(c, filters, meta["repo"])}
    if not eligible:
        return []
    vector = np.asarray([(provider if meta.get("gemini_embeddings", False) else LocalVectors(index.d)).query(query)], dtype="float32")
    if vector.shape[1] != index.d or not np.isfinite(vector).all():
        raise ValueError("Query embedding incompatible. Reindex with matching settings.")
    faiss.normalize_L2(vector)
    similarities, ids = index.search(vector, len(chunks))
    vector_rank = [int(i) for i, similarity in zip(ids[0], similarities[0]) if int(i) in eligible and similarity > 0 and (meta.get("gemini_embeddings", False) or set(tokens(chunks[int(i)].text + " " + chunks[int(i)].path)) & set(tokens(query)))][:24]
    ordered = sorted(eligible)
    corpus = [tokens(chunks[i].path + " " + chunks[i].symbol + " " + chunks[i].text) or ["_"] for i in ordered]
    keyword_scores = BM25Plus(corpus, delta=0).get_scores(tokens(query))
    keyword_rank = [ordered[j] for j in np.argsort(-keyword_scores) if keyword_scores[j] > 0][:24]
    scores, reasons = defaultdict(float), defaultdict(list)
    for label, ranking in (("semantic similarity" if meta.get("gemini_embeddings", False) else "local text similarity", vector_rank), ("keyword", keyword_rank)):
        for rank, i in enumerate(ranking):
            scores[i] += 1 / (60 + rank + 1)
            reasons[i].append(label)
    # Context expansion is deliberately bounded and filter-preserving.
    by_id = {c.id: i for i, c in enumerate(chunks)}
    definitions = defaultdict(list)
    for i in eligible:
        if chunks[i].symbol:
            definitions[chunks[i].symbol.split(".")[-1]].append(i)
    seeds = sorted(scores, key=scores.get, reverse=True)[:6]
    for i in seeds:
        for neighbor in (chunks[i].previous, chunks[i].next):
            j = by_id.get(neighbor)
            if j in eligible:
                scores[j] += 0.006
                reasons[j].append("adjacent")
        references = re.findall(r"\b([A-Za-z_]\w*)\s*\(", chunks[i].text)
        for name in list(dict.fromkeys(references))[:8]:
            candidates = definitions.get(name, [])
            if len(candidates) == 1 and candidates[0] != i:
                j = candidates[0]
                scores[j] += 0.008
                reasons[j].append("approximate unique symbol reference")
    return rerank(chunks, query, scores, reasons, budget)


def rerank(chunks, query, scores, reasons, budget):
    """Heuristic: RRF + exact identifier/path bonuses, no trained cross-encoder."""
    terms = set(tokens(query))
    for i in scores:
        c = chunks[i]
        if c.symbol and c.symbol.split(".")[-1].lower() in terms:
            scores[i] += 0.04
            reasons[i].append("exact symbol")
        if c.path and c.path.lower() in query.lower():
            scores[i] += 0.04
            reasons[i].append("exact path")
    result, seen, per_path, used = [], set(), defaultdict(int), 0
    for i in sorted(scores, key=lambda i: (-scores[i], i)):
        c = chunks[i]
        if c.content_hash in seen or per_path[c.path] >= 3 or used + len(c.text) > budget:
            continue
        result.append({"chunk": c, "score": round(scores[i], 5), "reasons": list(dict.fromkeys(reasons[i]))})
        seen.add(c.content_hash)
        per_path[c.path] += 1
        used += len(c.text)
        if len(result) >= 10:
            break
    return result
