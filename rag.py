
import time
import socket
import urllib3.util.connection as _cn

_cn.allowed_gai_family = lambda: socket.AF_INET  # force IPv4

MODEL = "gemini-3.5-flash-lite"
_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def extract_pages(file_name, data: bytes):
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    return [{"file": file_name, "page": i + 1, "text": p.get_text()} for i, p in enumerate(doc)]


def chunk_pages(pages, chunk_tokens=500, overlap_tokens=80):
    size, step = int(chunk_tokens * 0.75), int((chunk_tokens - overlap_tokens) * 0.75)
    chunks = []
    for p in pages:
        words = p["text"].split()
        for s in range(0, max(len(words), 1), step):
            piece = " ".join(words[s:s + size])
            if len(piece.split()) > 15:
                chunks.append({"file": p["file"], "page": p["page"], "text": piece})
            if s + size >= len(words):
                break
    return chunks


def build_index(chunks):
    import faiss
    import numpy as np
    vecs = embedder().encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(np.asarray(vecs, dtype="float32"))
    return index


def retrieve(index, chunks, query, k=4):
    q = embedder().encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, min(k, len(chunks)))
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]


SYSTEM = (
    "Answer ONLY using the provided context. Cite every claim as [file p.N]. "
    "If the context does not contain the answer, reply exactly: I don't know."
)


def answer(client, query, hits, threshold=0.30):
    import requests
    t0 = time.time()
    if not hits or hits[0]["score"] < threshold:
        return {"text": "I don't know. The documents don't have enough evidence for this.",
                "hits": hits, "latency": time.time() - t0, "cost": 0.0}
    key = client.api_key.strip()
    context = "\n\n".join(f"[{h['file']} p.{h['page']}]\n{h['text']}" for h in hits)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user",
                      "parts": [{"text": f"Context:\n{context}\n\nQuestion: {query}"}]}],
        "generationConfig": {"maxOutputTokens": 2048},
    }
    r = None
    for attempt in range(3):
        try:
            r = requests.post(url, headers={"x-goog-api-key": key}, json=body, timeout=(10, 60))
            if r.status_code not in (429, 500, 503):
                break
        except requests.exceptions.RequestException:
            r = None
        time.sleep(3 * (attempt + 1))
    if r is None:
        text = "Could not reach the Gemini API after 3 tries. Check internet and try again."
    elif r.status_code != 200:
        text = f"API error {r.status_code}: {r.text[:300]}"
    else:
        try:
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            text = "No answer returned. Try again."
    return {"text": text, "hits": hits, "latency": time.time() - t0, "cost": 0.0}