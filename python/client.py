"""Thin Python client for the VectorForge REST API.

Usage:
    from client import VectorForge

    vf = VectorForge()                      # http://localhost:8080
    vf.search([0.9, 0.8, ...], k=5)         # semantic k-NN search
    vf.insert_doc("My Notes", "long text")  # chunk + embed + index
    vf.ask("What is dynamic programming?")  # full RAG pipeline
"""
import requests


class VectorForge:
    """Client for a running VectorForge server (see repo README to start one)."""

    def __init__(self, base_url: str = "http://localhost:8080", timeout: int = 300):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, params: dict | None = None) -> dict | list:
        r = requests.get(self.base + path, params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict) -> dict:
        r = requests.post(self.base + path, json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    # ── server info ──────────────────────────────────────────────────
    def status(self) -> dict:
        """Ollama availability, model names, vector counts."""
        return self._get("/status")

    def stats(self) -> dict:
        """Demo index size, dimensionality, available algorithms/metrics."""
        return self._get("/stats")

    # ── vector index (16-D demo index) ───────────────────────────────
    def insert(self, metadata: str, category: str, embedding: list[float]) -> int:
        """Insert a vector; returns its assigned id."""
        out = self._post("/insert", {"metadata": metadata, "category": category,
                                     "embedding": embedding})
        if "id" not in out:
            raise RuntimeError(f"insert failed: {out}")
        return out["id"]

    def delete(self, vec_id: int) -> bool:
        r = requests.delete(f"{self.base}/delete/{vec_id}", timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("ok", False)

    def items(self) -> list[dict]:
        return self._get("/items")

    def search(self, vector: list[float], k: int = 5, metric: str = "cosine",
               algo: str = "hnsw", ef: int | None = None) -> dict:
        """k-NN search. `ef` (HNSW only) widens the layer-0 beam:
        higher ef = better recall, higher latency. Server default: 50."""
        params = {"v": ",".join(f"{x:.6f}" for x in vector), "k": k,
                  "metric": metric, "algo": algo}
        if ef is not None:
            params["ef"] = ef
        return self._get("/search", params)

    def benchmark(self, vector: list[float], k: int = 5, metric: str = "cosine") -> dict:
        """Run the same query on all three algorithms; returns per-algo latency."""
        return self._get("/benchmark", {"v": ",".join(f"{x:.6f}" for x in vector),
                                        "k": k, "metric": metric})

    # ── documents + RAG (768-D Ollama embeddings) ────────────────────
    def insert_doc(self, title: str, text: str) -> dict:
        """Chunk, embed (nomic-embed-text) and index a document. Needs Ollama."""
        return self._post("/doc/insert", {"title": title, "text": text})

    def list_docs(self) -> list[dict]:
        return self._get("/doc/list")

    def delete_doc(self, doc_id: int) -> bool:
        r = requests.delete(f"{self.base}/doc/delete/{doc_id}", timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("ok", False)

    def retrieve(self, question: str, k: int = 3) -> dict:
        """Retrieval only: embed the question, return top-k chunks (no generation)."""
        return self._post("/doc/search", {"question": question, "k": k})

    def ask(self, question: str, k: int = 3) -> dict:
        """Full RAG: embed -> HNSW retrieve top-k -> grounded LLM answer.
        Returns {"answer", "model", "contexts": [...], "docCount"}."""
        return self._post("/doc/ask", {"question": question, "k": k})


if __name__ == "__main__":
    vf = VectorForge()
    print("server stats:", vf.stats())
    print("status:", vf.status())
