"""Evaluation harness for VectorForge: retrieval quality + RAG answer quality.

Part 1 — Retrieval evaluation (no Ollama needed):
    Inserts a seeded synthetic corpus (clustered 16-D vectors), then measures
    HNSW against exact brute-force ground truth at several `ef` values:
      - recall@k : fraction of true top-k neighbors HNSW returns
      - MRR      : mean reciprocal rank of the true nearest neighbor
      - latency  : server-side search time (microseconds)
    This quantifies the approximate-vs-exact trade-off that defines ANN search.

Part 2 — RAG answer evaluation, LLM-as-judge (needs Ollama running):
    Inserts small documents of *fictional* facts (so the LLM cannot answer from
    pretraining — any correct answer must come from retrieved context), asks
    questions through the full RAG pipeline, then has the LLM judge each answer
    1-5 on faithfulness (grounded in retrieved context?) and relevance.
    Also reports retrieval hit rate (was the right document retrieved?).

Run (server must be up: ./vectorforge):
    py python/evaluate.py                 # both parts; part 2 skips if no Ollama
    py python/evaluate.py --n 2000        # bigger synthetic corpus
    py python/evaluate.py --no-answers    # retrieval eval only
    py python/evaluate.py --keep          # don't delete inserted vectors after

Output is printed as GitHub-flavored markdown tables (paste into README).
"""
import argparse
import json
import random
import re
import statistics
import sys

import requests

from client import VectorForge

DIMS = 16
SEED = 42

# ── Part 1: retrieval quality ─────────────────────────────────────────

def make_corpus(n: int, clusters: int = 8, sigma: float = 0.35):
    """Seeded synthetic embeddings: `clusters` Gaussian blobs in 16-D."""
    rng = random.Random(SEED)
    centers = [[rng.uniform(-1, 1) for _ in range(DIMS)] for _ in range(clusters)]
    points = []
    for i in range(n):
        c = centers[i % clusters]
        points.append(([x + rng.gauss(0, sigma) for x in c], i % clusters))
    return centers, points


def make_queries(centers, n_queries: int, sigma: float = 0.35):
    rng = random.Random(SEED + 1)
    qs = []
    for i in range(n_queries):
        c = centers[i % len(centers)]
        qs.append([x + rng.gauss(0, sigma) for x in c])
    return qs


def retrieval_eval(vf: VectorForge, n: int, n_queries: int, k: int,
                   ef_values: list[int], keep: bool):
    print(f"\n== Part 1: Retrieval evaluation "
          f"(corpus={n}, queries={n_queries}, k={k}, metric=cosine) ==\n")

    centers, points = make_corpus(n)
    print(f"Inserting {n} synthetic vectors ...", flush=True)
    ids = [vf.insert(f"synthetic-{i}", f"cluster{c}", emb)
           for i, (emb, c) in enumerate(points)]
    queries = make_queries(centers, n_queries)

    # Exact ground truth: brute force returns the true top-k for each query.
    truth, bf_lat = [], []
    for q in queries:
        out = vf.search(q, k=k, metric="cosine", algo="bruteforce")
        truth.append([h["id"] for h in out["results"]])
        bf_lat.append(out["latencyUs"])

    total = vf.stats()["count"]
    rows = []
    for ef in ef_values:
        recalls, rranks, lats = [], [], []
        for q, gt in zip(queries, truth):
            out = vf.search(q, k=k, metric="cosine", algo="hnsw", ef=ef)
            got = [h["id"] for h in out["results"]]
            recalls.append(len(set(got) & set(gt)) / len(gt))
            # MRR: reciprocal rank of the true nearest neighbor in HNSW's list
            rranks.append(1.0 / (got.index(gt[0]) + 1) if gt[0] in got else 0.0)
            lats.append(out["latencyUs"])
        rows.append((ef, statistics.mean(recalls), statistics.mean(rranks),
                     statistics.mean(lats)))

    bf_mean = statistics.mean(bf_lat)
    print(f"\nIndex size: {total} vectors ({DIMS}-D) | "
          f"HNSW M=16, ef_construction=200\n")
    print(f"| Algorithm | ef | recall@{k} | MRR | mean latency (µs) | vs. exact |")
    print("|---|---|---|---|---|---|")
    print(f"| Brute force (exact) | — | 1.000 | 1.000 | {bf_mean:.0f} | 1.0× |")
    for ef, rec, mrr, lat in rows:
        speed = bf_mean / lat if lat else float("inf")
        print(f"| HNSW | {ef} | {rec:.3f} | {mrr:.3f} | {lat:.0f} | {speed:.1f}× faster |")

    if not keep:
        print(f"\nCleaning up: deleting {len(ids)} synthetic vectors ...", flush=True)
        for i in ids:
            vf.delete(i)


# ── Part 2: RAG answer quality (LLM-as-judge) ─────────────────────────
# Fictional facts: the LLM cannot know these from pretraining, so a correct
# answer is evidence of grounding in the retrieved context.

DOCS = {
    "Zephyr Rover Manual": (
        "The Zephyr-7 is a solar-powered exploration rover built by the fictional "
        "Halcyon Dynamics corporation. It has six titanium wheels, a top speed of "
        "4.2 kilometers per hour, and a mast-mounted spectrometer called IRIS. "
        "The rover's battery stores 1,800 watt-hours and recharges fully in five "
        "hours of direct sunlight. Zephyr-7 communicates with its base station "
        "over a 900 megahertz link with a range of 40 kilometers. Its onboard "
        "computer, named Cardinal, runs a real-time operating system and can "
        "autonomously navigate around obstacles taller than 30 centimeters."
    ),
    "Port Meridian Handbook": (
        "Port Meridian is a fictional harbor city founded in 1847 by the "
        "merchant Elias Thorne. The city is famous for its copper lighthouse, "
        "the Verdigris Beacon, which stands 62 meters tall. Port Meridian's "
        "economy relies on shipbuilding and the export of saltglass, a local "
        "translucent mineral. The city council has nine elected members and "
        "meets in the Tidewater Hall every second Tuesday. The annual Lantern "
        "Regatta, held each October, attracts sailors from across the region."
    ),
    "Juniper Protocol Spec": (
        "The Juniper Protocol is a fictional data-synchronization standard, "
        "version 3.1 of which was released in March 2024. It uses a gossip "
        "mesh where every node exchanges state digests every 250 milliseconds. "
        "Conflicts are resolved with vector clocks, and payloads are compressed "
        "with the Larch codec, which achieves a typical ratio of 4 to 1. A "
        "Juniper cluster tolerates the failure of up to one third of its nodes. "
        "The reference implementation is written in Rust and is 28,000 lines."
    ),
}

QA = [
    ("What is the top speed of the Zephyr-7 rover?", "Zephyr Rover Manual", "4.2"),
    ("What is the name of the rover's onboard computer?", "Zephyr Rover Manual", "Cardinal"),
    ("How long does the Zephyr-7 battery take to recharge?", "Zephyr Rover Manual", "five hours"),
    ("Who founded Port Meridian and when?", "Port Meridian Handbook", "Elias Thorne, 1847"),
    ("How tall is the Verdigris Beacon?", "Port Meridian Handbook", "62 meters"),
    ("What mineral does Port Meridian export?", "Port Meridian Handbook", "saltglass"),
    ("How often do Juniper nodes exchange state digests?", "Juniper Protocol Spec", "every 250 milliseconds"),
    ("What codec does the Juniper Protocol use for compression?", "Juniper Protocol Spec", "Larch"),
    ("How many node failures can a Juniper cluster tolerate?", "Juniper Protocol Spec", "up to one third"),
    ("What is the range of the rover's radio link?", "Zephyr Rover Manual", "40 kilometers"),
]

JUDGE_PROMPT = """You are grading a question-answering system. Score the ANSWER:

QUESTION: {q}
RETRIEVED CONTEXT: {ctx}
REFERENCE FACT: {ref}
ANSWER: {a}

Score two dimensions from 1 (worst) to 5 (best):
- faithfulness: is every claim in the ANSWER supported by the RETRIEVED CONTEXT?
- relevance: does the ANSWER directly address the QUESTION?

Reply with ONLY this JSON, nothing else: {{"faithfulness": <1-5>, "relevance": <1-5>}}"""


def ollama_judge(gen_model: str, q: str, ctx: str, ref: str, a: str,
                 ollama_url: str = "http://localhost:11434") -> dict | None:
    prompt = JUDGE_PROMPT.format(q=q, ctx=ctx[:2000], ref=ref, a=a[:1000])
    r = requests.post(f"{ollama_url}/api/generate",
                      json={"model": gen_model, "prompt": prompt, "stream": False,
                            "options": {"temperature": 0.0}},
                      timeout=300)
    r.raise_for_status()
    text = r.json().get("response", "")
    m = re.search(r'\{[^{}]*"faithfulness"[^{}]*\}', text)
    if not m:
        return None
    try:
        scores = json.loads(m.group(0))
        return {k: max(1, min(5, int(scores[k]))) for k in ("faithfulness", "relevance")}
    except (ValueError, KeyError, TypeError):
        return None


def answer_eval(vf: VectorForge, keep: bool):
    print("\n== Part 2: RAG answer evaluation (LLM-as-judge) ==\n")
    status = vf.status()
    if not status.get("ollamaAvailable"):
        print("SKIPPED: Ollama is not running. Start it (`ollama serve`, with "
              "nomic-embed-text and llama3.2 pulled) and re-run to score "
              "faithfulness and relevance.")
        return

    print(f"Judge/generator model: {status['genModel']}")
    print("Inserting evaluation documents ...", flush=True)
    doc_ids = []
    for title, text in DOCS.items():
        doc_ids += vf.insert_doc(title, text)["ids"]

    faith, rel, hits = [], [], 0
    print(f"\n| # | Question | Right doc retrieved | Faithfulness | Relevance |")
    print("|---|---|---|---|---|")
    for i, (q, expected_doc, ref) in enumerate(QA, 1):
        out = vf.ask(q, k=3)
        answer = out.get("answer", "")
        contexts = out.get("contexts", [])
        hit = any(c["title"].startswith(expected_doc) for c in contexts)
        hits += hit
        ctx_text = "\n".join(c["text"] for c in contexts)
        scores = ollama_judge(status["genModel"], q, ctx_text, ref, answer)
        if scores:
            faith.append(scores["faithfulness"])
            rel.append(scores["relevance"])
            print(f"| {i} | {q} | {'yes' if hit else 'NO'} "
                  f"| {scores['faithfulness']} | {scores['relevance']} |")
        else:
            print(f"| {i} | {q} | {'yes' if hit else 'NO'} | judge parse fail | — |")

    print(f"\n| Metric | Score |")
    print("|---|---|")
    print(f"| Retrieval hit rate (right doc in top-3) | {hits}/{len(QA)} |")
    if faith:
        print(f"| Mean faithfulness (1-5) | {statistics.mean(faith):.2f} |")
        print(f"| Mean answer relevance (1-5) | {statistics.mean(rel):.2f} |")

    if not keep:
        print("\nCleaning up: deleting evaluation documents ...", flush=True)
        for d in doc_ids:
            vf.delete_doc(d)


# ── main ──────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--n", type=int, default=1000, help="synthetic corpus size")
    p.add_argument("--queries", type=int, default=15, help="number of test queries")
    p.add_argument("--k", type=int, default=10, help="k for recall@k")
    p.add_argument("--ef", default="10,25,50,100,200",
                   help="comma-separated HNSW ef values to sweep")
    p.add_argument("--keep", action="store_true",
                   help="keep inserted vectors/docs after the run")
    p.add_argument("--no-answers", action="store_true",
                   help="skip the LLM-as-judge answer evaluation")
    args = p.parse_args()

    vf = VectorForge(args.url)
    try:
        vf.stats()
    except requests.ConnectionError:
        sys.exit(f"Cannot reach VectorForge at {args.url} — start the server "
                 "first: ./vectorforge")

    ef_values = [int(x) for x in args.ef.split(",")]
    retrieval_eval(vf, args.n, args.queries, args.k, ef_values, args.keep)
    if not args.no_answers:
        answer_eval(vf, args.keep)


if __name__ == "__main__":
    main()
