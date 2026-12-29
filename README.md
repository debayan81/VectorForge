# VectorForge — Vector Database & Retrieval-Augmented Generation (RAG) Engine Built from Scratch in C++

A fully working **Generative AI retrieval system**: a vector database with **semantic search** over **768-dimensional text embeddings**, three approximate/exact nearest-neighbor algorithms implemented from scratch (**HNSW**, **KD-Tree**, **Brute Force**), and an end-to-end **Retrieval-Augmented Generation (RAG) pipeline** powered by **open-source LLMs** running locally via Ollama — all behind a REST API with a live web UI.

> Built from first principles to show how production vector databases (Pinecone, Weaviate, Chroma, Milvus) and LLM-powered retrieval actually work under the hood — no vector-DB or GenAI frameworks, every algorithm hand-implemented.

---

## GenAI & Data Science Concepts Demonstrated

| Concept | Where it lives in this project |
|---|---|
| **Retrieval-Augmented Generation (RAG)** | Full pipeline: question → embedding → HNSW vector retrieval → context-grounded LLM generation (`/doc/ask`) |
| **Embeddings & semantic search** | Unstructured text converted to 768-D embeddings (`nomic-embed-text`); k-NN semantic retrieval with cosine similarity |
| **Vector-based retrieval / ANN indexing** | HNSW (Hierarchical Navigable Small World) multilayer graph index written from scratch in C++ — the same algorithm behind Pinecone, Weaviate, Chroma and Milvus |
| **Prompt engineering** | Context-injection prompt template for grounded generation — retrieved chunks are inlined into the LLM prompt (with general-knowledge fallback when context is irrelevant) |
| **NLP & unstructured data processing** | Automatic splitting of documents into overlapping 250-word chunks before embedding (chunking strategy for retrieval quality) |
| **GenAI evaluation** | Python harness ([python/evaluate.py](python/evaluate.py)): **recall@k and MRR** vs. exact ground truth across HNSW `ef` values, plus **LLM-as-judge** scoring of RAG answers on faithfulness and relevance — see [Evaluation](#evaluation) |
| **Statistical techniques** | PCA (Principal Component Analysis) dimensionality reduction to project high-dimensional vectors onto a live 2-D semantic scatter plot |
| **Open-source LLMs & model selection** | Local inference with `llama3.2` via Ollama; documented trade-offs for swapping to smaller/faster models (3B vs. 1B) |
| **Distance metrics** | Cosine similarity, Euclidean and Manhattan distance — selectable per query |

---

## How the RAG Pipeline Works

```
Unstructured text (your documents)
    │
    ▼
Chunking (overlapping 250-word windows)      ← NLP preprocessing
    │
    ▼
Ollama (nomic-embed-text)                    ← text → 768-dimensional embedding
    │
    ▼
HNSW Index (C++, from scratch)               ← vector-based retrieval index
    │
    ▼
Semantic Search (cosine similarity, k-NN)    ← retrieves most relevant chunks
    │
    ▼
Context-grounded prompt → Ollama (llama3.2)  ← retrieved chunks injected into the prompt
    │
    ▼
Answer + source-context citations
```

**HNSW (Hierarchical Navigable Small World)** builds a multilayer graph where each layer is progressively sparser — searches start at the top layer and zoom in, achieving ~O(log N) search instead of O(N) brute force. It is the de-facto standard ANN algorithm in production vector databases.

---

## Feature Overview

| Feature | Description |
|---|---|
| **3 search algorithms** | HNSW (approximate, production-grade), KD-Tree (exact, space-partitioning), Brute Force (exact baseline) — run all three and compare |
| **3 distance metrics** | Cosine similarity, Euclidean distance, Manhattan distance |
| **Real document embeddings** | Paste any unstructured text → embedded locally into 768-D vectors |
| **RAG question answering** | Ask questions about your documents → semantic retrieval → grounded LLM answer with inspectable source chunks |
| **Live PCA visualization** | 2-D scatter plot of the embedding space — watch semantic clusters form |
| **Algorithm benchmarking** | One click compares retrieval speed and results across all three algorithms |
| **Full REST API** | CRUD + search + benchmark + RAG endpoints, usable from any language (Python client included) |

---

## Evaluation

A GenAI system is only as good as its evaluation. VectorForge ships a Python evaluation harness — [python/evaluate.py](python/evaluate.py), built on the bundled API client [python/client.py](python/client.py) — that measures both halves of the RAG stack:

```powershell
py python/evaluate.py        # server must be running (./vectorforge)
```

### 1. Retrieval quality — recall@k, MRR and latency vs. exact ground truth

The harness inserts a seeded synthetic corpus (clustered Gaussian vectors — the shape real embedding spaces have), computes the exact top-k with brute force as ground truth, then sweeps HNSW's `ef` search parameter. Measured results (20,000 vectors, 16-D, k=10, cosine, 15 queries, laptop CPU):

| Algorithm | ef | recall@10 | MRR | mean latency (µs) | vs. exact |
|---|---|---|---|---|---|
| Brute force (exact) | — | 1.000 | 1.000 | 3007 | 1.0× |
| HNSW | 10 | 0.920 | 1.000 | 211 | **14.2× faster** |
| HNSW | 25 | 0.980 | 1.000 | 376 | 8.0× faster |
| HNSW | 50 | **1.000** | 1.000 | 520 | **5.8× faster** |
| HNSW | 100 | 1.000 | 1.000 | 734 | 4.1× faster |
| HNSW | 200 | 1.000 | 1.000 | 1052 | 2.9× faster |

This is the classic approximate-nearest-neighbor trade-off made measurable: at `ef=10` searches answer in ~211 µs at 92% recall; `ef=50` reaches 100% recall while still 5.8× faster than exact search — and the gap widens with corpus size (O(log N) vs. O(N)). The `ef` parameter is exposed on the API (`/search?...&ef=50`) so the trade-off is tunable per query.

### 2. What the evaluation caught — a case study

The first run of this harness exposed a real bug in the original HNSW implementation: on clustered data, recall **plateaued no matter how large `ef` was** (5,000 vectors, k=10):

| Neighbor selection | recall@10 @ ef=50 | recall@10 @ ef=200 | MRR |
|---|---|---|---|
| Closest-M (naive) | 0.533 | 0.553 | 0.467 |
| Diversity heuristic (HNSW paper, Alg. 4) | **1.000** | **1.000** | **1.000** |

**Root cause:** connecting each node to its M *closest* candidates points every edge into the same dense cluster, severing inter-cluster links. Queries entering the graph in the wrong cluster can never escape — and no amount of search effort (`ef`) can fix a disconnected graph. Implementing the paper's diversity-based neighbor selection (a candidate is linked only if it is closer to the new node than to any already-selected neighbor) restored 100% recall at the same latency.

The lesson: retrieval systems need **recall evaluation against exact ground truth**, not just latency benchmarks — the broken index was fast.

### 3. RAG answer quality — LLM-as-judge

With Ollama running, the harness also evaluates the generation half. It inserts documents of **fictional facts** — so the model cannot answer from pretraining, and any correct answer must come from retrieved context — then runs 10 questions through the full RAG pipeline and has the LLM judge each answer from 1–5 on:

- **Faithfulness** — is every claim in the answer supported by the retrieved context?
- **Relevance** — does the answer directly address the question?

plus the **retrieval hit rate** (was the right document in the top-3 retrieved chunks?). Per-question scores and means are printed as a markdown table.

### Known limitation

`HNSW::remove()` deletes a node and its edges without re-linking its neighbors, so heavy deletion degrades graph connectivity over time. Production systems handle this with tombstones and periodic index rebuilds — that is the next item on the roadmap.

---

## Prerequisites

You need **3 things** installed (Windows instructions below):

1. **MSYS2** (gives you the g++ compiler)
2. **Git**
3. **Ollama** (runs the local open-source models)

---

## Step-by-Step Setup (Windows)

### Step 1 — Install MSYS2 (C++ Compiler)

1. Go to **https://www.msys2.org** and download the installer
2. Run the installer, keep default path (`C:\msys64`)
3. After install, open **MSYS2 UCRT64** from Start Menu (the orange icon)
4. Run these commands inside the MSYS2 terminal:

```bash
pacman -Syu
```
*(Close and reopen the terminal if it asks you to)*

```bash
pacman -S mingw-w64-ucrt-x86_64-gcc
```

5. Add g++ to your Windows PATH:
   - Press `Win + R`, type `sysdm.cpl`, press Enter
   - Click **Advanced** → **Environment Variables**
   - Under **System variables**, find **Path**, click **Edit**
   - Click **New** and add: `C:\msys64\ucrt64\bin`
   - Click OK on all windows
   - **Open a new PowerShell** and verify:
   ```
   g++ --version
   ```
   You should see something like `g++ (GCC) 15.x.x`

### Step 2 — Install Git

1. Go to **https://git-scm.com/download/win** and download Git for Windows
2. Run the installer with default settings
3. Verify in PowerShell: `git --version`

### Step 3 — Install Ollama (Local Open-Source LLMs)

1. Go to **https://ollama.com** and click **Download for Windows**
2. Run the installer — Ollama starts automatically in the system tray
3. Pull the two required models:

```powershell
ollama pull nomic-embed-text   # ~274 MB — embedding model (768-D)
ollama pull llama3.2           # ~2 GB  — generation model
```

4. Verify: `ollama list` should show both models.

> **Minimum specs:** 8 GB RAM recommended; the models use ~3 GB total.

### Step 4 — Clone the Repository

```powershell
git clone https://github.com/debayan81/VectorForge.git
cd VectorForge
```

### Step 5 — Compile the C++ Server

```powershell
g++ -std=c++17 -O2 main.cpp -o vectorforge -lws2_32
```

This produces `vectorforge.exe` in about 10–20 seconds.

> **Troubleshooting:**
> - `g++: command not found` → MSYS2 not in PATH, redo Step 1 point 5
> - `undefined reference to WSA...` → missing `-lws2_32` flag
> - Compile too slow? Drop `-O2` (faster compile, slower executable)

### Step 6 — Run Everything

**Terminal 1** — Start Ollama (skip if already in system tray):
```powershell
ollama serve
```

**Terminal 2** — Start the VectorForge server:
```powershell
./vectorforge
```

You should see:
```
=== VectorForge Engine ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
  embed model: nomic-embed-text  gen model: llama3.2
```

**Open your browser** at `http://localhost:8080`.

---

## Using the Application

### Tab 1: Semantic Search (Demo Vectors)

- Type any concept: `binary tree`, `sushi`, `basketball`, `calculus`
- Choose algorithm (**HNSW**, **KD-Tree**, **Brute Force**) and distance metric (**Cosine**, **Euclidean**, **Manhattan**)
- Click **⚡ SEARCH** — results appear with distances; the match glows on the scatter plot
- Click **▶ COMPARE ALL ALGOS** to benchmark all three algorithms on the same query

**The scatter plot** shows all 20 vectors projected to 2-D with PCA. The 4 semantic categories (CS, Math, Food, Sports) form distinct clusters — semantic similarity made visible.

### Tab 2: Documents (Real Embeddings from Unstructured Text)

1. Type a title (e.g., `Operating Systems Notes`)
2. Paste any unstructured text — lecture notes, textbook paragraphs, articles
3. Click **⚡ EMBED & INSERT**
4. Long documents are automatically split into overlapping 250-word chunks; each chunk is embedded into a 768-D vector and indexed in HNSW

### Tab 3: Ask AI (Retrieval-Augmented Generation)

1. Insert documents in Tab 2 first
2. Type a question and click **🤖 ASK AI**

Behind the scenes:
```
1. Question → embedded with nomic-embed-text (768-D query vector)
2. HNSW semantic search → retrieves the 3 most relevant chunks
3. Retrieved context → injected into a grounded prompt for llama3.2
4. LLM generates an answer grounded in the retrieved chunks
```

Click the **context chips** under the answer to inspect exactly which chunks were retrieved — retrieval transparency for debugging relevance.

---

## REST API Reference

The server exposes a full REST API at `http://localhost:8080` — call it from Python, curl, or any HTTP client. A ready-made Python client ships in [python/client.py](python/client.py).

### Vector Search Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw&ef=50` | k-NN semantic search (`ef` tunes the HNSW recall/latency trade-off) |
| `POST` | `/insert` | Insert a vector |
| `DELETE` | `/delete/:id` | Delete by ID |
| `GET` | `/items` | List all vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Benchmark all 3 algorithms on one query |
| `GET` | `/hnsw-info` | HNSW graph structure and layer statistics |
| `GET` | `/stats` | Database statistics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Chunk, embed and index a document |
| `GET` | `/doc/list` | — | List stored document chunks |
| `DELETE` | `/doc/delete/:id` | — | Delete a chunk |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | RAG: retrieve + generate grounded answer |
| `GET` | `/status` | — | Ollama status and model info |

### Example: Semantic search from Python

```python
import requests

q = [0.9,0.8,0.7,0.6] + [0.1]*12
r = requests.get("http://localhost:8080/search",
                 params={"v": ",".join(map(str,q)), "k": 3,
                         "metric": "cosine", "algo": "hnsw"})
print(r.json())
```

### Example: RAG question answering from Python

```python
import requests

r = requests.post("http://localhost:8080/doc/ask",
                  json={"question": "What is dynamic programming?", "k": 3})
print(r.json()["answer"])
```

---

## Project Structure

```
VectorForge/
├── main.cpp           ← C++ backend (HNSW, KD-Tree, BruteForce, REST API, RAG pipeline)
├── httplib.h          ← Single-header HTTP server library (cpp-httplib)
├── index.html         ← Frontend (PCA scatter plot, RAG chat UI, benchmark view)
├── python/
│   ├── client.py      ← Python client for the REST API
│   └── evaluate.py    ← Evaluation harness: recall@k, MRR, latency, LLM-as-judge
└── README.md          ← This file
```

### Architecture (main.cpp)

```
BruteForce          O(N·d)      Exact k-NN, baseline for evaluating ANN accuracy
KDTree              O(log N)    Exact, axis-aligned space partitioning
HNSW                O(log N)    Approximate, multilayer small-world graph

VectorForge         Unified interface over all 3 (16-D demo vectors)
DocumentDB          HNSW index for real Ollama embeddings (768-D)
OllamaClient        HTTP client → /api/embeddings + /api/generate
```

---

## Algorithm Deep Dive

### HNSW (Hierarchical Navigable Small World)

Nodes are inserted into a multilayer graph. Each node is randomly assigned a maximum layer; layer 0 holds all nodes with dense connections, higher layers are exponentially sparser with long-range links.

**Insert:** start at the top layer, greedily find the nearest node, drop a layer, repeat. From the node's assigned layer down to 0, run a beam search (`ef_construction = 200`) and connect bidirectionally to M neighbors chosen with the paper's **diversity heuristic** (Algorithm 4) — not simply the M closest, which fragments the graph on clustered data (see [Evaluation](#evaluation)).

**Search:** same greedy descent; at layer 0, expand to the `ef` nearest candidates using a priority queue.

**Why it's fast:** the upper layers act like a highway — you quickly reach the right neighborhood, then zoom in at layer 0.

### KD-Tree

Binary space partitioning: each node splits space along one dimension, cycling through dimensions. Search prunes entire subtrees when the closest possible point in a subtree can't beat the current best.

**Weakness:** the curse of dimensionality. Works well for ≤20-D; degrades toward brute force at 768-D.

### Why HNSW Wins at High Dimensions

KD-Tree pruning relies on axis-aligned distance bounds. In high-dimensional embedding spaces, almost all volume sits near the boundary — nothing gets pruned. HNSW's graph-based navigation sidesteps this entirely, which is why every production vector database uses graph- or quantization-based ANN rather than trees.

---

## Common Issues

| Problem | Fix |
|---|---|
| `Ollama: OFFLINE` in header | Run `ollama serve` in a terminal |
| Embedding takes forever | Ollama is downloading the model on first use — wait ~2 min |
| `g++: command not found` | Add `C:\msys64\ucrt64\bin` to Windows PATH |
| Port 8080 already in use | `netstat -ano \| findstr 8080` then `taskkill /PID <pid> /F` |
| LLM answer is slow | Normal — llama3.2 takes 10–30 s on a laptop CPU; see below |

### Model Selection: Use a Smaller/Faster LLM

Generation quality vs. latency is a model-selection trade-off. If llama3.2 (3B) is too slow on your laptop, switch to the 1B variant:

```powershell
ollama pull llama3.2:1b
```

Then edit [main.cpp](main.cpp) where `genModel` is set:
```cpp
std::string genModel = "llama3.2:1b";   // smaller model: ~3x faster, slightly lower answer quality
```
Recompile and restart.

---

## License

MIT — use this however you want.
