# rag-hybrid-search-langsmith
A RAG pipeline with hybrid search (BM25 + vector) and LangSmith evaluation, built in Google Colab with small open-source Qwen models.
# RAG with Hybrid Search + LangSmith Evaluation

I built this while learning how RAG works end to end. I started with plain vector search, then added BM25 keyword search to make it hybrid, and used LangSmith to measure whether the change actually helped, instead of just trusting my gut.

Everything runs in Google Colab on a free GPU.

## What it does

1. Loads a text file about RAG (`rag.txt`) and splits it into chunks
2. Embeds the chunks and stores them in Chroma
3. Retrieves relevant chunks using **hybrid search**: BM25 (keywords) + vector search (meaning)
4. Passes the top chunks to a small local LLM, which answers only from that context
5. Evaluates the answers in LangSmith, with another small LLM acting as the judge

## How it works

| Part | What I used |
|---|---|
| Chunking | `RecursiveCharacterTextSplitter` (size 500, overlap 50) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | Chroma, with MMR retrieval (k=5, fetch_k=10) |
| Keyword search | BM25 (k=5), with stop words removed |
| Hybrid | LangChain `EnsembleRetriever`, weights 0.5 / 0.5, top 5 chunks kept |
| Generator | `Qwen2.5-0.5B-Instruct` (4-bit quantized) |
| Judge | `Qwen2.5-1.5B-Instruct` (YES/NO on semantic match) |
| Evaluation | LangSmith dataset + custom evaluator |

## Why hybrid?

Vector search is great at meaning, but it can miss exact terms like "BM25" or "CRAG". BM25 is the opposite: great at exact words, blind to meaning. Using both covers each one's weak spot.

## Results

I ran the same questions through both setups and compared the judge's scores in LangSmith.

| Setup | Score |
|---|---|
| Vector search only | ___ |
| Hybrid (BM25 + vector) | ___ |

**What I noticed:** ___ (e.g. which questions improved, what still fails)

## How to run it

1. Open the notebook in Google Colab and switch to a GPU runtime
2. Upload `rag.txt` to `/content/`
3. Get a LangSmith API key and save it in Colab **Secrets** (the key icon in the left sidebar) as `LANGSMITH_API_KEY`, with notebook access turned on
4. Run all cells from top to bottom
5. Type a question when prompted, then check the LangSmith dashboard for evaluation results

## Things I learned along the way

- Small instruct models need the **chat template**. Feeding them a raw string made them ramble and echo the context.
- Use the question passed into the function, not a global variable. Otherwise the evaluation answers the wrong question and the scores mean nothing.
- Build BM25 from the **full** document chunks, not from one query's results.
- A 3-question test set is tiny. Next I want to add more questions.

## What's next

- Add **reranking** on top of hybrid search
- Grow the evaluation dataset (8-10+ questions)
- Try a bigger generator or judge model to see how much model size matters

## Files

- `rag_hybrid_search.ipynb`: the full notebook
- `rag.txt`: the knowledge base the system answers from
