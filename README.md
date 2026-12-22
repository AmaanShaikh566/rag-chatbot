# rag-chatbot

A simple **RAG (Retrieval-Augmented Generation)** chatbot in Python.
It runs fully on your own machine with [Ollama](https://ollama.com): no API keys, no cloud.

## How it works

```
 your documents ──► split into chunks ──► embed each chunk ──► save in an index
                                                                     │
 your question ──► embed the question ──► find the closest chunks ◄──┘
                                                │
                     question + those chunks ──► LLM ──► answer
```

## Setup

```bash
uv sync
ollama pull qwen2:7b
ollama pull nomic-embed-text
```

## Usage

Put the documents you want to chat with (`.md` or `.txt`) in `data/`, then build the index:

```bash
uv run build_index.py
```

This splits every document into chunks, embeds them with `nomic-embed-text` and saves the result in `index/`. Run it again whenever the documents change.

To see which chunks best match a question:

```bash
uv run search.py "How many days of leave do I get?"
```

Ollama must be running for both commands.

## Project layout

| File | What it does |
|---|---|
| `loader.py` | Loads documents from `data/` and splits them into chunks |
| `embedder.py` | Turns text into embedding vectors with Ollama |
| `vector_store.py` | Saves, loads and searches the index (`index/embeddings.npy` + `index/chunks.json`) |
| `build_index.py` | Runs the whole indexing pipeline |
| `search.py` | Finds the chunks closest to a question |
