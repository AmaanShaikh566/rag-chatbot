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

Put the documents you want to chat with (`.pdf`, `.md` or `.txt`) in `data/`, then build the index:

```bash
uv run build_index.py
```

This splits every document into chunks, embeds them with `nomic-embed-text` and saves the result in `index/`. Run it again whenever the documents change.

Scanned PDFs (pictures of pages) and PDFs that need a password are skipped with a warning.

Git ignores everything in `data/` except the sample handbook, so your own documents are not committed.

Then start chatting:

```bash
uv run chat.py
```

```
You: How many days of leave do full-time staff get?
Bot: Full-time staff get 20 days of paid leave per year.

You: And part-time?
Bot: Part-time staff get leave in proportion to the hours they work.
```

Answers come only from your documents. If they don't contain the answer, the bot says it doesn't know. Type `exit` to quit.

To see which chunks best match a question, without generating an answer:

```bash
uv run search.py "How many days of leave do I get?"
```

Ollama must be running for all of these commands.

## Project layout

| File | What it does |
|---|---|
| `loader.py` | Loads documents from `data/` and splits them into chunks |
| `embedder.py` | Turns text into embedding vectors with Ollama |
| `vector_store.py` | Saves, loads and searches the index (`index/embeddings.npy` + `index/chunks.json`) |
| `build_index.py` | Runs the whole indexing pipeline |
| `search.py` | Finds the chunks closest to a question |
| `generator.py` | Writes the answer from those chunks with `qwen2:7b` |
| `chat.py` | The chat loop in the terminal |
