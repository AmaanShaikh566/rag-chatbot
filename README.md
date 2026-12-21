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

Put the documents you want to chat with in `data/`.
