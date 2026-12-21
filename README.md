# rag-chatbot

A simple **RAG (Retrieval-Augmented Generation)** chatbot, built step by step in Python as a learning project.
It runs fully on your own machine with [Ollama](https://ollama.com): no API keys, no cloud.

## How it works

```
 your documents ──► split into chunks ──► embed each chunk ──► save in an index
                                                                     │
 your question ──► embed the question ──► find the closest chunks ◄──┘
                                                │
                     question + those chunks ──► LLM ──► answer
```

## Roadmap

- [x] Step 0: project setup
- [ ] Step 1: load documents and split them into chunks
- [ ] Step 2: turn chunks into embeddings with Ollama
- [ ] Step 3: search: find the chunks closest to a question
- [ ] Step 4: generate an answer with the LLM
- [ ] Step 5: a chat loop in the terminal

## Setup

```bash
uv sync
ollama pull qwen2:7b
ollama pull nomic-embed-text
```
