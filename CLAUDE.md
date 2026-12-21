# rag-chatbot

A simple local RAG chatbot in Python. Uses Ollama (`qwen2:7b` for answers, `nomic-embed-text` for embeddings) and `uv` for the project and dependencies. Run code with `uv run`.

## Git rules

- Never add `Co-Authored-By: Claude ...` lines to commit messages, and no "Generated with Claude Code" lines in pull requests. Only the user is the author.
- Keep commits few: one commit per finished feature, not one per small change. Group related changes together.
- Don't force-push. Fix mistakes with a new commit instead of rewriting history that is already on GitHub.

## README rules

- Describe what the project is and how to use it. Don't mention that it is being built step by step, or that it is a learning project.
