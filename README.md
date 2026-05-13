## Memory-Agent

Memory-aware agent runtime with persistent chat history, vector memory, and semantic tool retrieval. It supports long-horizon conversations, context compaction with summaries, and on-demand summary expansion.

### Features

- Conversational, knowledge base, workflow, entity, summary, and tool-log memory
- Semantic toolbox retrieval to keep prompts lean
- Auto-summarization when context grows large
- JIT summary expansion via `expand_summary`
- Tavily search and arXiv ingestion tools for durable knowledge

### Quickstart

1) Set environment variables in `.env`:

```bash
OPENAI_API_KEY=your-key
TAVILY_API_KEY=your-key
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=memory_db
```

2) Run the CLI:

```bash
uv run python -m src.cli chat
```

### CLI Usage

```bash
uv run python -m src.cli chat
uv run python -m src.cli ask "Summarize the last conversation" --thread-id demo
uv run python -m src.cli tools "find arxiv papers" --k 5
```

### Make Targets

```bash
make cli-chat
make cli-ask q="hello"
make cli-tools q="search papers"
```
