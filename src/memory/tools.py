import json as json_lib
from datetime import datetime, timezone
from typing import Callable
from urllib.parse import urlparse

from tavily import TavilyClient
from langchain_community.retrievers import ArxivRetriever
from langchain_community.document_loaders import ArxivLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import settings
from src.memory.context_manager import summarise_context_window, summarize_conversation


def register_summary_tools(toolbox, memory_manager, llm_client) -> dict[str, Callable]:
    """Register summary expansion and summarization tools."""

    @toolbox.register_tool(augment=True)
    def expand_summary(summary_id: str, thread_id: str | None = None) -> str:
        """
        Expand a summary reference to retrieve original conversations.

        Use when you need more details from a [Summary ID: xxx] reference.
        Returns original messages in chronological order with timestamps.
        """
        summary_text = memory_manager.read_summary_memory(summary_id, thread_id=thread_id)
        original_conversations = memory_manager.read_conversations_by_summary_id(summary_id)
        return f"## Summary Context\n{summary_text}\n\n{original_conversations}"

    @toolbox.register_tool(augment=True)
    def summarize_and_store(text: str = "", thread_id: str | None = None) -> str:
        """
        Summarize long text or a thread, then store in summary memory.
        """
        if thread_id:
            result = summarize_conversation(thread_id, memory_manager, llm_client, model="gpt-5-mini")
        elif text:
            result = summarise_context_window(
                text,
                memory_manager,
                llm_client,
                model="gpt-5-mini",
            )
        else:
            return "Error: provide either text or thread_id"

        if result.get("status") == "nothing_to_summarize":
            return "Nothing to summarize"

        return f"Stored as [Summary ID: {result['id']}] {result['description']}"

    return {
        "expand_summary": expand_summary,
        "summarize_and_store": summarize_and_store,
    }


def register_common_tools(toolbox, memory_manager) -> dict[str, Callable]:
    """Register general-purpose tools used by the agent."""
    tools: dict[str, Callable] = {}

    @toolbox.register_tool(augment=True)
    def read_toolbox(query: str, k: int = 3) -> list[dict]:
        """
        Search the toolbox for functions that can help solve a problem.
        """
        return memory_manager.read_toolbox(query, k=k)

    tools["read_toolbox"] = read_toolbox

    @toolbox.register_tool(augment=True)
    def get_current_time(detailed: bool = False) -> str:
        """Return the current time as a formatted string."""
        if detailed:
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    tools["get_current_time"] = get_current_time

    tavily_client = TavilyClient(api_key=settings.TAVILY_API_KEY) if settings.TAVILY_API_KEY else None

    @toolbox.register_tool(augment=True)
    def search_tavily(query: str, max_results: int = 5) -> list[dict]:
        """Search the web and store results in knowledge base memory."""
        if not tavily_client:
            return [{"error": "TAVILY_API_KEY is not configured."}]

        response = tavily_client.search(query=query, max_results=max_results)
        results = response.get("results", [])

        for result in results:
            text = (
                f"Title: {result.get('title', '')}\n"
                f"Content: {result.get('content', '')}\n"
                f"URL: {result.get('url', '')}"
            )
            metadata = {
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "score": result.get("score", 0),
                "source_type": "tavily_search",
                "query": query,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            memory_manager.write_knowledge_base(text, metadata)

        return results

    tools["search_tavily"] = search_tavily

    arxiv_retriever = ArxivRetriever(
        load_max_docs=8,
        get_full_documents=False,
        doc_content_chars_max=4000,
    )

    def _arxiv_id_from_entry_id(entry_id: str) -> str:
        if not entry_id:
            return ""
        path = urlparse(entry_id).path
        return path.split("/abs/")[-1].strip("/")

    @toolbox.register_tool(augment=False)
    def arxiv_search_candidates(query: str, k: int = 5) -> str:
        """
        Search arXiv and return a JSON list of candidate papers with IDs + metadata.
        """
        docs = arxiv_retriever.invoke(query)
        candidates = []
        for doc in (docs or [])[:k]:
            meta = doc.metadata or {}
            entry_id = meta.get("Entry ID", "")
            candidates.append(
                {
                    "arxiv_id": _arxiv_id_from_entry_id(entry_id),
                    "entry_id": entry_id,
                    "title": meta.get("Title", ""),
                    "authors": meta.get("Authors", ""),
                    "published": str(meta.get("Published", "")),
                    "abstract": (doc.page_content or "")[:2500],
                }
            )
        return json_lib.dumps(candidates, ensure_ascii=True, indent=2)

    tools["arxiv_search_candidates"] = arxiv_search_candidates

    @toolbox.register_tool(augment=True)
    def fetch_and_save_paper_to_kb_db(
        arxiv_id: str,
        chunk_size: int = 1500,
        chunk_overlap: int = 200,
    ) -> str:
        """
        Fetch full arXiv paper text and store it as chunked records.
        """
        loader = ArxivLoader(
            query=arxiv_id,
            load_max_docs=1,
            doc_content_chars_max=None,
        )
        docs = loader.load()
        if not docs:
            return f"No documents found for arXiv id: {arxiv_id}"

        doc = docs[0]
        title = (
            doc.metadata.get("Title")
            or doc.metadata.get("title")
            or f"arXiv {arxiv_id}"
        )
        entry_id = doc.metadata.get("Entry ID") or doc.metadata.get("entry_id") or ""
        published = doc.metadata.get("Published") or doc.metadata.get("published") or ""
        authors = doc.metadata.get("Authors") or doc.metadata.get("authors") or ""

        full_text = doc.page_content or ""
        if not full_text.strip():
            return f"Loaded arXiv {arxiv_id} but extracted empty text."

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks = splitter.split_text(full_text)

        ts_utc = datetime.now(timezone.utc).isoformat()
        metadatas = []
        for idx, _ in enumerate(chunks):
            metadatas.append(
                {
                    "source": "arxiv",
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "entry_id": entry_id,
                    "published": str(published),
                    "authors": str(authors),
                    "chunk_id": idx,
                    "num_chunks": len(chunks),
                    "ingested_ts_utc": ts_utc,
                }
            )

        memory_manager.write_knowledge_base(chunks, metadatas)

        return (
            f"Saved arXiv {arxiv_id} to knowledge base: "
            f"{len(chunks)} chunks (title: {title})."
        )

    tools["fetch_and_save_paper_to_kb_db"] = fetch_and_save_paper_to_kb_db

    return tools
