"""search_docs: semantic search over the local index."""

from __future__ import annotations

from collections.abc import Callable

from jarvis.llm.base import ToolSpec
from jarvis.rag.store import Hit, VectorStore
from jarvis.tools.base import Effect, Tool, ToolContext


def make_search_tool(store: VectorStore, max_distance: float | None,
                     allow: Callable[[Hit], bool] | None = None) -> Tool:  # fmt: skip
    """`allow`, when given, drops passages it rejects before the model sees them (with
    JARVIS_DOCS_PROVIDER=auto: private notes never reach a cloud model through this tool)."""
    spec = ToolSpec(
        name="search_docs",
        description="Search the user's own notes and documents (Markdown, text, saved web "
        "pages and PDFs), indexed locally. Returns the most relevant passages, each numbered [n] "
        "with its title, file, URL and page, so answers can cite them.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 500,
                    "description": "What to look for, in natural language "
                    "(e.g. 'warmup steps in the Veritas run', 'notes on attention heads').",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 5,
                    "description": "Maximum number of passages to return (1-10).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    def run(args: dict, ctx: ToolContext) -> dict:
        hits = store.query(args["query"], k=args["k"])
        if max_distance is not None:
            hits = [h for h in hits if h.distance <= max_distance]
        withheld = 0
        if allow is not None:
            kept = [h for h in hits if allow(h)]
            withheld, hits = len(hits) - len(kept), kept
        results = [
            {
                "n": ctx.ledger.cite(h),
                "title": h.metadata.get("title", ""),
                "where": h.metadata.get("url") or h.metadata.get("source", ""),
                **({"page": h.metadata["page"]} if h.metadata.get("page") else {}),
                "text": h.text,
            }
            for h in hits
        ]
        if not results:
            if withheld:
                return {
                    "results": [],
                    "found": False,
                    "message": "The matching passages are in private notes, which only the "
                    "local model may read. Reply exactly with the not-found sentence.",
                }
            return {
                "results": [],
                "found": False,
                "message": f"No relevant documents found for {args['query']!r}. Try other "
                "keywords, or add files to your notes folder and run `jarvis ingest`.",
            }
        return {"results": results}

    return Tool(spec, Effect.READ, run)
