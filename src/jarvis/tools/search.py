"""search_docs: semantic search over the local index."""

from __future__ import annotations

from jarvis.llm.base import ToolSpec
from jarvis.rag.store import VectorStore
from jarvis.tools.base import Effect, Tool, ToolContext

DOC_TYPES = ["circular", "scholarship", "opportunity", "other"]


def make_search_tool(store: VectorStore, max_distance: float | None) -> Tool:
    spec = ToolSpec(
        name="search_docs",
        description="Search the locally indexed VTU circulars, scholarship pages and "
        "opportunity notices. Returns the most relevant passages, each numbered [n] with its "
        "title, URL and page, so answers can cite them.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 500,
                    "description": "What to look for, in natural language "
                    "(e.g. 'exam fee last date', 'merit scholarship income limit').",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 5,
                    "description": "Maximum number of passages to return (1-10).",
                },
                "doc_type": {
                    "type": "string",
                    "enum": DOC_TYPES,
                    "description": "Optional filter: only search this kind of document.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    def run(args: dict, ctx: ToolContext) -> dict:
        where = {"doc_type": args["doc_type"]} if args.get("doc_type") else None
        hits = store.query(args["query"], k=args["k"], where=where)
        if max_distance is not None:
            hits = [h for h in hits if h.distance <= max_distance]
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
            return {
                "results": [],
                "found": False,
                "message": f"No relevant documents found for {args['query']!r}. Try other "
                "keywords, or add documents to data/raw/ and run `jarvis ingest`.",
            }
        return {"results": results}

    return Tool(spec, Effect.READ, run)
