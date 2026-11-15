"""search_docs: semantic search over the local index."""

from __future__ import annotations

from jarvis.llm.base import ToolSpec
from jarvis.rag.store import VectorStore
from jarvis.tools.base import Effect, Tool, ToolContext

DOC_TYPES = ["circular", "scholarship", "opportunity", "other"]


def make_search_tool(store: VectorStore, max_distance: float | None) -> Tool:
    spec = ToolSpec(
        name="search_docs",
        description="Search indexed VTU circulars, scholarship pages and opportunities. "
        "Returns numbered passages; cite them as [n].",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2, "maxLength": 500},
                "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                "doc_type": {"type": "string", "enum": DOC_TYPES},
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
        return {"results": results} if results else {"results": [], "note": "no relevant documents"}

    return Tool(spec, Effect.READ, run)
