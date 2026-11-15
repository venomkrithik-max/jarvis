"""Command line: `jarvis ingest | ask | fetch | stats`."""

from __future__ import annotations

import argparse
import logging
import sys

from jarvis.config import Settings


def _store(settings: Settings):
    from jarvis.rag.embeddings import get_embedder
    from jarvis.rag.store import VectorStore

    return VectorStore(settings.chroma_dir, get_embedder(settings.embedder), settings.collection)


def cmd_ingest(args, settings: Settings) -> int:
    from jarvis.ingest.pipeline import ingest_dir

    raw = settings.raw_dir
    if not raw.exists():
        print(f"{raw} does not exist. Put downloaded PDFs/HTML/TXT there first.")
        return 1
    store = _store(settings)
    if args.reset:
        store.reset()
    s = ingest_dir(raw, store, settings.chunk_size, settings.chunk_overlap, prune=not args.no_prune)
    print(
        f"added={len(s.added)} updated={len(s.updated)} unchanged={len(s.unchanged)} "
        f"removed={len(s.removed)} failed={len(s.failed)} chunks_written={s.chunks_written}"
    )
    print(f"collection now holds {store.count()} chunks")
    for rel, err in s.failed.items():
        print(f"  FAILED {rel}: {err}")
    return 1 if s.failed else 0


def cmd_ask(args, settings: Settings) -> int:
    from jarvis.llm import get_provider
    from jarvis.rag.answer import answer_question

    ans = answer_question(
        args.question,
        _store(settings),
        get_provider(settings.llm_provider),
        k=args.k,
        max_distance=settings.max_distance,
    )
    print(ans.text)
    if ans.citations:
        print("\nSources:")
        for c in ans.citations:
            print("  " + c.label())
    if args.debug:
        print("\nRetrieved:")
        for h in ans.hits:
            print(f"  d={h.distance:.3f}  {h.id}")
    return 0


def cmd_fetch(args, settings: Settings) -> int:
    from jarvis.ingest.fetch import FetchRefusedError, fetch_to_raw

    try:
        path = fetch_to_raw(args.url, settings.raw_dir, doc_type=args.doc_type, title=args.title)
    except FetchRefusedError as exc:
        print(f"Refused: {exc}")
        return 2
    print(f"Saved {path} (run `jarvis ingest` next)")
    return 0


def cmd_stats(args, settings: Settings) -> int:
    store = _store(settings)
    sources = store.source_hashes()
    print(f"{store.count()} chunks from {len(sources)} sources (embedder={store.embedder.name})")
    for s in sorted(sources):
        print(f"  {s}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="Student Ops Copilot")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="index everything in data/raw/")
    p.add_argument("--reset", action="store_true", help="drop the collection first")
    p.add_argument("--no-prune", action="store_true", help="keep chunks of deleted files")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--debug", action="store_true", help="show retrieved chunks + distances")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("fetch", help="download one URL into data/raw/ (robots.txt-aware)")
    p.add_argument("url")
    p.add_argument(
        "--doc-type", default="other", choices=["circular", "scholarship", "opportunity", "other"]
    )
    p.add_argument("--title", default="")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("stats", help="show what is indexed")
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return args.func(args, Settings.from_env())


if __name__ == "__main__":
    sys.exit(main())
