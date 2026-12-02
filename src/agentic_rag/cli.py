"""Command-line entry points for querying, ingesting, and visualizing the app."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from agentic_rag.config import get_settings
from agentic_rag.ingestion import ingest_documents
from agentic_rag.workflow import build_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrective RAG example")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Ask the RAG workflow a question")
    ask_parser.add_argument("question", help="Question to answer")

    ingest_parser = subparsers.add_parser(
        "ingest", help="Fetch source pages and upsert them into Chroma"
    )
    ingest_parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the current collection before ingesting",
    )

    draw_parser = subparsers.add_parser("draw", help="Export a Mermaid PNG of the graph")
    draw_parser.add_argument("--output", default="graph.png", help="Output PNG path")
    return parser.parse_args()


def main() -> None:
    """Run the selected command without doing work merely because a module imports."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    settings = get_settings()

    if args.command == "ingest":
        count = ingest_documents(settings, reset=args.reset)
        print(f"Indexed {count} chunks in '{settings.collection_name}'.")
        return

    graph = build_graph(settings)
    if args.command == "draw":
        output = Path(args.output)
        graph.get_graph().draw_mermaid_png(output_file_path=str(output))
        print(f"Wrote {output}.")
        return

    result = graph.invoke({"question": args.question})
    print(result["generation"])
