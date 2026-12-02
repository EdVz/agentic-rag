"""Backward-compatible launcher. Prefer ``uv run agentic-rag --help``."""

from agentic_rag.cli import main


if __name__ == "__main__":
    main()
