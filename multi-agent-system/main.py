"""CLI entry point.

Usage:
    python main.py "How does RAG work?"
    python main.py "LangGraph vs CrewAI" --output report.md
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from graph import build_graph


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent research system")
    parser.add_argument("topic", nargs="+", help="Topic to research")
    parser.add_argument(
        "-o", "--output", help="Also save the report to this markdown file"
    )
    args = parser.parse_args()
    topic = " ".join(args.topic)

    load_dotenv()  # read .env if present

    try:
        graph = build_graph()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Researching: {topic}\n")
    final_state: dict = {}
    # stream() yields each node's update as it finishes, so the user
    # sees progress instead of staring at a blank terminal.
    for update in graph.stream({"topic": topic, "messages": []}):
        for node, changes in update.items():
            final_state.update(changes)
            if node == "planner":
                print("Sub-questions:")
                for question in changes.get("sub_questions", []):
                    print(f"  - {question}")
            elif node == "researcher":
                print(f"\nCollected {len(changes.get('sources', []))} sources.")
            elif node == "synthesizer":
                print("Report ready.\n")

    report = final_state.get("report", "(no report generated)")
    print(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
        print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
