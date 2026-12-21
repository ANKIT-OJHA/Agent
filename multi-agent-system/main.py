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
from llm import small_talk_reply


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent research system")
    parser.add_argument("topic", nargs="+", help="Topic to research")
    parser.add_argument(
        "-o", "--output", help="Also save the report to this markdown file"
    )
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=None,
        help="Max critic revision loops (default: env MAX_REVISIONS or 2)",
    )
    args = parser.parse_args()
    topic = " ".join(args.topic)

    # Greetings are conversation, not research topics.
    reply = small_talk_reply(topic)
    if reply:
        print(reply)
        return 0

    load_dotenv()  # read .env if present

    try:
        graph = build_graph(max_revisions=args.max_revisions)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Researching: {topic}\n")
    final_state: dict = {}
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
                print("Report drafted, sending to critic...")
            elif node == "critic":
                critique = changes.get("critique", {})
                print(
                    f"Critic verdict: {critique.get('verdict')} "
                    f"(score {critique.get('score')}/10)"
                )
                for issue in critique.get("issues", []):
                    print(f"  - {issue}")
                if critique.get("verdict") == "needs_revision":
                    print("Looping back for another research round...\n")

    report = final_state.get("report", "(no report generated)")
    print(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
        print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
