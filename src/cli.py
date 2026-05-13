import argparse
import json as json_lib
import sys

from src.main import build_agent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Memory-aware agent CLI",
    )
    parser.add_argument(
        "--thread-id",
        default="local-cli",
        help="Thread id used for conversational memory.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model used by the agent.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    chat_parser = subparsers.add_parser("chat", help="Start an interactive chat session.")
    chat_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print tool execution status messages.",
    )

    ask_parser = subparsers.add_parser("ask", help="Send a single prompt and exit.")
    ask_parser.add_argument("prompt", help="Prompt to send to the agent.")
    ask_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print tool execution status messages.",
    )

    tools_parser = subparsers.add_parser("tools", help="List tools available for a query.")
    tools_parser.add_argument("query", help="Query to search the toolbox.")
    tools_parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of tools to return.",
    )

    return parser.parse_args()


def _build_agent(model_override: str | None):
    agent = build_agent()
    if model_override:
        agent.model = model_override
    return agent


def _interactive_chat(agent, thread_id: str, verbose: bool) -> int:
    print("Memory-aware agent CLI. Type 'exit' to quit.")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            return 0

        answer = agent.call(query, thread_id=thread_id, verbose=verbose)
        print(f"Agent: {answer}\n")


def _ask_once(agent, thread_id: str, prompt: str, verbose: bool) -> int:
    answer = agent.call(prompt, thread_id=thread_id, verbose=verbose)
    print(answer)
    return 0


def _list_tools(agent, query: str, k: int) -> int:
    tools = agent.memory_manager.read_toolbox(query, k=k)
    print(json_lib.dumps(tools, indent=2))
    return 0


def main() -> int:
    args = _parse_args()
    agent = _build_agent(args.model)

    if args.command == "chat":
        return _interactive_chat(agent, args.thread_id, args.verbose)
    if args.command == "ask":
        return _ask_once(agent, args.thread_id, args.prompt, args.verbose)
    if args.command == "tools":
        return _list_tools(agent, args.query, args.k)

    print("Unknown command.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
