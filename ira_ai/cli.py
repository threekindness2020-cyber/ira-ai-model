"""Command-line entry point for the Ira toolkit.

Examples::

    ira identity
    ira skills
    ira train --text data/corpus.txt --steps 1200
    ira chat-train --pairs data/chat/pairs.json --steps 600
"""
from __future__ import annotations

import argparse
import sys

VERSION = "0.2.0"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ira",
        description="Ira AI — inspect the agent, run its skill registry, or train a model.",
    )
    parser.add_argument("--version", action="version", version=f"ira {VERSION}")
    parser.add_argument(
        "command",
        nargs="?",
        choices=("identity", "skills", "train", "chat-train"),
        help="command to run (omit to show this help)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch to a stable command surface; training flags pass through unchanged."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not args:
        parser.print_help()
        return 0

    command = args[0]
    if command in ("-h", "--help", "--version"):
        parser.parse_args(args)
        return 0

    if command == "identity":
        if len(args) > 1:
            parser.error("'identity' does not accept extra arguments")
        from .identity import main as identity_main
        return identity_main()

    if command == "skills":
        if len(args) > 1:
            parser.error("'skills' does not accept extra arguments")
        from .skills import default_registry
        registry = default_registry()
        report = registry.report()
        print(f"{report['skills']} skills · {report['checks']} checks")
        for name in sorted(registry.skills):
            print(f"- {name}")
        return 0 if not report["failures"] else 1

    if command == "train":
        from .train import main as train_main
        return train_main(args[1:])

    if command == "chat-train":
        from .chat import main as chat_main
        return chat_main(args[1:])

    parser.error(f"unknown command: {command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
