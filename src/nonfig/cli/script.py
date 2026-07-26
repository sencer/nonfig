"""Command-line entrypoint for nonfig script files."""

from __future__ import annotations

import argparse
import json
from typing import Any

from nonfig import script


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog="nonfig")
  subparsers = parser.add_subparsers(dest="command", required=True)

  dump = subparsers.add_parser("dump", help="Dump script config and search space.")
  dump.add_argument("script_path")
  dump.add_argument(
    "--compact", action="store_true", help="Output compact search JSON payload."
  )

  help_config = subparsers.add_parser(
    "help-config", help="Show script config fields and defaults."
  )
  help_config.add_argument("script_path")

  run = subparsers.add_parser("run", help="Run a nonfig script.")
  run.add_argument("script_path")
  run.add_argument("--config", default=None)
  run.add_argument("--search-config", default=None)
  run.add_argument("overrides", nargs="*")

  return parser


def main(argv: list[str] | None = None) -> Any:
  args = build_parser().parse_args(argv)
  spec = script.load(args.script_path)

  if args.command == "dump":
    print(
      json.dumps(
        script.dump_payload(spec, compact=args.compact), indent=2, sort_keys=True
      )
    )
    return None

  if args.command == "help-config":
    print(script.describe_config(spec), end="")
    return None

  overrides = (
    script.parse_key_value_overrides(args.overrides) if args.overrides else None
  )
  return script.execute(
    spec,
    config_path=args.config,
    search_config_path=args.search_config,
    config_overrides=overrides,
  )


if __name__ == "__main__":
  main()
