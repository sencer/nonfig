"""Command-line entrypoint for nonfig script files."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from nonfig import script


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="nonfig",
    description="Inspect and run Python files that call nonfig.script.run(...).",
  )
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

  run = subparsers.add_parser(
    "run",
    help="Run a nonfig script.",
    description="Run a nonfig script. Override fields with key=value; "
    + "nested fields use dots (opt.lr=0.001).",
  )
  run.add_argument("script_path")
  run.add_argument(
    "--config", default=None, help="JSON, TOML, or YAML file with config values."
  )
  run.add_argument(
    "--search-config",
    default=None,
    help="JSON, TOML, or YAML file with search overrides.",
  )
  run.add_argument("overrides", nargs="*", help="key=value config overrides.")

  return parser


def main(argv: list[str] | None = None) -> Any:
  parser = build_parser()
  args = parser.parse_args(argv)
  # Only nonfig's own load errors: anything the script raises keeps its traceback.
  try:
    spec = script.load(args.script_path)
  except (script.ScriptNotFoundError, script.ScriptLoadError) as error:
    parser.exit(2, f"nonfig: error: {error}\n")

  if args.command == "help-config":
    sys.stdout.write(script.describe_config(spec))
    return None

  if args.command == "dump":
    return script.main(spec, ["dump", *(["--compact"] if args.compact else [])])

  script_argv = ["run"]
  if args.config is not None:
    script_argv += ["--config", args.config]
  if args.search_config is not None:
    script_argv += ["--search-config", args.search_config]
  return script.main(spec, [*script_argv, *args.overrides])


if __name__ == "__main__":
  main()
