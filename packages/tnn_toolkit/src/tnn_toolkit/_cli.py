"""Command-line interface for ``tnn-toolkit`` (``python -m tnn_toolkit info --json``)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from ._manifest import manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m tnn_toolkit`` and ``tnn-toolkit``."""
    parser = argparse.ArgumentParser(
        prog="tnn-toolkit",
        description="TNN Monograph v10 Toolkit CLI (5-gate sanity, white-box GeoNet, SE(3) cartridges, CMA-ES healing, nonlinear erasure, BFP16 ledger, rescue hooks, hardware shields).",
    )
    sub = parser.add_subparsers(dest="command")

    info_p = sub.add_parser("info", help="Print package capabilities, API manifest, and Three-Boundary Law.")
    info_p.add_argument("--json", action="store_true", dest="as_json", help="Emit compact machine-readable JSON.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    data = manifest()

    if args.command in (None, "info"):
        if getattr(args, "as_json", False):
            print(json.dumps(data, indent=2, ensure_ascii=True))
            return 0
        print(f"{data['package']} v{data['version']} ({data['monograph_version']})")
        print(f"Dependencies: {', '.join(data['core_dependencies'])}")
        print("Modules:")
        for mod_name, mod_info in data["modules"].items():
            api_names = ", ".join(a["name"] for a in mod_info["apis"])
            print(f"  - {mod_name}: {api_names}")
        print("Tip: run `python -m tnn_toolkit info --json` for full machine-readable API & boundary specs.")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
