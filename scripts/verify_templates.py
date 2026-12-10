#!/usr/bin/env python3
"""Check downloaded brain template files. Exit code 0 only when every file matches."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.template_resources import verify_templates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data/templates", help="folder holding the template files")
    report = verify_templates(parser.parse_args().dir)
    print(json.dumps(report, indent=2))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
