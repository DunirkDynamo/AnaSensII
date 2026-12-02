"""Inspect raw tags in a .pssession file before extraction filtering.

This script parses the source payload using the same parser classes used by
pssession_to_json.py, then walks the full parsed object and reports key paths.

Usage examples:
python inspect_pssession_tags.py --input NR20260108_s2-s5-s7-s8DNA_Exp3.pssession
python inspect_pssession_tags.py --input C:/Data/sample.pssession --output report.txt
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from pssession_to_json import SessionParser, SessionTextReader


def _walk_paths(node: Any, counter: Counter[str], prefix: str = "") -> None:
    """Recursively collect key paths from dict/list payloads."""
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            counter[path] += 1
            _walk_paths(value, counter, path)
        return

    if isinstance(node, list):
        list_path = f"{prefix}[]" if prefix else "[]"
        counter[list_path] += 1
        for item in node:
            _walk_paths(item, counter, list_path)


def _load_parsed_payload(source_path: Path) -> Any:
    """Parse a pssession file into Python objects using project parser logic."""
    reader = SessionTextReader()
    parser = SessionParser()

    raw_text = reader.read_text(source_path)
    try:
        return parser.parse(raw_text)
    except Exception:
        first_line = reader.read_first_line_utf16_style(source_path)
        return parser.parse_module_style(first_line)


def _default_output_path(source_path: Path) -> Path:
    stem = source_path.stem
    return source_path.with_name(f"{stem}_tag_inventory.txt")


def _build_report(parsed: Any, counter: Counter[str]) -> str:
    """Render a readable report with full and filtered path sections."""
    lines: list[str] = []

    if isinstance(parsed, dict):
        lines.append("Top-level keys:")
        for key in parsed.keys():
            lines.append(f"- {key}")
    else:
        lines.append(f"Top-level type: {type(parsed).__name__}")
    lines.append("")

    measurement_list = None
    if isinstance(parsed, dict):
        measurement_list = parsed.get("measurements", parsed.get("Measurements"))

    if isinstance(measurement_list, list):
        lines.append(f"Measurement count: {len(measurement_list)}")
    else:
        lines.append("Measurement count: unavailable")
    lines.append("")

    lines.append("All key paths (count<TAB>path):")
    for path in sorted(counter.keys()):
        lines.append(f"{counter[path]}\t{path}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw tags in a .pssession file.")
    parser.add_argument("--input", required=True, help="Path to .pssession file")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output report path; defaults to <input_stem>_tag_inventory.txt",
    )
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    parsed = _load_parsed_payload(input_path)

    counter: Counter[str] = Counter()
    _walk_paths(parsed, counter)

    output_path = Path(args.output).expanduser().resolve() if args.output else _default_output_path(input_path)
    report = _build_report(parsed, counter)
    output_path.write_text(report, encoding="utf-8")

    print(f"Wrote report: {output_path}")


if __name__ == "__main__":
    main()
