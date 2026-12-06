from __future__ import annotations

import argparse
import re
from pathlib import Path

import cairosvg


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the canonical standalone Figure 1A HTML to SVG, PDF and PNG.")
    parser.add_argument("--html", required=True, type=Path, help="Standalone HTML containing one inline SVG.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stem", default="figure_1a")
    parser.add_argument("--png-width", default=2280, type=int)
    args = parser.parse_args()

    document = args.html.read_text(encoding="utf-8-sig")
    matches = re.findall(r"<svg\b.*?</svg>", document, flags=re.IGNORECASE | re.DOTALL)
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one inline SVG in {args.html}; found {len(matches)}.")
    svg = matches[0]
    refs = re.findall(r"\b(?:src|href|xlink:href)\s*=\s*['\"]([^'\"]+)", svg, flags=re.IGNORECASE)
    external = [ref for ref in refs if not ref.startswith(("data:", "#"))]
    if external:
        raise SystemExit(f"SVG contains external resources: {external}")
    if "viewBox" not in svg and "viewbox" not in svg:
        raise SystemExit("SVG must define a viewBox for faithful rendering.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    svg_bytes = svg.encode("utf-8")
    (args.output_dir / f"{args.stem}.svg").write_bytes(svg_bytes)
    cairosvg.svg2pdf(bytestring=svg_bytes, write_to=str(args.output_dir / f"{args.stem}.pdf"))
    cairosvg.svg2png(
        bytestring=svg_bytes,
        write_to=str(args.output_dir / f"{args.stem}.png"),
        output_width=args.png_width,
    )
    print(f"Rendered {args.stem}: SVG, PDF, PNG ({args.png_width}px wide)")


if __name__ == "__main__":
    main()
