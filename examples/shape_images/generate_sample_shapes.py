"""Generate deterministic CPU-only geometric SVG shapes for `examples/shape_images`."""

from __future__ import annotations

from pathlib import Path

SHAPE_SVGS: dict[str, str] = {
    "batchA_frame0001_circle.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#181D26"/>
  <circle cx="240" cy="160" r="82" fill="#F8D458" stroke="#FFFFFF" stroke-width="4"/>
  <text x="24" y="36" fill="#F5F6F8" font-family="sans-serif" font-size="16" font-weight="bold">Item A01: Centered Circle</text>
</svg>""",
    "batchA_frame0002_square.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#181D26"/>
  <rect x="160" y="80" width="160" height="160" rx="8" fill="#93C5FD" stroke="#FFFFFF" stroke-width="4"/>
  <text x="24" y="36" fill="#F5F6F8" font-family="sans-serif" font-size="16" font-weight="bold">Item A02: Centered Square</text>
</svg>""",
    "batchB_frame0001_triangle.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#181D26"/>
  <polygon points="240,68 336,244 144,244" fill="#4ADE80" stroke="#FFFFFF" stroke-width="4"/>
  <text x="24" y="36" fill="#F5F6F8" font-family="sans-serif" font-size="16" font-weight="bold">Item B01: Equilateral Triangle</text>
</svg>""",
    "batchC_frame0001_blank.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#10141A"/>
  <rect x="80" y="70" width="320" height="180" rx="10" fill="none" stroke="#2C3342" stroke-width="2" stroke-dasharray="6,6"/>
  <text x="24" y="36" fill="#A4ABB8" font-family="sans-serif" font-size="16" font-weight="bold">Item C01: Empty Frame</text>
</svg>""",
}


def generate_shape_folder(base_dir: Path) -> Path:
    assets_dir = base_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for filename, svg_content in SHAPE_SVGS.items():
        (assets_dir / filename).write_text(svg_content.strip() + "\n", encoding="utf-8")
    return assets_dir


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    out = generate_shape_folder(here)
    print(f"Generated 4 geometric SVG files inside {out}")
