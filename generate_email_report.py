"""Generate an HTML dashboard for email image segmentation results.

The report shows, for each image:
1) Original image
2) Color mask
3) Overlay blend
4) Class coverage cards with percentages
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from utils.utils import COLORS, LABEL_NAMES


ROOT = Path(__file__).resolve().parent
EMAIL_DIR = ROOT / "email"
OUTPUT_DIR = ROOT / "runs" / "email_outputs"
REPORT_PATH = OUTPUT_DIR / "report.html"


def image_to_data_uri(image_path: Path) -> str:
    """Convert an image file to a base64 data URI for portable HTML output."""
    suffix = image_path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else "png"
    with image_path.open("rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def mask_to_color_data_uri(mask_path: Path) -> str:
    """Render a class-index mask into a color image and return as data URI."""
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        # If the mask was saved as RGB for any reason, use the first channel.
        mask = mask[:, :, 0]

    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    rgb_colors = []
    for hex_color in COLORS:
        hex_color = hex_color.lstrip("#")
        rgb_colors.append(tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4)))

    for idx, rgb in enumerate(rgb_colors):
        color_mask[mask == idx] = rgb

    image = Image.fromarray(color_mask)
    buf = BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def class_coverage(mask_path: Path) -> list[tuple[str, str, float]]:
    """Compute per-class pixel percentage for the predicted mask."""
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    total = float(mask.size)
    result: list[tuple[str, str, float]] = []
    for idx, class_name in enumerate(LABEL_NAMES):
        pct = (mask == idx).sum() * 100.0 / total
        if pct > 0:
            result.append((class_name, COLORS[idx], pct))

    result.sort(key=lambda x: x[2], reverse=True)
    return result


def build_report() -> None:
    """Generate the HTML report file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    originals = sorted(
        [p for p in EMAIL_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}],
        key=lambda p: p.name,
    )

    sections: list[str] = []
    for original in originals:
        stem = original.stem
        mask_path = OUTPUT_DIR / f"{stem}_mask.png"
        overlay_path = OUTPUT_DIR / f"{stem}_overlay.png"

        if not mask_path.exists() or not overlay_path.exists():
            continue

        original_uri = image_to_data_uri(original)
        mask_uri = mask_to_color_data_uri(mask_path)
        overlay_uri = image_to_data_uri(overlay_path)

        coverage_cards = []
        for class_name, color, pct in class_coverage(mask_path):
            coverage_cards.append(
                f"""
                <div class=\"coverage-card\">
                  <div class=\"dot\" style=\"background:{color};\"></div>
                  <div class=\"class-name\">{class_name}</div>
                  <div class=\"class-pct\">{pct:.1f}%</div>
                </div>
                """
            )

        sections.append(
            f"""
            <section class=\"panel\">
              <h2>Image {stem}</h2>
              <div class=\"triple\">
                <div class=\"image-card\">
                  <h3>Original Image</h3>
                  <img src=\"{original_uri}\" alt=\"Original {stem}\" />
                </div>
                <div class=\"image-card\">
                  <h3>Color Mask</h3>
                  <img src=\"{mask_uri}\" alt=\"Mask {stem}\" />
                </div>
                <div class=\"image-card\">
                  <h3>Overlay Blend</h3>
                  <img src=\"{overlay_uri}\" alt=\"Overlay {stem}\" />
                </div>
              </div>

              <h3 class=\"coverage-title\">Detected Class Coverage</h3>
              <div class=\"coverage-grid\">
                {''.join(coverage_cards)}
              </div>
            </section>
            """
        )

    html = f"""
<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Segmentation IOE Report</title>
  <style>
    :root {{
      --bg: #070b16;
      --panel: #0f1630;
      --panel2: #151f3f;
      --line: #27325f;
      --text: #e9f0ff;
      --muted: #aab6db;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Tahoma, sans-serif;
      color: var(--text);
      background: radial-gradient(circle at top left, #132041, var(--bg) 45%);
      padding: 22px;
    }}
    .wrap {{ max-width: 1400px; margin: 0 auto; }}
    h1 {{ margin: 0 0 16px; font-size: 28px; letter-spacing: 0.3px; }}
    .sub {{ color: var(--muted); margin-bottom: 22px; }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: 14px;
      background: linear-gradient(140deg, rgba(24,35,73,0.8), rgba(14,21,44,0.9));
      padding: 18px;
      margin-bottom: 20px;
      box-shadow: 0 8px 30px rgba(2, 7, 20, 0.45);
    }}
    .panel h2 {{ margin: 0 0 14px; font-size: 22px; }}
    .triple {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }}
    .image-card {{
      background: rgba(10, 15, 30, 0.65);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px;
    }}
    .image-card h3 {{ margin: 0 0 8px; font-size: 20px; text-align: center; }}
    .image-card img {{ width: 100%; border-radius: 8px; display: block; }}
    .coverage-title {{ margin: 18px 0 10px; font-size: 28px; }}
    .coverage-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
      gap: 10px;
    }}
    .coverage-card {{
      background: linear-gradient(150deg, rgba(33,45,84,0.85), rgba(21,29,57,0.9));
      border: 1px solid #33427a;
      border-radius: 12px;
      padding: 10px 12px 12px;
      min-height: 96px;
      text-align: center;
    }}
    .dot {{ width: 18px; height: 18px; border-radius: 5px; margin: 0 auto 8px; border: 1px solid rgba(255,255,255,0.35); }}
    .class-name {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; color: #ced8ff; }}
    .class-pct {{ margin-top: 6px; font-size: 36px; font-weight: 700; line-height: 1; }}
    @media (max-width: 1100px) {{
      .triple {{ grid-template-columns: 1fr; }}
      .class-pct {{ font-size: 28px; }}
      .coverage-title {{ font-size: 24px; }}
    }}
  </style>
</head>
<body>
  <div class=\"wrap\">
    <h1>Semantic Segmentation Report</h1>
    <div class=\"sub\">View: Original Image, Color Mask, Overlay Blend, and detected class coverage.</div>
    {''.join(sections)}
  </div>
</body>
</html>
"""

    REPORT_PATH.write_text(html, encoding="utf-8")
    print(f"Report generated: {REPORT_PATH}")


if __name__ == "__main__":
    build_report()
