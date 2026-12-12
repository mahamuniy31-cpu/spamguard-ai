"""Generate a crisp SPAMGUARD AI shield logo PNG using Pillow."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo.png"


def create_logo(output_path: Path = OUTPUT_PATH, size: int = 512) -> Path:
    """Create a dark-navy / purple-blue gradient shield logo with a verified checkmark."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Render at 2x for crisp anti-aliasing, then downsample
    canvas_size = size * 2
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer dark-navy circular badge with purple-blue rim
    pad = 48
    draw.ellipse(
        (pad, pad, canvas_size - pad, canvas_size - pad),
        fill=(11, 17, 32, 255),
        outline=(124, 58, 237, 255),
        width=22,
    )

    # Inner glowing blue ring
    pad2 = 88
    draw.ellipse(
        (pad2, pad2, canvas_size - pad2, canvas_size - pad2),
        outline=(59, 130, 246, 165),
        width=10,
    )

    # Shield polygon
    cx = canvas_size // 2
    shield_pts = [
        (cx, 170),
        (cx + 240, 255),
        (cx + 210, 540),
        (cx, 815),
        (cx - 210, 540),
        (cx - 240, 255),
    ]
    draw.polygon(shield_pts, fill=(30, 41, 82, 245), outline=(167, 139, 250, 255))

    # Inner shield highlight
    inner_pts = [
        (cx, 215),
        (cx + 195, 285),
        (cx + 170, 520),
        (cx, 755),
        (cx - 170, 520),
        (cx - 195, 285),
    ]
    draw.polygon(inner_pts, fill=(49, 46, 129, 220), outline=(96, 165, 250, 210))

    # Checkmark inside shield
    check_pts = [
        (cx - 105, 485),
        (cx - 25, 570),
        (cx + 120, 390),
    ]
    draw.line(check_pts, fill=(110, 231, 183, 255), width=42, joint="curve")

    final_img = img.resize((size, size), Image.Resampling.LANCZOS)
    final_img.save(output_path, format="PNG")
    return output_path


if __name__ == "__main__":
    path = create_logo()
    print(f"Logo generated at {path}")
