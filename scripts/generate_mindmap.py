from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT_PATH = Path("outputs/mindmap_fire_paper.png")
WIDTH = 1800
HEIGHT = 1200
BG = "#f7f1e8"
NODE_FILL = "#fffaf2"
NODE_OUTLINE = "#2b2b2b"
ROOT_FILL = "#d96c3d"
ROOT_TEXT = "#ffffff"
LINE = "#57463a"
ACCENT = "#2f6f62"
TEXT = "#1d1d1d"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\calibrib.ttf",
                r"C:\Windows\Fonts\bahnschrift.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\calibri.ttf",
                r"C:\Windows\Fonts\bahnschrift.ttf",
            ]
        )

    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_text(text: str, font: ImageFont.ImageFont, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = []
    dummy_img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy_img)

    for word in words:
        trial = " ".join(current + [word]).strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def draw_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    items: list[str],
    title_font: ImageFont.ImageFont,
    body_font: ImageFont.ImageFont,
    fill: str = NODE_FILL,
    title_fill: str = ACCENT,
    text_fill: str = TEXT,
) -> None:
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=24, fill=fill, outline=NODE_OUTLINE, width=3)

    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_h = title_bbox[3] - title_bbox[1]
    draw.rounded_rectangle((x1 + 16, y1 + 14, x2 - 16, y1 + 26 + title_h), radius=18, fill=title_fill)
    draw.text((x1 + 28, y1 + 18), title, font=title_font, fill="#ffffff")

    cursor_y = y1 + 58 + title_h
    for item in items:
        wrapped = wrap_text(item, body_font, width=(x2 - x1 - 58))
        for i, line in enumerate(wrapped):
            prefix = "- " if i == 0 else "  "
            draw.text((x1 + 26, cursor_y), prefix + line, font=body_font, fill=text_fill)
            line_bbox = draw.textbbox((0, 0), line, font=body_font)
            cursor_y += (line_bbox[3] - line_bbox[1]) + 8
        cursor_y += 8


def connect(draw: ImageDraw.ImageDraw, a: tuple[int, int], b: tuple[int, int]) -> None:
    mid_x = (a[0] + b[0]) // 2
    draw.line([a, (mid_x, a[1]), (mid_x, b[1]), b], fill=LINE, width=5)
    r = 6
    draw.ellipse((b[0] - r, b[1] - r, b[0] + r, b[1] + r), fill=LINE)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)

    root_font = load_font(34, bold=True)
    title_font = load_font(24, bold=True)
    body_font = load_font(19, bold=False)

    root_box = (640, 470, 1160, 650)
    draw.rounded_rectangle(root_box, radius=34, fill=ROOT_FILL, outline=NODE_OUTLINE, width=4)
    root_title = "FIRE / SMOKE DETECTION"
    root_sub = "YOLO + Florence2 in enclosed parking areas"
    rb1 = draw.textbbox((0, 0), root_title, font=root_font)
    rb2 = draw.textbbox((0, 0), root_sub, font=title_font)
    draw.text(((WIDTH - (rb1[2] - rb1[0])) / 2, 515), root_title, font=root_font, fill=ROOT_TEXT)
    draw.text(((WIDTH - (rb2[2] - rb2[0])) / 2, 570), root_sub, font=title_font, fill=ROOT_TEXT)

    nodes = [
        {
            "box": (70, 100, 500, 330),
            "title": "1. Problem",
            "items": [
                "CCTV monitoring in indoor and underground parking areas",
                "Need early detection of fire and smoke",
                "Goal: fast response, robust detection, fewer false alarms",
            ],
        },
        {
            "box": (70, 430, 500, 760),
            "title": "2. Limits of Plain YOLO",
            "items": [
                "Hard to separate ambiguous fire and smoke boundaries",
                "Not enough real parking-lot fire data",
                "Bounding-box mAP does not fully reflect operational success",
            ],
        },
        {
            "box": (70, 860, 500, 1120),
            "title": "3. Synthetic Data",
            "items": [
                "Stable Diffusion inpainting",
                "ControlNet edges + vehicle mask",
                "Poisson blending for more realistic composition",
            ],
        },
        {
            "box": (1300, 80, 1730, 350),
            "title": "4. Models",
            "items": [
                "YOLOv8s: detects fire and smoke with bounding boxes",
                "Florence2: validates scene context with language reasoning",
                "Current project setup: pretrained YOLO + Florence-2-base",
            ],
        },
        {
            "box": (1300, 410, 1730, 790),
            "title": "5. Real-Time Inference",
            "items": [
                "CCTV frame -> ask VLM whether fire or smoke is present",
                "If yes: lower YOLO confidence from tau_init to tau_mod",
                "YOLO detection + VLM confirmation -> trigger alert",
            ],
        },
        {
            "box": (1300, 860, 1730, 1120),
            "title": "6. Evaluation and Outcome",
            "items": [
                "Uses per-image binary detection success",
                "Measures Precision, Recall, F1, and AP",
                "Paper reports YOLO + VLM outperforming YOLO alone",
            ],
        },
    ]

    for node in nodes:
        draw_box(
            draw,
            node["box"],
            node["title"],
            node["items"],
            title_font=title_font,
            body_font=body_font,
        )

    root_left = (root_box[0], (root_box[1] + root_box[3]) // 2)
    root_right = (root_box[2], (root_box[1] + root_box[3]) // 2)

    for node in nodes[:3]:
        box = node["box"]
        target = (box[2], (box[1] + box[3]) // 2)
        connect(draw, root_left, target)

    for node in nodes[3:]:
        box = node["box"]
        target = (box[0], (box[1] + box[3]) // 2)
        connect(draw, root_right, target)
    img.save(OUT_PATH)


if __name__ == "__main__":
    main()
