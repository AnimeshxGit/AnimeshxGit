"""
Animesh Mahasuar — Monochrome High-Detail ASCII GitHub Profile Generator
------------------------------------------------------------------------
Generates:
  - dark_mode.svg        (High-detail 132x82 B&W ASCII portrait + Neofetch terminal, GitHub Dark)
  - light_mode.svg       (High-detail 132x82 B&W ASCII portrait + Neofetch terminal, GitHub Light)
  - face_ascii_dark.txt  (High-detail pure plain-text ASCII portrait for dark terminals)
  - face_ascii_light.txt (High-detail pure plain-text ASCII portrait for light backgrounds)

Edit PROFILE_SECTIONS below and run:
    python generate_profile.py
"""

import html
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_IMAGE = os.path.join(SCRIPT_DIR, "FACE.jpg")

# ============================================================================
# 1. PROFILE CONFIGURATION
# ============================================================================
USERNAME_HEADER = "animesh@iitk"
TERMINAL_TITLE = "animesh@iitk: ~ — neofetch --mono"

# Accent styles: "normal", "bright", "subtle", "link"
PROFILE_SECTIONS = [
    (
        None,
        [
            ("Institute", "IIT Kanpur · Undergraduate (2025–2029)", "normal"),
            ("Upcoming", "Incoming Research Intern @ ISRO", "bright"),
            ("Focus", "AI/ML · LLM Interpretability · Speech & Vision", "normal"),
            ("Campus", "Secretary · Brain & Cognitive Science Club, IITK", "normal"),
        ],
    ),
    (
        "Research & Competitions",
        [
            ("NeurIPS", "Heimdall: Seeing Through Spurious Reasoning in LLMs", "bright"),
            ("", "Co-author · AIMOInterp @ NeurIPS Workshop", "subtle"),
            ("Inter IIT", "Contingent Member · Inter IIT Tech Meet 15.0", "bright"),
            ("", "Sarvam AI High-Prep PS · Real-time Hi→En Speech-to-Speech", "subtle"),
            ("ISRO BAH", "Grand Finalist · Bharatiya Antariksh Hackathon", "normal"),
            ("", "Team CodeBlooded-IITK", "subtle"),
        ],
    ),
    (
        "Stack & Systems",
        [
            ("Languages", "Python · C++ · C · TypeScript · SQL", "normal"),
            ("AI / ML", "PyTorch · Transformers · Speech/Audio · Mech Interp", "normal"),
            ("Tools", "Git · Linux · HuggingFace · Weights & Biases · LaTeX", "normal"),
        ],
    ),
    (
        "Connect",
        [
            ("GitHub", "github.com/AnimeshxGit", "link"),
            ("LinkedIn", "linkedin.com/in/animesh-mahasuar-851a10394", "link"),
            ("Paper", "github.com/vishesh-kumar-singh/HEIMDALL", "link"),
        ],
    ),
]


# ============================================================================
# 2. CALIBRATED HIGH-PRECISION B&W ASCII ENGINE
# ============================================================================
def build_calibrated_ramp() -> str:
    """Builds a smooth density-ordered ASCII ramp calibrated on Consolas glyph ink."""
    candidates = " .'`^,:;i!lI~+_-?1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW8%B@$"
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 28)
        scored = []
        for ch in candidates:
            canvas = Image.new("L", (28, 36), 0)
            ImageDraw.Draw(canvas).text((2, 2), ch, fill=255, font=font)
            scored.append((float(np.mean(canvas)) / 255.0, ch))
        scored.sort(key=lambda x: x[0])
        ramp = []
        last = -1.0
        for ink, ch in scored:
            if ch == " " or (ink - last) >= 0.0024:
                ramp.append(ch)
                last = ink
        return "".join(ramp)
    except Exception:
        # Fallback perceptually ordered 34-char ramp for non-Windows environments
        return " .`':,;-~_+!i/|(1tfrxnuvczCLQ0Ombkhao*#MW8%B@$"


def prepare_portrait_bw(img_path: str, cols: int = 132, rows: int = 80):
    """Segments portrait cleanly from background and enhances fine facial micro-contrast."""
    im_full = Image.open(img_path).convert("RGB")
    arr_full = np.array(im_full, dtype=np.float32)
    h, w, _ = arr_full.shape
    yy, xx = np.mgrid[0:h, 0:w]

    gray_full = np.array(im_full.convert("L"), dtype=np.float32)
    grad = np.hypot(ndimage.sobel(gray_full, axis=1), ndimage.sobel(gray_full, axis=0))

    beige_ref = np.median(arr_full[50:500, 680:790].reshape(-1, 3), axis=0)
    left_beige_ref = np.median(arr_full[50:300, 190:255].reshape(-1, 3), axis=0)
    dist_right = np.linalg.norm(arr_full - beige_ref, axis=2)
    dist_left = np.linalg.norm(arr_full - left_beige_ref, axis=2)

    core_face = (((xx - 465) / 132.0) ** 2 + ((yy - 320) / 178.0) ** 2) < 1.0
    core_hair = ((((xx - 490) / 160.0) ** 2 + ((yy - 165) / 105.0) ** 2) < 1.0) & (gray_full < 85)
    core_neck = (xx > 315) & (xx < 515) & (yy > 470) & (yy < 650)
    shoulder_top = np.where(
        xx < 300,
        525 + (300 - xx) * 0.50,
        np.where(xx > 525, 618 + (xx - 525) * 0.72, 525),
    )
    core_torso = yy > (shoulder_top + 18)

    is_beige = ((dist_right < 56) | (dist_left < 44)) & (grad < 48)
    is_left_bg = (xx < 270) & (yy < shoulder_top)
    is_right_bg = (xx > 645) & (yy < shoulder_top)
    is_top_bg = yy < 42
    is_neck_right_bg = (xx > 515) & (yy > 460) & (yy < shoulder_top + 25) & (dist_right < 62)

    bg_cand = (
        (is_beige | is_left_bg | is_right_bg | is_top_bg | is_neck_right_bg)
        & (~core_face)
        & (~core_hair)
        & (~core_neck)
        & (~core_torso)
    )

    border_seed = np.zeros((h, w), dtype=bool)
    border_seed[0, :] = True
    border_seed[:620, 0] = True
    border_seed[:700, -1] = True

    bg_mask = ndimage.binary_propagation(border_seed & bg_cand, mask=bg_cand)
    bg_mask = ndimage.binary_closing(bg_mask, iterations=4)
    fg_mask = ~bg_mask

    labeled, ncomp = ndimage.label(fg_mask)
    sizes = ndimage.sum(fg_mask, labeled, range(1, ncomp + 1))
    fg_mask = labeled == (np.argmax(sizes) + 1)
    fg_eroded = ndimage.binary_erosion(fg_mask, iterations=3)

    # Tight portrait crop maximizing pixel budget on face, glasses, hair, and collar
    crop_box = (158, 34, 718, 738)
    im_crop = im_full.crop(crop_box)
    mask_crop = fg_eroded[crop_box[1] : crop_box[3], crop_box[0] : crop_box[2]]

    # Fill background with nearest foreground pixel so downsampling has zero bright edge halo
    crop_arr = np.array(im_crop, dtype=np.float32)
    _, indices = ndimage.distance_transform_edt(~mask_crop, return_indices=True)
    clean_rgb = crop_arr[indices[0], indices[1]]

    # Perceptual B&W luminance + dual-scale micro-contrast enhancement
    gray = 0.299 * clean_rgb[:, :, 0] + 0.587 * clean_rgb[:, :, 1] + 0.114 * clean_rgb[:, :, 2]
    local_base = ndimage.gaussian_filter(gray, sigma=18.0)
    enhanced = np.clip(gray + 0.44 * (gray - local_base), 0, 255)
    fine_base = ndimage.gaussian_filter(enhanced, sigma=2.0)
    enhanced = np.clip(enhanced + 0.58 * (enhanced - fine_base), 0, 255)

    lum_small = np.array(
        Image.fromarray(enhanced.astype(np.uint8)).resize((cols, rows), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    mask_small = (
        np.array(
            Image.fromarray((mask_crop.astype(np.uint8) * 255)).resize((cols, rows), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )

    # Graceful bottom shoulder corner vignette
    for r in range(int(rows * 0.89), rows):
        t = (r - rows * 0.89) / (rows * 0.11)
        for c in range(cols):
            edge_dist = min(c, cols - 1 - c) / 14.0
            if edge_dist < t:
                mask_small[r, c] *= max(0.0, edge_dist / (t + 1e-5))

    fg_vals = lum_small[mask_small > 0.45]
    p1, p99 = np.percentile(fg_vals, [1.5, 99.0])
    lum_norm = np.clip((lum_small - p1) / (p99 - p1 + 1e-5), 0.0, 1.0)
    return mask_small, lum_norm


def build_bw_grayscale_rows(mask_small, lum_norm, ramp: str, mode: str = "dark"):
    """
    Pure black-and-white / neutral grayscale ASCII rows (zero color hue).
    Quantized to 10 smooth neutral gray steps for crisp photographic depth + compact SVG size.
    """
    rows, cols = mask_small.shape
    result = []
    for r in range(rows):
        runs = []
        cur_col = None
        buf = []
        for c in range(cols):
            if mask_small[r, c] < 0.45:
                ch = " "
                col = None
            else:
                v = lum_norm[r, c]
                if mode == "dark":
                    # Dark mode: bright white highlights on face, deep silver-charcoal for hair/eyes
                    v_ch = 0.12 + 0.88 * (v ** 0.88)
                    idx = int(np.clip(v_ch * (len(ramp) - 1), 2, len(ramp) - 1))
                    ch = ramp[idx]
                    g = int(round((68 + (v ** 0.86) * (246 - 68)) / 18) * 18)
                    g = int(np.clip(g, 68, 246))
                else:
                    # Light mode: rich jet-black ink on hair/eyes/glasses, delicate silver-gray on skin highlights
                    inv = 1.0 - v
                    v_ch = 0.12 + 0.88 * (inv ** 0.88)
                    idx = int(np.clip(v_ch * (len(ramp) - 1), 2, len(ramp) - 1))
                    ch = ramp[idx]
                    g = int(round((152 - (inv ** 0.84) * (152 - 12)) / 16) * 16)
                    g = int(np.clip(g, 12, 156))
                col = f"#{g:02x}{g:02x}{g:02x}"

            if col == cur_col:
                buf.append(ch)
            else:
                if buf:
                    runs.append((cur_col, "".join(buf)))
                cur_col = col
                buf = [ch]
        if buf:
            runs.append((cur_col, "".join(buf)))
        while runs and runs[-1][0] is None:
            runs.pop()
        result.append(runs)
    return result


def build_mono_text_lines(mask_small, lum_norm, ramp: str, mode: str = "dark"):
    rows, cols = mask_small.shape
    lines = []
    for r in range(rows):
        chars = []
        for c in range(cols):
            if mask_small[r, c] < 0.45:
                chars.append(" ")
            else:
                v = lum_norm[r, c] if mode == "dark" else (1.0 - lum_norm[r, c])
                v_ch = 0.08 + 0.92 * (v ** 0.92)
                idx = int(np.clip(v_ch * (len(ramp) - 1), 1, len(ramp) - 1))
                chars.append(ramp[idx])
        lines.append("".join(chars).rstrip())
    return lines


# ============================================================================
# 3. MONOCHROME NOIR TERMINAL SVG RENDERER
# ============================================================================
THEMES = {
    "dark": {
        "bg": "#0a0c10",
        "titlebar": "#11141a",
        "border": "#262b33",
        "dots": ["#30363d", "#484f58", "#6e7681"],
        "title_text": "#7d8590",
        "header": "#f0f6fc",
        "header_at": "#6e7681",
        "header_host": "#c9d1d9",
        "tag": "#8b949e",
        "divider": "#262b33",
        "section": "#8b949e",
        "key": "#c9d1d9",
        "colon": "#484f58",
        "normal": "#b1bac4",
        "bright": "#f0f6fc",
        "subtle": "#7d8590",
        "link": "#e6edf3",
        "status_dot": "#3fb950",
        "prompt": "#f0f6fc",
        "swatches": ["#161b22", "#262b33", "#3d444d", "#57606a", "#7d8590", "#a6aeb8", "#d0d7de", "#f0f6fc"],
    },
    "light": {
        "bg": "#ffffff",
        "titlebar": "#f6f8fa",
        "border": "#d0d7de",
        "dots": ["#d0d7de", "#afb8c1", "#8c959f"],
        "title_text": "#57606a",
        "header": "#0d1117",
        "header_at": "#6e7781",
        "header_host": "#24292f",
        "tag": "#57606a",
        "divider": "#d8dee4",
        "section": "#57606a",
        "key": "#1f2328",
        "colon": "#8c959f",
        "normal": "#32383f",
        "bright": "#0d1117",
        "subtle": "#656d76",
        "link": "#1f2328",
        "status_dot": "#1a7f37",
        "prompt": "#0d1117",
        "swatches": ["#0d1117", "#24292f", "#424a53", "#656d76", "#8c959f", "#afb8c1", "#d0d7de", "#eaeef2"],
    },
}


def generate_svg(ascii_rows, mode: str = "dark") -> str:
    t = THEMES[mode]
    width = 1040
    height = 564
    font_stack = "'JetBrains Mono', 'Fira Code', 'Cascadia Code', Consolas, 'Liberation Mono', Menlo, monospace"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Animesh Mahasuar Monochrome Terminal Profile">',
        "<style>",
        f"  .mono {{ font-family: {font_stack}; font-kerning: none; font-variant-ligatures: none; }}",
        "  .ascii { font-size: 5.15px; font-weight: 400; }",
        "  .title { font-size: 11.5px; font-weight: 500; letter-spacing: 0.3px; }",
        "  .hdr { font-size: 15.5px; font-weight: 700; }",
        "  .sec { font-size: 11.2px; font-weight: 700; letter-spacing: 0.6px; }",
        "  .kv { font-size: 11.8px; font-weight: 400; }",
        "  .key { font-weight: 700; }",
        "  .bright { font-weight: 700; }",
        "  .link { text-decoration: underline; text-underline-offset: 2px; }",
        "</style>",
        # Outer window
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1.4"/>',
        # Terminal title bar
        f'<path d="M 1 13 A 12 12 0 0 1 13 1 L {width - 13} 1 A 12 12 0 0 1 {width - 1} 13 L {width - 1} 34 L 1 34 Z" fill="{t["titlebar"]}"/>',
        f'<line x1="1" y1="34" x2="{width - 1}" y2="34" stroke="{t["border"]}" stroke-width="1"/>',
        # Monochrome minimal window controls
        f'<circle cx="22" cy="17.5" r="4.8" fill="{t["dots"][0]}"/>',
        f'<circle cx="38" cy="17.5" r="4.8" fill="{t["dots"][1]}"/>',
        f'<circle cx="54" cy="17.5" r="4.8" fill="{t["dots"][2]}"/>',
        # Centered terminal title
        f'<text x="{width // 2}" y="21.5" text-anchor="middle" class="mono title" fill="{t["title_text"]}">{html.escape(TERMINAL_TITLE)}</text>',
        # Subtle status indicator on right of titlebar
        f'<circle cx="{width - 118}" cy="17.5" r="3.5" fill="{t["status_dot"]}"/>',
        f'<text x="{width - 108}" y="21" class="mono" font-size="10.5" fill="{t["title_text"]}">ISRO · Incoming</text>',
        # Vertical hairline divider between ASCII portrait and info
        f'<line x1="418" y1="52" x2="418" y2="{height - 22}" stroke="{t["border"]}" stroke-width="1" stroke-dasharray="2,4"/>',
    ]

    # Left panel: High-detail B&W ASCII portrait (132 cols x 80 rows at 5.15px)
    ascii_x = 20
    ascii_y0 = 56
    ascii_dy = 6.05
    parts.append('<g class="mono ascii">')
    for idx, runs in enumerate(ascii_rows):
        if not runs:
            continue
        y = ascii_y0 + idx * ascii_dy
        tspans = []
        for col, txt in runs:
            esc = html.escape(txt)
            if col is None:
                tspans.append(f"<tspan>{esc}</tspan>")
            else:
                tspans.append(f'<tspan fill="{col}">{esc}</tspan>')
        parts.append(f'  <text x="{ascii_x}" y="{y:.1f}" xml:space="preserve">{"".join(tspans)}</text>')
    parts.append("</g>")

    # Right panel: Structured terminal profile
    rx = 442
    ry = 68
    user_part, host_part = USERNAME_HEADER.split("@")
    parts.append(
        f'<text x="{rx}" y="{ry}" class="mono hdr" xml:space="preserve">'
        f'<tspan fill="{t["header"]}">{html.escape(user_part)}</tspan>'
        f'<tspan fill="{t["header_at"]}">@</tspan>'
        f'<tspan fill="{t["header_host"]}">{html.escape(host_part)}</tspan>'
        f'<tspan fill="{t["tag"]}" font-size="11.5" font-weight="400">  /  AI &amp; ML Researcher</tspan>'
        f"</text>"
    )
    ry += 15
    parts.append(f'<line x1="{rx}" y1="{ry}" x2="{width - 28}" y2="{ry}" stroke="{t["divider"]}" stroke-width="1.2"/>')
    ry += 22

    line_step = 20.5
    key_col_w = 10

    for sec_title, items in PROFILE_SECTIONS:
        if sec_title:
            ry += 9
            label = sec_title.upper()
            parts.append(
                f'<text x="{rx}" y="{ry:.1f}" class="mono sec" fill="{t["section"]}" xml:space="preserve">▸ {html.escape(label)}</text>'
            )
            line_x1 = rx + len(label) * 7.6 + 24
            parts.append(
                f'<line x1="{line_x1:.0f}" y1="{ry - 3.5:.1f}" x2="{width - 28}" y2="{ry - 3.5:.1f}" stroke="{t["divider"]}" stroke-width="1"/>'
            )
            ry += 20

        for key, val, style in items:
            val_col = t.get(style, t["normal"])
            cls_list = []
            if style == "bright":
                cls_list.append("bright")
            elif style == "link":
                cls_list.append("link")
            cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""

            if key:
                padded_key = key.ljust(key_col_w)
                parts.append(
                    f'<text x="{rx}" y="{ry:.1f}" class="mono kv" xml:space="preserve">'
                    f'<tspan class="key" fill="{t["key"]}">{html.escape(padded_key)}</tspan>'
                    f'<tspan fill="{t["colon"]}"> · </tspan>'
                    f'<tspan{cls_attr} fill="{val_col}">{html.escape(val)}</tspan>'
                    f"</text>"
                )
            else:
                indent = " " * (key_col_w + 3)
                parts.append(
                    f'<text x="{rx}" y="{ry:.1f}" class="mono kv" xml:space="preserve">'
                    f"<tspan>{indent}</tspan>"
                    f'<tspan{cls_attr} fill="{val_col}">{html.escape(val)}</tspan>'
                    f"</text>"
                )
            ry += line_step

    # Bottom monochrome grayscale palette + blinking prompt
    swatch_y = height - 38
    for i, sw_col in enumerate(t["swatches"]):
        sx = rx + i * 24
        parts.append(f'<rect x="{sx}" y="{swatch_y}" width="18" height="12" rx="2.5" fill="{sw_col}"/>')

    prompt_x = rx + len(t["swatches"]) * 24 + 22
    parts.append(
        f'<text x="{prompt_x}" y="{swatch_y + 10}" class="mono kv" xml:space="preserve">'
        f'<tspan fill="{t["prompt"]}" font-weight="700">$</tspan>'
        f'<tspan fill="{t["subtle"]}"> open_to_collab --ai --speech --space </tspan>'
        f'<tspan fill="{t["prompt"]}" font-weight="700">█'
        f'<animate attributeName="opacity" values="1;1;0;0" dur="1.1s" repeatCount="indefinite"/>'
        f"</tspan></text>"
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main():
    if not os.path.exists(SOURCE_IMAGE):
        raise FileNotFoundError(f"Source portrait not found: {SOURCE_IMAGE}")

    ramp = build_calibrated_ramp()
    print(f"Using calibrated {len(ramp)}-level B&W ramp: {ramp}")

    # 1. Ultra-detailed 132x80 monochrome SVGs
    mask_s, lum_s = prepare_portrait_bw(SOURCE_IMAGE, cols=132, rows=80)
    for mode in ("dark", "light"):
        rows = build_bw_grayscale_rows(mask_s, lum_s, ramp, mode=mode)
        svg_str = generate_svg(rows, mode=mode)
        out_svg = os.path.join(SCRIPT_DIR, f"{mode}_mode.svg")
        with open(out_svg, "w", encoding="utf-8") as f:
            f.write(svg_str)
        print(f"Wrote {out_svg} ({len(svg_str) / 1024:.1f} KB)")

    # 2. Detailed plain-text monochrome ASCII art (96x56 for README / terminal banners)
    mask_txt, lum_txt = prepare_portrait_bw(SOURCE_IMAGE, cols=96, rows=56)
    for mode in ("dark", "light"):
        lines = build_mono_text_lines(mask_txt, lum_txt, ramp, mode=mode)
        out_txt = os.path.join(SCRIPT_DIR, f"face_ascii_{mode}.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Wrote {out_txt}")


if __name__ == "__main__":
    main()
