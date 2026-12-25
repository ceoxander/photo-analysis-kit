#!/usr/bin/env python3
"""photo-analysis-kit: classic image maths, no generative AI.

Produces a deliverable package (variants, comparison sheets, silhouette
outline, annotated guide, measurements JSON) for a paid photo-analysis job.

Usage:
    python3 analyze.py <input.jpg> [--out DIR] [--marked INPUT2.jpg]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))

# Font resolution: try common locations.
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_B = None
FONT_R = None
for c in FONT_CANDIDATES:
    if os.path.exists(c):
        if "Bold" in c and FONT_B is None:
            FONT_B = c
        if "Bold" not in c and FONT_R is None:
            FONT_R = c
if FONT_B is None:
    FONT_B = FONT_CANDIDATES[0]
if FONT_R is None:
    FONT_R = FONT_CANDIDATES[-1]


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def save(img, out, name, q=92):
    img.save(os.path.join(out, name), quality=q)


def gray(img):
    return img.convert("L").convert("RGB")


def autoc(img):
    return ImageOps.autocontrast(img, cutoff=1)


def equal(img):
    return ImageOps.equalize(img)


def gamma(img, g):
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.clip(arr ** g, 0, 1)
    return Image.fromarray((arr * 255).round().astype(np.uint8))


def unsharp(img, r, a):
    return img.filter(ImageFilter.UnsharpMask(radius=r, percent=a, threshold=2))


def gray_world(img):
    arr = np.asarray(img).astype(np.float32)
    m = arr.reshape(-1, 3).mean(axis=0)
    g = m.mean()
    arr = np.clip(arr * (g / m), 0, 255)
    return Image.fromarray(arr.round().astype(np.uint8))


def motion_psf(length, angle_deg):
    n = max(3, int(length) | 1)
    psf = np.zeros((n, n), np.float64)
    c = (n - 1) / 2
    a = math.radians(angle_deg)
    for t in np.linspace(-c, c, n * 2):
        x = c + t * math.cos(a)
        y = c + t * math.sin(a)
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < n and 0 <= yi < n:
            psf[yi, xi] += 1
    psf /= psf.sum()
    return psf


def rl_deconv_channel(ch, psf, iters=12):
    img = ch.astype(np.float64) + 1e-6
    h, w = img.shape
    ph, pw = psf.shape
    psf_p = np.zeros((h, w), np.float64)
    psf_p[:ph, :pw] = psf
    psf_p = np.roll(np.roll(psf_p, -(ph // 2), 0), -(pw // 2), 1)
    otf = np.fft.rfft2(psf_p)
    otf_c = np.conj(otf)
    est = img.copy()
    for _ in range(iters):
        conv = np.fft.irfft2(np.fft.rfft2(est) * otf, s=(h, w))
        ratio = img / np.maximum(conv, 1e-6)
        corr = np.fft.irfft2(np.fft.rfft2(ratio) * otf_c, s=(h, w))
        est *= corr
        est = np.clip(est, 0.0, 255.0)
    return est


def rl_deconv(img, length, angle, iters=12):
    arr = np.asarray(img).astype(np.float64)
    psf = motion_psf(length, angle)
    out = np.stack([rl_deconv_channel(arr[..., c], psf, iters) for c in range(3)], axis=-1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def build_variants(orig, out):
    variants = []

    def add(name, img):
        fn = "%02d_%s.jpg" % (len(variants) + 1, name)
        save(img, out, fn)
        variants.append((fn, name, img))

    add("original_unchanged", orig)
    add("autocontrast", autoc(orig))
    add("histogram_equalized", equal(orig))
    add("gamma_0.7_brighter", gamma(orig, 0.7))
    add("gamma_1.4_darker", gamma(orig, 1.4))
    add("brightness_plus_25", ImageEnhance.Brightness(orig).enhance(1.25))
    add("contrast_1.4", ImageEnhance.Contrast(orig).enhance(1.4))
    add("contrast_1.8", ImageEnhance.Contrast(orig).enhance(1.8))
    add("sharpen_r2_a150", unsharp(orig, 2, 150))
    add("sharpen_r5_a150", unsharp(orig, 5, 150))
    add("sharpen_r10_a200", unsharp(orig, 10, 200))
    add("sharpen_r20_a250", unsharp(orig, 20, 250))
    add("soft_edge", orig.filter(ImageFilter.EDGE_ENHANCE))
    add("high_pass_detail", ImageOps.autocontrast(Image.fromarray(
        np.clip(np.asarray(orig).astype(np.float32) - np.asarray(orig.filter(ImageFilter.GaussianBlur(12))).astype(np.float32) + 128, 0, 255).astype(np.uint8))))
    add("denoise_gauss_r1.5", orig.filter(ImageFilter.GaussianBlur(1.5)))
    add("median_5", orig.filter(ImageFilter.MedianFilter(5)))
    add("saturation_0.4", ImageEnhance.Color(orig).enhance(0.4))
    add("saturation_1.8", ImageEnhance.Color(orig).enhance(1.8))
    add("white_balance_grayworld", gray_world(orig))
    add("grayworld_plus_autocontrast", autoc(gray_world(orig)))
    add("red_channel", Image.merge("RGB", [orig.getchannel("R")] * 3))
    add("green_channel", Image.merge("RGB", [orig.getchannel("G")] * 3))
    add("blue_channel", Image.merge("RGB", [orig.getchannel("B")] * 3))
    add("local_contrast_r40", unsharp(orig, 40, 80))
    for length, angle in [(15, 90), (25, 90), (35, 90), (25, 75), (25, 105), (25, 0)]:
        add("motion_deconv_len%d_ang%d" % (length, angle), rl_deconv(orig, length, angle))
    add("gray_autocontrast_sharpen", unsharp(autoc(gray(orig)), 5, 150))

    # comparison sheet 1
    keys = [v for v in variants if v[1] in (
        "original_unchanged", "autocontrast", "sharpen_r5_a150",
        "motion_deconv_len25_ang90", "white_balance_grayworld", "contrast_1.8")]
    tw, th = 480, 640
    sheet = Image.new("RGB", (tw * 3, (th + 44) * 2), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for i, (fn, name, img) in enumerate(keys[:6]):
        x = (i % 3) * tw
        y = (i // 3) * (th + 44)
        sheet.paste(img.resize((tw, th), Image.LANCZOS), (x, y))
        d.text((x + 10, y + th + 8), "%02d . %s" % (i + 1, name.replace("_", " ")), font=font(FONT_B, 20), fill=(235, 235, 235))
    save(sheet, out, "comparison_sheet_1_key_variants.jpg")

    # comparison sheet 2
    cols = 6
    tw2, th2 = 300, 400
    rows = math.ceil(len(variants) / cols)
    sheet2 = Image.new("RGB", (tw2 * cols, (th2 + 34) * rows), (18, 18, 18))
    d2 = ImageDraw.Draw(sheet2)
    for i, (fn, name, img) in enumerate(variants):
        x = (i % cols) * tw2
        y = (i // cols) * (th2 + 34)
        sheet2.paste(img.resize((tw2, th2), Image.LANCZOS), (x, y))
        d2.text((x + 6, y + th2 + 6), "%02d %s" % (i + 1, name.replace("_", " ")[:34]), font=font(FONT_R, 15), fill=(230, 230, 230))
    save(sheet2, out, "comparison_sheet_2_all_variants.jpg")
    return variants


def build_measurements(orig, out):
    arr = np.asarray(orig).astype(np.float64)
    meas = {}

    def region(name, x0, y0, x1, y1):
        h, w = arr.shape[0], arr.shape[1]
        x0 = max(0, min(w, x0)); x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0)); y1 = max(0, min(h, y1))
        r = arr[y0:y1, x0:x1].reshape(-1, 3)
        if r.size == 0:
            meas[name] = {"box_xyxy": [x0, y0, x1, y1], "mean_rgb": [0, 0, 0], "luminance": 0.0}
            return
        m = r.mean(axis=0)
        lum = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]
        meas[name] = {"box_xyxy": [x0, y0, x1, y1],
                      "mean_rgb": [round(float(v), 1) for v in m],
                      "luminance": round(float(lum), 1)}

    w, h = orig.size
    # scale regions relative to 960x1280 reference
    sx, sy = w / 960.0, h / 1280.0

    def R(name, box):
        x0, y0, x1, y1 = box
        region(name, int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy))

    R("light_arm_zone", (320, 620, 460, 1000))
    R("dark_band_center", (260, 180, 330, 420))
    R("pink_zone_right", (620, 250, 880, 600))
    R("dark_pink_zone_lower_right", (620, 900, 900, 1200))
    R("light_band_left", (110, 500, 240, 900))
    R("bluish_strip_bottom", (300, 1080, 440, 1240))

    g = np.asarray(orig.convert("L")).astype(np.float64)
    ys, xs = [], []
    y0r, y1r = int(560 * sy), int(1150 * sy)
    xl, xr = int(220 * sx), int(600 * sx)
    for y in range(y0r, y1r, max(1, int(20 * sy))):
        row = g[y, xl:xr]
        if row.size == 0:
            continue
        thr = np.percentile(row, 75)
        idx = np.where(row > thr)[0]
        if len(idx):
            ys.append(y)
            xs.append(xl + idx.mean())
    if len(xs) > 2:
        a, b = np.polyfit(ys, xs, 1)
        ang = math.degrees(math.atan(a))
        meas["arm_axis"] = {"x_per_y": round(float(a), 4), "intercept": round(float(b), 1),
                            "angle_from_vertical_deg": round(float(ang), 1),
                            "points": [[int(round(x)), int(y)] for x, y in zip(xs, ys)]}

    # silhouette
    sm5 = orig.filter(ImageFilter.GaussianBlur(5))
    gg = np.asarray(sm5.convert("L")).astype(np.float64)
    m = gg > 150
    h, w = m.shape
    from collections import deque
    lab = np.zeros((h, w), np.int32)
    cur = 0
    best = (0, 0)
    for yy in range(h):
        for xx in range(w):
            if m[yy, xx] and lab[yy, xx] == 0:
                cur += 1
                q = deque([(yy, xx)])
                lab[yy, xx] = cur
                cnt = 0
                while q:
                    cy, cx = q.popleft()
                    cnt += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = cur
                            q.append((ny, nx))
                if cnt > best[0]:
                    best = (cnt, cur)
    mask = lab == best[1]
    inv = ~mask
    seen = np.zeros_like(mask)
    q = deque()
    for xx in range(w):
        for yy in (0, h - 1):
            if inv[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                q.append((yy, xx))
    for yy in range(h):
        for xx in (0, w - 1):
            if inv[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                q.append((yy, xx))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and inv[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    filled = ~seen
    sm = np.asarray(Image.fromarray((filled * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(20))) > 127
    er = sm.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        er &= np.roll(np.roll(sm, dy, 0), dx, 1)
    sil_mask = sm
    sil_edge = sm & ~er
    sy2, sx2 = np.where(sil_mask)
    meas["silhouette"] = {"rule": "blur 5 px; brightness > 150; largest bright area; fill holes; smooth 20 px",
                          "box_xyxy": [int(sx2.min()), int(sy2.min()), int(sx2.max()), int(sy2.max())],
                          "area_px": int(sil_mask.sum()),
                          "area_percent": round(100.0 * float(sil_mask.mean()), 1)}
    with open(os.path.join(out, "..", "medidas.json"), "w") as f:
        json.dump(meas, f, indent=2, ensure_ascii=False)
    # save mask arrays for annotated step
    return sil_mask, sil_edge


def draw_silhouette(img, sil_mask, sil_edge, fill_alpha=30, halo_px=5, line_px=4):
    W, H = img.size
    sm = np.asarray(Image.fromarray((sil_mask * 255).astype("uint8")).resize((W, H), Image.BILINEAR)).astype(np.float64) / 255.0
    ed = np.asarray(Image.fromarray((sil_edge * 255).astype("uint8")).resize((W, H), Image.BILINEAR)).astype(np.float64) > 0.35

    def dilate(m, n):
        m = m.copy()
        for _ in range(n):
            k = m.copy()
            k[1:, :] |= m[:-1, :]
            k[:-1, :] |= m[1:, :]
            k[:, 1:] |= m[:, :-1]
            k[:, :-1] |= m[:, 1:]
            m = k
        return m

    arr = np.asarray(img).astype(np.float64)
    a = (sm * fill_alpha / 255.0)[..., None]
    arr = arr * (1 - a) + 255.0 * a
    halo = dilate(ed, halo_px)
    line = dilate(ed, line_px)
    arr[halo] = (0, 0, 0)
    arr[line] = (255, 255, 255)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def build_annotated(orig, out, sil_mask, sil_edge):
    base = unsharp(autoc(orig), 4, 70)
    ann = Image.blend(base, orig, 0.25)
    ann = ann.resize((1440, 1920), Image.LANCZOS)
    ann = draw_silhouette(ann, sil_mask, sil_edge, fill_alpha=30, halo_px=7, line_px=5)
    d = ImageDraw.Draw(ann)
    WH = (255, 255, 255)
    CY = (0, 229, 255)
    YL = (255, 230, 0)
    OR = (255, 150, 40)
    MG = (255, 80, 200)
    GR = (120, 255, 120)

    def label(x, y, text, fill, size=34, bg=(0, 0, 0)):
        f = font(FONT_B, size)
        bb = d.multiline_textbbox((x, y), text, font=f, spacing=6)
        d.rectangle([bb[0] - 8, bb[1] - 6, bb[2] + 8, bb[3] + 6], fill=bg)
        d.multiline_text((x, y), text, font=f, fill=fill, spacing=6)

    label(380, 150, "WHITE OUTLINE = body silhouette\n(brightness outline; suggested)", WH, 32)
    p1, p2 = (360 * 1.5, 540 * 1.5), (455 * 1.5, 1160 * 1.5)
    for i in range(0, 100, 4):
        t0, t1 = i / 100.0, (i + 2) / 100.0
        a1 = (p1[0] + (p2[0] - p1[0]) * t0, p1[1] + (p2[1] - p1[1]) * t0)
        a2 = (p1[0] + (p2[0] - p1[0]) * t1, p1[1] + (p2[1] - p1[1]) * t1)
        d.line([a1, a2], fill=CY, width=6)
    label(40, 1250, "CYAN DASHED = arm axis\n(points toward the camera)", CY, 34)
    d.line([p1, (p1[0], p2[1])], fill=GR, width=4)
    label(800, 1180, "green = frame vertical\nangle ~%s deg" % str(__import__("json").loads(open(os.path.join(out, "..", "medidas.json")).read()).get("arm_axis", {}).get("angle_from_vertical_deg", "?")), GR, 32)
    pts = []
    for t in np.linspace(0, 1, 30):
        ang = math.radians(-70 + 150 * t)
        cx, cy = 500 * 1.5, 640 * 1.5
        pts.append((cx + 105 * math.cos(ang), cy + 115 * math.sin(ang)))
    d.line(pts, fill=YL, width=9)
    label(700, 520, "ELBOW CREASE (yellow arc):\npossible bend (interpretation)", YL, 32)
    label(20, 20, "DARK TONE (orange):\nside shadow / hair.\nNot a second person", OR, 32)
    label(760, 60, "PINK ZONE (magenta):\noverall cast of the photo", MG, 32)
    d.rectangle([0, 1824, 1440, 1920], fill=(0, 0, 0))
    d.text((18, 1836), "WHITE OUTLINE = suggested silhouette of the body: outline of the bright, lit form.", font=font(FONT_R, 24), fill=(255, 255, 255))
    d.text((18, 1874), "Guide on a heavily blurred photo. Marks show geometry and light; they do not identify people.", font=font(FONT_R, 24), fill=(255, 255, 255))
    save(ann, out, "annotated_original.jpg")

    # silhouette-only
    sil = unsharp(autoc(orig), 4, 70)
    sil = Image.blend(sil, orig, 0.25).resize((1440, 1920), Image.LANCZOS)
    sil = draw_silhouette(sil, sil_mask, sil_edge, fill_alpha=45, halo_px=7, line_px=6)
    ds = ImageDraw.Draw(sil)
    bb = ds.multiline_textbbox((36, 24), "BODY SILHOUETTE\n(suggested; brightness outline)", font=font(FONT_B, 40), spacing=8)
    ds.rectangle([bb[0] - 10, bb[1] - 8, bb[2] + 10, bb[3] + 8], fill=(0, 0, 0))
    ds.multiline_text((36, 24), "BODY SILHOUETTE\n(suggested; brightness outline)", font=font(FONT_B, 40), fill=(255, 255, 255), spacing=8)
    save(sil, out, "silhouette_outline.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="clean input image (jpg/png)")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--marked", default=None, help="client-marked copy (optional)")
    args = ap.parse_args()

    inp = args.input
    if not os.path.exists(inp):
        print("input not found:", inp, file=sys.stderr)
        sys.exit(1)
    orig = Image.open(inp).convert("RGB")

    if args.out is None:
        base = os.path.splitext(os.path.basename(inp))[0]
        out = os.path.join(os.getcwd(), base + "_package")
    else:
        out = args.out
    os.makedirs(out, exist_ok=True)

    print("building variants...")
    build_variants(orig, out)
    print("measuring...")
    sil_mask, sil_edge = build_measurements(orig, out)
    print("annotating...")
    build_annotated(orig, out, sil_mask, sil_edge)

    if args.marked and os.path.exists(args.marked):
        orig2 = Image.open(args.marked).convert("RGB")
        ann2 = Image.blend(unsharp(autoc(orig2), 4, 70), orig2, 0.35)
        ann2 = draw_silhouette(ann2, sil_mask, sil_edge, fill_alpha=28, halo_px=3, line_px=2)
        d2 = ImageDraw.Draw(ann2)
        txt = "Guide: same marks as annotated_original.jpg."
        bb = d2.multiline_textbbox((8, orig2.height - 30), txt, font=font(FONT_R, 15))
        d2.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0))
        d2.text((10, orig2.height - 30), txt, font=font(FONT_R, 15), fill=(255, 255, 255))
        save(ann2, out, "annotated_client_copy.jpg")

    print("done:", len(os.listdir(out)), "files in", out)


if __name__ == "__main__":
    main()
