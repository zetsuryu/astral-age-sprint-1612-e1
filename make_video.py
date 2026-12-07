#!/usr/bin/env python3
"""Astral Age Sprint — procedural video generator (original visuals, no assets).

Renders 8 distinct 720x1280 shots with PIL/numpy (nebulae, chrome, sigils,
one consistent hooded traveller), then assembles them with ffmpeg into a
48s-class vertical video (slow zoom/pan + crossfades) with an original
synthesised pad soundtrack. Everything is generated here from scratch.
"""
import math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

W, H = 720, 1280
OUT = os.path.dirname(os.path.abspath(__file__))
SHOTS_DIR = os.path.join(OUT, "shots")
os.makedirs(SHOTS_DIR, exist_ok=True)

# ---------- helpers ----------

def lerp(a, b, t):
    return a + (b - a) * t

def vgrad(w, h, stops):
    """Vertical gradient. stops: list of (pos0..1, (r,g,b))."""
    arr = np.zeros((h, w, 3), dtype=np.float32)
    ys = np.linspace(0, 1, h)
    for ch in range(3):
        vals = [s[1][ch] for s in stops]
        pos = [s[0] for s in stops]
        arr[:, :, ch] = np.interp(ys, pos, vals)[:, None]
    return Image.fromarray(arr.astype(np.uint8), "RGB")

def noise_layer(w, h, seed, scale=8, blur=24):
    rng = np.random.default_rng(seed)
    small = rng.random((h // scale + 2, w // scale + 2)).astype(np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
    return img.filter(ImageFilter.GaussianBlur(blur))

def add_glow(img, cx, cy, radius, color, strength=1.0):
    """Soft radial glow."""
    glow = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(glow)
    steps = 24
    for i in range(steps, 0, -1):
        r = radius * i / steps
        a = strength * (1 - i / steps) ** 2
        c = tuple(min(255, int(v * a)) for v in color)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    glow = glow.filter(ImageFilter.GaussianBlur(radius * 0.28))
    return Image.fromarray(np.clip(np.asarray(img, dtype=np.float32) +
                                   np.asarray(glow, dtype=np.float32), 0, 255).astype(np.uint8))

def stars(img, seed, n=260, ymax=None):
    rng = np.random.default_rng(seed)
    d = ImageDraw.Draw(img, "RGBA")
    ymax = ymax or img.height
    for _ in range(n):
        x = rng.uniform(0, img.width); y = rng.uniform(0, ymax)
        r = rng.uniform(0.6, 2.2); b = rng.uniform(120, 255)
        tint = rng.choice([(255, 255, 255), (180, 220, 255), (255, 220, 180), (255, 180, 230)])
        col = tuple(int(v * b / 255) for v in tint)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,))
        if r > 1.8:  # sparkle cross
            d.line([x - r * 3, y, x + r * 3, y], fill=col + (140,), width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=col + (140,), width=1)
    return img

def nebula(img, seed, blobs):
    """blobs: list of (x, y, radius, (r,g,b), alpha). Layered soft colour clouds."""
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (x, y, r, col, a) in blobs:
        c = tuple(int(v * a) for v in col)
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    layer = layer.filter(ImageFilter.GaussianBlur(90))
    base = np.asarray(img, dtype=np.float32)
    lay = np.asarray(layer, dtype=np.float32)
    out = np.clip(base * 0.55 + lay * 1.15, 0, 255).astype(np.uint8)
    img2 = Image.fromarray(out, "RGB")
    # fine mottling
    nz = noise_layer(img.width, img.height, seed, scale=6, blur=18)
    nz = np.asarray(nz, dtype=np.float32) / 255.0
    arr = np.asarray(img2, dtype=np.float32)
    arr *= (0.82 + 0.36 * nz[:, :, None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

def sigil(img, cx, cy, R, color=(120, 240, 255), lw=5, seed=1, rot=0.0):
    """Glowing rune ring: concentric circles + rune ticks + inner star."""
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = color + (255,)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=col, width=lw)
    d.ellipse([cx - R * 0.78, cy - R * 0.78, cx + R * 0.78, cy + R * 0.78], outline=col, width=max(2, lw - 2))
    d.ellipse([cx - R * 0.30, cy - R * 0.30, cx + R * 0.30, cy + R * 0.30], outline=col, width=max(2, lw - 2))
    n = 16
    for i in range(n):
        a = rot + 2 * math.pi * i / n
        x1, y1 = cx + math.cos(a) * R * 0.86, cy + math.sin(a) * R * 0.86
        x2, y2 = cx + math.cos(a) * R * 0.98, cy + math.sin(a) * R * 0.98
        d.line([x1, y1, x2, y2], fill=col, width=lw)
        # rune tick: small diamond at every 4th
        if i % 4 == 0:
            mx, my = cx + math.cos(a) * R * 0.62, cy + math.sin(a) * R * 0.62
            s = R * 0.07
            d.polygon([(mx, my - s), (mx + s, my), (mx, my + s), (mx - s, my)], fill=col)
    # inner 8-point star
    pts = []
    for i in range(16):
        rr = R * 0.42 if i % 2 == 0 else R * 0.16
        a = rot + math.pi * i / 8
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    d.polygon(pts, outline=col, width=lw)
    d.ellipse([cx - R * 0.05, cy - R * 0.05, cx + R * 0.05, cy + R * 0.05], fill=col)
    glow = layer.filter(ImageFilter.GaussianBlur(10))
    img.paste(Image.alpha_composite(glow, layer), (0, 0), Image.alpha_composite(glow, layer))
    return img

def traveller(img, cx, base_y, s=1.0, staff=True, facing=1, rim=(140, 240, 255)):
    """Consistent hooded traveller silhouette: violet cloak, hood, glowing eyes,
    staff with glowing orb. s = scale, base_y = feet y."""
    d = ImageDraw.Draw(img, "RGBA")
    cloak = (26, 12, 52, 255)
    cloak_l = (48, 26, 88, 255)
    wdt = 92 * s
    hgt = 330 * s
    top = base_y - hgt
    # cloak body: flared robe
    d.polygon([
        (cx - 34 * s, top + 52 * s), (cx + 34 * s, top + 52 * s),
        (cx + wdt * 0.62, base_y), (cx - wdt * 0.62, base_y),
    ], fill=cloak)
    # robe fold shading
    d.polygon([(cx - 8 * s, top + 60 * s), (cx + 10 * s, top + 60 * s),
               (cx + 26 * s, base_y), (cx - 4 * s, base_y)], fill=cloak_l)
    # shoulders / hood
    d.ellipse([cx - 46 * s, top, cx + 46 * s, top + 92 * s], fill=cloak)
    d.ellipse([cx - 34 * s, top + 6 * s, cx + 34 * s, top + 74 * s], fill=(12, 6, 26, 255))
    # hood peak
    d.polygon([(cx - 30 * s, top + 34 * s), (cx + 4 * s, top - 16 * s),
               (cx + 34 * s, top + 30 * s)], fill=cloak)
    # face shadow + glowing eyes
    ey = top + 44 * s
    d.ellipse([cx - 16 * s, ey - 8 * s, cx + 16 * s, ey + 12 * s], fill=(5, 2, 12, 255))
    for dx in (-7 * s, 7 * s):
        d.ellipse([cx + dx - 3.2 * s, ey - 2 * s, cx + dx + 3.2 * s, ey + 4 * s],
                  fill=(150, 245, 255, 255))
    # rim light on the facing side
    d.line([cx + 40 * s * facing, top + 30 * s, cx + 52 * s * facing, base_y - 6 * s],
           fill=rim + (220,), width=max(2, int(3 * s)))
    d.arc([cx - 46 * s, top, cx + 46 * s, top + 92 * s], -60, 60,
          fill=rim + (200,), width=max(2, int(3 * s)))
    if staff:
        sx = cx + 58 * s * facing
        d.line([sx, base_y, sx + 6 * s * facing, top - 30 * s], fill=(70, 50, 110, 255), width=max(3, int(5 * s)))
        ox, oy = sx + 6 * s * facing, top - 34 * s
        img = add_glow(img, int(ox), int(oy), int(46 * s), (120, 230, 255), 0.9)
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse([ox - 12 * s, oy - 12 * s, ox + 12 * s, oy + 12 * s], fill=(200, 250, 255, 255))
        d.ellipse([ox - 5 * s, oy - 5 * s, ox + 5 * s, oy + 5 * s], fill=(255, 255, 255, 255))
    return img

def ground_shadow(img, cx, base_y, s=1.0):
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - 110 * s, base_y - 8, cx + 110 * s, base_y + 14], fill=(0, 0, 0, 110))
    return img

def crystal(img, cx, base_y, wdt, hgt, color, glow_col):
    d = ImageDraw.Draw(img, "RGBA")
    pts = [(cx - wdt / 2, base_y), (cx - wdt * 0.18, base_y - hgt),
           (cx + wdt * 0.12, base_y - hgt * 1.08), (cx + wdt / 2, base_y)]
    d.polygon(pts, fill=color + (255,))
    d.polygon([(cx - wdt * 0.18, base_y - hgt), (cx + wdt * 0.12, base_y - hgt * 1.08),
               (cx + wdt * 0.05, base_y)], fill=(255, 255, 255, 90))
    d.line([(cx - wdt * 0.18, base_y - hgt), (cx + wdt * 0.12, base_y - hgt * 1.08)],
           fill=glow_col + (255,), width=3)
    return img

def chrome_tower(img, x, base_y, wdt, hgt, hue_shift=0):
    """Metallic tower: vertical gradient bands + neon edge."""
    d = ImageDraw.Draw(img, "RGBA")
    top = base_y - hgt
    grad = Image.new("RGB", (int(wdt), int(hgt)))
    px = np.zeros((int(hgt), int(wdt), 3), dtype=np.uint8)
    for i in range(int(wdt)):
        t = i / max(1, wdt - 1)
        v = 60 + 170 * abs(math.sin(t * math.pi * 2.2 + hue_shift))
        px[:, i] = (int(v * 0.75), int(v * 0.85), int(min(255, v * 1.15)))
    grad = Image.fromarray(px, "RGB")
    img.paste(grad, (int(x), int(top)))
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(x, top), (x + wdt / 2, top - 42), (x + wdt, top)], fill=(210, 225, 255, 255))
    d.line([x, top, x, base_y], fill=(150, 240, 255, 220), width=3)
    d.line([x + wdt, top, x + wdt, base_y], fill=(255, 150, 230, 180), width=2)
    # neon windows
    rng = np.random.default_rng(int(x) + int(hgt))
    for _ in range(int(hgt / 46)):
        wy = rng.uniform(top + 30, base_y - 20)
        ww = rng.uniform(8, wdt * 0.5)
        col = rng.choice([(120, 240, 255), (255, 120, 230), (255, 220, 120), (150, 255, 190)])
        d.rectangle([x + 8, wy, x + 8 + ww, wy + 5], fill=tuple(col) + (230,))
    return img

# ---------- shots ----------

def shot1():
    img = vgrad(W, H, [(0, (8, 4, 26)), (0.45, (38, 12, 78)), (0.8, (10, 16, 60)), (1, (4, 6, 24))])
    img = nebula(img, 11, [(360, 420, 320, (150, 60, 220), 0.85), (180, 260, 220, (40, 140, 255), 0.7),
                            (560, 700, 280, (255, 80, 190), 0.75), (360, 1000, 260, (60, 220, 200), 0.5)])
    img = stars(img, 21, 320)
    img = sigil(img, 360, 520, 330, color=(130, 235, 255), lw=6, seed=3)
    img = add_glow(img, 360, 520, 200, (140, 120, 255), 0.55)
    img = ground_shadow(img, 360, 1080, 1.5)
    img = traveller(img, 360, 1080, s=1.55, staff=True)
    img = add_glow(img, 360, 1060, 90, (120, 230, 255), 0.35)
    return img

def shot2():
    img = vgrad(W, H, [(0, (10, 8, 40)), (0.5, (30, 20, 90)), (1, (6, 20, 50))])
    img = nebula(img, 22, [(360, 300, 300, (90, 60, 220), 0.8), (120, 700, 240, (30, 180, 220), 0.6),
                            (620, 200, 220, (255, 90, 200), 0.55)])
    img = stars(img, 32, 220)
    # crystal sea
    sea = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(sea)
    d.polygon([(0, 1280), (0, 880), (720, 880), (720, 1280)], fill=(16, 60, 110, 255))
    for i in range(26):
        x = i * 30 - 10
        d.line([x, 900 + (i % 3) * 8, x + 90, 1240], fill=(90, 200, 255, 60), width=2)
    img = Image.alpha_composite(img.convert("RGBA"), sea).convert("RGB")
    rng = np.random.default_rng(42)
    for _ in range(9):
        crystal(img, rng.uniform(40, 680), rng.uniform(1000, 1240),
                rng.uniform(50, 110), rng.uniform(120, 260),
                (40, 120, 200), (140, 240, 255))
    # chrome bridge (perspective planks converging to horizon) + side rails
    d = ImageDraw.Draw(img, "RGBA")
    vx, vy = 360, 700
    for i in range(14):
        t = i / 13
        y = 700 + t * t * 560
        hw = 30 + t * 300
        c = int(90 + 130 * t)
        d.polygon([(vx - hw, y), (vx + hw, y), (vx + hw * 1.06, y + 26), (vx - hw * 1.06, y + 26)],
                  fill=(c, int(c * 1.05), min(255, int(c * 1.25))))
        d.line([vx - hw, y, vx + hw, y], fill=(160, 240, 255, 200), width=2)
    # glowing side rails + posts so it reads as a bridge, not a ladder
    d.line([vx - 34, vy + 6, vx - 330, 1264], fill=(150, 235, 255, 230), width=6)
    d.line([vx + 34, vy + 6, vx + 330, 1264], fill=(255, 150, 230, 200), width=6)
    for i in range(6):
        t = i / 5
        y = 700 + t * t * 560
        hw = 30 + t * 300
        d.line([vx - hw, y, vx - hw, y - 46 - t * 40], fill=(170, 240, 255, 200), width=4)
        d.line([vx + hw, y, vx + hw, y - 46 - t * 40], fill=(170, 240, 255, 200), width=4)
    img = traveller(img, 360, 1000, s=1.05, staff=True, facing=1)
    img = add_glow(img, 360, 700, 150, (120, 200, 255), 0.4)
    return img

def shot3():
    img = vgrad(W, H, [(0, (20, 6, 44)), (0.5, (60, 16, 100)), (1, (8, 8, 30))])
    img = nebula(img, 33, [(360, 500, 300, (200, 70, 220), 0.8), (150, 900, 220, (50, 140, 255), 0.55)])
    img = stars(img, 43, 180)
    img = sigil(img, 360, 560, 300, color=(255, 190, 120), lw=6, seed=5, rot=0.35)
    img = sigil(img, 360, 560, 190, color=(140, 240, 255), lw=4, seed=6, rot=-0.3)
    img = add_glow(img, 360, 560, 170, (255, 180, 90), 0.5)
    # traveller's reaching arm + sleeve from bottom right (large, lit, clearly visible)
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(720, 1280), (600, 1220), (520, 940), (580, 880), (680, 1120), (720, 1080)], fill=(64, 32, 108, 255))
    d.polygon([(600, 1220), (520, 940), (560, 920), (630, 1180)], fill=(110, 60, 170, 255))
    d.ellipse([528, 862, 592, 930], fill=(40, 20, 80, 255))
    # open hand reaching toward the ring, fingers spread
    d.ellipse([516, 830, 566, 888], fill=(225, 195, 245, 255))
    for f in range(5):
        d.ellipse([500 + f * 12, 806 + (f % 2) * 8, 522 + f * 12, 836 + (f % 2) * 8], fill=(235, 205, 250, 255))
    img = add_glow(img, 530, 850, 70, (255, 200, 120), 0.55)
    img = add_glow(img, 360, 560, 120, (255, 200, 120), 0.4)
    return img

def shot4():
    img = vgrad(W, H, [(0, (6, 4, 30)), (0.5, (24, 10, 70)), (0.75, (60, 20, 90)), (1, (10, 8, 30))])
    img = nebula(img, 44, [(360, 260, 300, (120, 60, 230), 0.8), (600, 500, 200, (255, 90, 180), 0.5)])
    img = stars(img, 54, 200)
    img = add_glow(img, 360, 240, 190, (200, 120, 255), 0.5)
    base = 1180
    towers = [(30, 150, 620), (150, 190, 780), (300, 170, 900), (430, 210, 700), (580, 130, 560)]
    for i, (x, wdt, hgt) in enumerate(towers):
        chrome_tower(img, x, base, wdt, hgt, hue_shift=i * 0.9)
    # crystal spires between towers
    rng = np.random.default_rng(64)
    for _ in range(7):
        crystal(img, rng.uniform(60, 660), base, rng.uniform(40, 80), rng.uniform(150, 320),
                (60, 60, 160), (255, 140, 230))
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(0, 1280), (0, 1180), (720, 1180), (720, 1280)], fill=(8, 8, 26, 255))
    img = traveller(img, 360, 1180, s=0.9, staff=False)
    return img

def shot5():
    img = vgrad(W, H, [(0, (30, 8, 50)), (0.5, (90, 30, 110)), (1, (8, 6, 26))])
    img = nebula(img, 55, [(360, 400, 320, (230, 90, 220), 0.85), (180, 800, 240, (60, 120, 255), 0.6),
                            (560, 900, 240, (255, 160, 80), 0.5)])
    img = stars(img, 65, 300)
    # starburst rays from the staff tip (traveller s=1.5, base 1120 -> tip ~456,574)
    cx, cy = 456, 574
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rng = np.random.default_rng(75)
    for i in range(28):
        a = 2 * math.pi * i / 28 + rng.uniform(-0.06, 0.06)
        ln = rng.uniform(260, 620)
        wdt = rng.uniform(3, 10)
        x2, y2 = cx + math.cos(a) * ln, cy + math.sin(a) * ln
        col = (255, 230, 160) if i % 3 else (150, 230, 255)
        d.line([cx, cy, x2, y2], fill=col + (170,), width=int(wdt))
    layer = layer.filter(ImageFilter.GaussianBlur(4))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    img = add_glow(img, cx, cy, 260, (255, 220, 150), 0.9)
    img = add_glow(img, cx, cy, 110, (255, 255, 255), 0.9)
    img = ground_shadow(img, 360, 1120, 1.5)
    img = traveller(img, 360, 1120, s=1.5, staff=True)
    # bright orb exactly at the staff tip, feeding the burst
    img = add_glow(img, 456, 574, 60, (255, 240, 190), 0.8)
    return img

def shot6():
    img = vgrad(W, H, [(0, (8, 20, 50)), (0.5, (20, 40, 110)), (1, (30, 8, 60))])
    img = nebula(img, 66, [(360, 400, 320, (60, 200, 220), 0.8), (150, 800, 240, (150, 70, 230), 0.6),
                            (580, 700, 220, (255, 120, 200), 0.5)])
    img = stars(img, 76, 240)
    # portal ring
    img = sigil(img, 360, 480, 260, color=(120, 255, 220), lw=6, seed=8, rot=0.2)
    img = add_glow(img, 360, 480, 180, (90, 255, 210), 0.5)
    # sky guardian: original serpentine wisp with wings of light
    d = ImageDraw.Draw(img, "RGBA")
    body = []
    for t in np.linspace(0, 1, 40):
        x = 180 + t * 360
        y = 480 + math.sin(t * math.pi * 2.2) * 90 - t * 60
        body.append((x, y))
    for i in range(len(body) - 1):
        wdt = max(3, int(44 * (1 - i / len(body)) + 6))
        col = (int(150 + 105 * i / len(body)), int(235 - 60 * i / len(body)), 255)
        d.line([body[i], body[i + 1]], fill=col + (255,), width=wdt)
    for i in range(0, len(body), 4):
        d.ellipse([body[i][0] - 7, body[i][1] - 7, body[i][0] + 7, body[i][1] + 7],
                  fill=(255, 240, 180, 255))
    hx, hy = body[-1]
    d.ellipse([hx - 38, hy - 32, hx + 38, hy + 32], fill=(190, 240, 255, 255))
    d.ellipse([hx + 12, hy - 12, hx + 28, hy + 2], fill=(30, 10, 60, 255))  # eye
    d.ellipse([hx + 15, hy - 9, hx + 25, hy + 0], fill=(140, 250, 255, 255))
    # wings of light
    for sgn in (-1, 1):
        d.polygon([(hx - 10 * sgn, hy), (hx - 190 * sgn, hy - 130), (hx - 120 * sgn, hy + 30)],
                  fill=(120, 220, 255, 150))
        d.polygon([(hx - 10 * sgn, hy + 10), (hx - 160 * sgn, hy + 90), (hx - 100 * sgn, hy - 10)],
                  fill=(255, 160, 230, 130))
    img = add_glow(img, int(hx), int(hy), 90, (160, 230, 255), 0.5)
    img = ground_shadow(img, 360, 1160, 1.2)
    img = traveller(img, 360, 1160, s=0.95, staff=True)
    return img

def shot7():
    img = vgrad(W, H, [(0, (4, 4, 24)), (0.45, (26, 10, 70)), (1, (6, 14, 44))])
    img = nebula(img, 77, [(360, 600, 340, (140, 60, 220), 0.85), (120, 300, 220, (40, 160, 255), 0.65),
                            (600, 1000, 260, (255, 100, 180), 0.6)])
    img = stars(img, 87, 320)
    # planets
    for (px, py, pr, c1, c2) in [(150, 300, 90, (255, 190, 120), (180, 90, 40)),
                                 (570, 950, 120, (140, 220, 255), (50, 90, 180)),
                                 (600, 220, 55, (255, 150, 220), (150, 60, 130))]:
        d = ImageDraw.Draw(img)
        d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=c2)
        d.ellipse([px - pr, py - pr, px + pr * 0.6, py + pr * 0.6], fill=c1)
        d.ellipse([px - pr, py - pr, px + pr, py + pr], outline=(255, 255, 255, 90))
    # ringed planet
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([480, 830, 660, 1010], fill=(90, 160, 220, 255))
    d.ellipse([480, 830, 600, 950], fill=(170, 220, 255, 255))
    d.ellipse([440, 880, 700, 960], outline=(220, 240, 255, 220), width=8)
    # nebula ribbons
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for k, col in enumerate([(255, 120, 220, 90), (120, 220, 255, 90), (255, 200, 120, 70)]):
        pts = [(x, 500 + k * 160 + math.sin(x / 90 + k) * 60) for x in range(0, 721, 20)]
        d.line(pts, fill=col, width=26)
    layer = layer.filter(ImageFilter.GaussianBlur(18))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    # floating traveller (no ground)
    img = traveller(img, 360, 760, s=1.25, staff=True)
    img = add_glow(img, 360, 700, 130, (150, 220, 255), 0.45)
    return img

def shot8():
    img = vgrad(W, H, [(0, (10, 4, 30)), (0.45, (50, 14, 90)), (1, (6, 6, 22))])
    img = nebula(img, 88, [(360, 460, 340, (170, 70, 240), 0.9), (150, 250, 220, (50, 150, 255), 0.7),
                            (580, 750, 260, (255, 90, 190), 0.7)])
    img = stars(img, 98, 320)
    img = sigil(img, 360, 540, 320, color=(150, 240, 255), lw=6, seed=9, rot=0.1)
    img = sigil(img, 360, 540, 210, color=(255, 170, 220), lw=4, seed=10, rot=-0.25)
    img = add_glow(img, 360, 540, 220, (170, 140, 255), 0.6)
    img = ground_shadow(img, 360, 1100, 1.6)
    img = traveller(img, 360, 1100, s=1.6, staff=True, facing=1)
    img = add_glow(img, 360, 1080, 100, (140, 230, 255), 0.4)
    return img

SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]

def render_shots():
    for i, fn in enumerate(SHOTS, 1):
        p = os.path.join(SHOTS_DIR, f"shot{i}.png")
        fn().save(p)
        print("shot", i, p)

# ---------- audio: original synth pad ----------
def make_audio(path, duration):
    sr = 44100
    t = np.arange(int(sr * duration)) / sr
    # chord progression (Hz): Am9 -> Fmaj7 -> Cmaj7 -> G6, 4 bars
    chords = [
        [110.0, 164.81, 196.0, 246.94, 293.66],
        [87.31, 174.61, 220.0, 261.63, 329.63],
        [130.81, 164.81, 196.0, 246.94, 329.63],
        [98.0, 146.83, 196.0, 246.94, 293.66],
    ]
    bar = duration / 4
    sig = np.zeros_like(t)
    for ci, chord in enumerate(chords):
        m = (t >= ci * bar) & (t < (ci + 1) * bar)
        tt = t - ci * bar
        env = np.minimum(1.0, tt / 1.2) * np.minimum(1.0, (bar - tt) / 1.5 + 0.15)
        for f in chord:
            sig[m] += 0.16 * np.sin(2 * np.pi * f * tt[m]) * env[m]
            sig[m] += 0.05 * np.sin(2 * np.pi * f * 2.0 * tt[m]) * env[m]
    # slow shimmer: detuned high sine sweeping
    sig += 0.03 * np.sin(2 * np.pi * (880 + 40 * np.sin(2 * np.pi * t / 11)) * t)
    sig = sig / np.max(np.abs(sig)) * 0.6
    stereo = np.stack([sig, sig * 0.94], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print("audio", path, duration)

def build_video():
    render_shots()
    seg_dur = 6.0
    n = len(SHOTS)
    xfade = 0.5
    total = n * seg_dur - (n - 1) * xfade
    print("total duration", total)
    # per-shot zoompan segments
    seg_files = []
    for i in range(1, n + 1):
        seg = os.path.join(OUT, f"seg{i}.mp4")
        zin = i % 2 == 0  # alternate zoom in / out (fast scale+crop, not zoompan)
        if zin:
            # crop window shrinks 1296x2304 -> 1080x1920 over 6s (zoom in)
            vf = ("scale=1296:2304,"
                  "crop=w='1296-216*n/179':h='2304-384*n/179':x='(in_w-ow)/2':y='(in_h-oh)/2',"
                  "scale=1080:1920")
        else:
            # crop window grows 1080x1920 -> 1296x2304 (zoom out)
            vf = ("scale=1296:2304,"
                  "crop=w='1080+216*n/179':h='1920+384*n/179':x='(in_w-ow)/2':y='(in_h-oh)/2',"
                  "scale=1080:1920")
        cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-t", str(seg_dur),
               "-i", os.path.join(SHOTS_DIR, f"shot{i}.png"),
               "-vf", vf,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", seg]
        subprocess.run(cmd, check=True)
        seg_files.append(seg)
        print("segment", i, seg)
    # xfade chain
    inputs = []
    for s in seg_files:
        inputs += ["-i", s]
    filt = ""
    prev = "[0:v]"
    off = 0.0
    for i in range(1, n):
        off = i * seg_dur - i * xfade
        filt += f"{prev}[{i}:v]xfade=transition=fade:duration={xfade}:offset={off:.2f}[v{i}];"
        prev = f"[v{i}]"
    filt = filt + f"{prev}format=yuv420p[vout]"
    audio = os.path.join(OUT, "pad.wav")
    make_audio(audio, total)
    out = os.path.join(OUT, "video.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y"] + inputs + [
        "-i", audio, "-filter_complex", filt,
        "-map", "[vout]", "-map", f"{n}:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k", "-shortest", out]
    subprocess.run(cmd, check=True)
    print("video", out)
    for f in seg_files + [audio]:
        os.remove(f)
    return out

if __name__ == "__main__":
    build_video()
