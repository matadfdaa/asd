"""Skia drawing tools and cached textures for the 576-unit animation stage."""

from contextlib import contextmanager
from functools import lru_cache
from math import cos, sin, tau
from random import Random

import cv2
import numpy as np
import skia

from plates import MEDIA

WHITE = 0xFFFFFF
MINT = 0x64FFDA
GOLD = 0xFFD789
RGBA = skia.ColorType.kRGBA_8888_ColorType
LINEAR = skia.SamplingOptions(skia.FilterMode.kLinear)
RECT = skia.Rect.MakeXYWH


def ramp(value, start, end):
    return min(1, max(0, (value - start) / (end - start)))


def ease(value, start, end):
    phase = ramp(value, start, end)
    return phase * phase * (3 - 2 * phase)


def tint(color, alpha):
    return (round(255 * min(1, max(0, alpha))) << 24) | color


def brush(color, alpha=1, stroke=0):
    paint = skia.Paint(Color=tint(color, alpha), AntiAlias=True)
    if stroke:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(stroke)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
    return paint


@contextmanager
def place(canvas, left=0, top=0, scale=1, rotation=0):
    canvas.save()
    canvas.translate(left, top)
    canvas.rotate(rotation)
    canvas.scale(scale, scale)
    try:
        yield
    finally:
        canvas.restore()


@lru_cache(None)
def asset(name):
    return skia.Image.open(str(MEDIA / (name + ".png")))


def picture(canvas, image, left=0, top=0, width=576, height=None, alpha=1, color=None):
    if alpha <= 0:
        return
    if isinstance(image, str):
        image = asset(image)
    paint = brush(WHITE, alpha)
    if color is not None:
        paint.setColorFilter(skia.ColorFilters.Blend(tint(color, 1), skia.BlendMode.kSrcIn))
    if height is None:
        height = width * image.height() / image.width()
    canvas.drawImageRect(image, RECT(left, top, width, height), LINEAR, paint)


def mark(canvas, center, level, size, color=WHITE, alpha=1, angle=0):
    with place(canvas, center, level, 1, angle):
        picture(canvas, "mark", -size / 2, -size / 2, size, color=color, alpha=alpha)


def glow(canvas, center, level, radius, color, alpha, aspect=1):
    if alpha <= 0 or radius <= 0:
        return
    paint = brush(WHITE)
    paint.setShader(
        skia.GradientShader.MakeRadial(
            (0, 0), radius, [tint(color, alpha), tint(color, alpha * 0.39), tint(color, 0)], [0, 0.39, 1]
        )
    )
    paint.setBlendMode(skia.BlendMode.kScreen)
    with place(canvas, center, level):
        canvas.scale(1, aspect)
        canvas.drawCircle(0, 0, radius, paint)


def spark(canvas, center, level, radius, color=MINT, alpha=1):
    glow(canvas, center, level, radius, color, 0.48 * alpha)
    glow(canvas, center, level, radius * 2, color, 0.95 * alpha, 0.025)
    glow(canvas, center, level, radius * 0.08, color, 0.68 * alpha, 5)
    glow(canvas, center, level, radius * 0.22, WHITE, alpha)
    canvas.drawCircle(center, level, radius * 0.04, brush(WHITE, alpha))


@lru_cache(None)
def typeface(style):
    family = {"clock": "Liberation Serif", "code": "DejaVu Sans Mono"}.get(style, "Liberation Sans")
    weight = {
        "normal": skia.FontStyle.Normal,
        "code": skia.FontStyle.Normal,
        "italic": skia.FontStyle.BoldItalic,
    }.get(style, skia.FontStyle.Bold)
    return skia.Typeface.MakeFromName(family, weight())


def text(canvas, label, center, baseline, size, color=WHITE, alpha=1, style="bold", align="center"):
    font = skia.Font(typeface(style), size)
    font.setLinearMetrics(True)
    font.setSubpixel(True)
    left = center - (font.measureText(label) / 2 if align == "center" else 0)
    canvas.drawString(label, left, baseline, font, brush(color, alpha))


def polygon(canvas, points, paint):
    path = skia.Path()
    path.addPoly(points, True)
    canvas.drawPath(path, paint)


@lru_cache(None)
def particles(count):
    random = Random(151)
    return [(random.random() * tau, random.random(), random.random()) for _ in range(count)]


def stars(canvas, travel, count=500, alpha=1, streak=0.008):
    for angle, distance, weight in particles(count):
        depth = (distance - travel * (0.36 + weight)) % 1
        radius = 53 / (depth + 0.115) - 42
        delta = max(0.25, streak * radius)
        side, vertical = cos(angle), sin(angle)
        paint = brush(MINT if weight > 0.91 else WHITE, alpha * (1 - depth) ** 0.7, 0.24 + weight**5 * 2)
        canvas.drawLine(
            288 + side * radius,
            288 + vertical * radius,
            288 + side * (radius + delta),
            288 + vertical * (radius + delta),
            paint,
        )


@lru_cache(None)
def iris():
    rows, cols = np.mgrid[-500:500, -500:500].astype("float32") / 500
    radius = np.hypot(cols, rows)
    theta = (np.arctan2(rows, cols) / tau + 0.5) * 1000
    random = np.random.default_rng(5)

    def fibers(height, width):
        values = random.normal(size=(height, width)).astype("float32")
        return cv2.remap(
            values, theta * width / 1000, radius * height, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP
        )

    theta += 3 * fibers(5, 44)
    detail = sum(
        fibers(height, width) * strength
        for height, width, strength in [(6, 75, 23), (12, 260, 29), (18, 470, 20), (48, 803, 17)]
    )
    value = (116 + detail + 24 * np.sin(radius * 34 + fibers(3, 62) * 2)) * (0.89 + 0.32 * cols - 0.37 * rows)
    value *= np.clip((radius - 0.276) * 21, 0, 1) * np.clip((0.98 - radius) * 7, 0, 1)
    image = np.stack(
        [value * 0.72 + 3, value * 1.12 + 5, value * 1.06 + 6, 255 * np.clip((1 - radius) * 12, 0, 1)], axis=2
    )
    return skia.Image.fromarray(np.uint8(image.clip(0, 255)), colorType=RGBA)


@lru_cache(None)
def earth_maps():
    base = cv2.cvtColor(cv2.imread(str(MEDIA / "earth.jpg")), cv2.COLOR_BGR2RGB)
    rows, cols = np.mgrid[-304:304, -304:304].astype("float32") / 302
    distance = np.hypot(rows, cols)
    depth = np.sqrt(np.maximum(0, 1 - distance**2))
    latitude = np.arcsin((rows * 0.94 - depth * 0.341).clip(-1, 1))
    longitude = np.arctan2(cols, depth * 0.94 + rows * 0.341)
    light = np.clip(0.65 * depth - 0.63 * cols - 0.35 * rows + 0.08, 0.08, 1.1)
    haze = ((1 - depth) ** 3)[:, :, None] * np.array([142, 236, 255], np.float32)
    return (
        base,
        (longitude / tau + 0.5) * 2048,
        (latitude * 2 / tau + 0.5) * 1024,
        light[:, :, None],
        haze,
        np.clip((1 - distance) * 200, 0, 1) * 255,
    )


def planet(canvas, frame, radius, emblem):
    base, longitude, latitude, light, haze, opacity = earth_maps()
    texture = cv2.remap(
        base, longitude + ((frame - 100) * 20) % 2048, latitude, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )
    rgb = texture * light * np.array([0.89, 1.28, 1.46], np.float32) + haze + [1, 7, 12]
    ball = skia.Image.fromarray(np.uint8(np.dstack((rgb.clip(0, 255), opacity))), colorType=RGBA)
    glow(canvas, 0, 0, radius * 1.5, 0x62CAFF, 0.44)
    with place(canvas, 0, 0, radius / 100, -19):
        picture(canvas, ball, -101, -101, 202)
        canvas.drawCircle(0, 0, 99.7, brush(0xD2F6FF, 0.56, 1.1))
        canvas.drawOval(RECT(-130, -32, 260, 64), brush(MINT, 0.41, 1))
        for index in range(4):
            angle = 0.073 * frame + index * tau / 4
            spark(canvas, 130 * cos(angle), 32 * sin(angle), 13)
    if emblem:
        glow(canvas, 0, 0, radius * 0.75, MINT, 0.35 * emblem)
        mark(canvas, 0, 0, radius * 0.81, WHITE, emblem, 13 * (1 - emblem))
