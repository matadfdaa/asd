"""Optical pass for render.py: timed lens moves, exposure, halation and shutter integration."""

from functools import lru_cache
from math import cos, exp, sin

import cv2
import numpy as np
import skia

from graphics import ease

HITS = (
    0,
    23,
    36,
    49,
    61,
    75,
    107,
    115,
    124,
    145,
    156,
    168,
    181,
    192,
    204,
    216,
    231,
    241,
    250,
    265,
    284,
    297,
    309,
    321,
    333,
    347,
    359,
    373,
    382,
    391,
    400,
    409,
    427,
    450,
    465,
    488,
    500,
    514,
    535,
    552,
    568,
)
CUTS = (0, 23, 36, 51, 75, 107, 145, 168, 181, 213, 250, 284, 320, 359, 391, 427, 465, 500, 535, 567, 600)


def bump(frame, peak, spread):
    return exp(-(((frame - peak) / spread) ** 2))


def intensity(frame):
    return max(bump(frame, instant, 2.8) for instant in CUTS)


def flash(frame):
    return max(bump(frame, instant, 1.1) for instant in (1, 51, 107, 149, 181, 215, 284, 359, 427, 501, 568))


def shot(draw, frame, size, shake):
    surface = skia.Surface(size, size)
    canvas = surface.getCanvas()
    canvas.clear(0xFF020407)
    canvas.scale(size / 576, size / 576)
    canvas.translate(288 + shake * 5 * sin(frame * 1.42), 288 + shake * 7 * cos(frame * 0.87))
    canvas.rotate(shake * 1.4 * sin(frame * 0.78))
    canvas.scale(1 + 0.065 * shake, 1 + 0.065 * shake)
    canvas.translate(-288, -288)
    draw(canvas, frame)
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kBGRA_8888_ColorType)
    return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)


def shutter(draw, frame, size):
    shake = max(bump(frame, instant, 2.15) for instant in HITS)
    fast = intensity(frame) > 0.2 or 13 < frame < 75 or 181 < frame < 283 or 359 < frame < 429
    if not fast:
        return shot(draw, frame, size, shake)
    count = 5 if intensity(frame) > 0.44 else 3
    exposure = 0.61 if frame < 567 else 0.32
    accumulated = np.zeros((size, size, 3), np.uint16)
    for index in range(count):
        time = frame + exposure * ((index + 0.5) / count - 0.5)
        accumulated += shot(draw, time, size, shake)
    return cv2.convertScaleAbs(accumulated, alpha=1 / count)


@lru_cache(None)
def lens_maps(size):
    rows, cols = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j].astype("float32")
    radius = (rows**2 + cols**2) * 0.5
    edge = np.uint8(np.clip((radius - 0.22) * 310, 0, 205))
    vignette = np.uint8(255 * (1 - 0.53 * radius**1.63))
    noise = np.random.default_rng(11).normal(0, 2.7, (size, size)).astype("int16")
    return cv2.merge([edge] * 3), cv2.merge([vignette] * 3), noise


def sweep(pixels, frame, weight):
    size = pixels.shape[0]
    side = size // 2
    reduced = cv2.resize(pixels, (side, side), interpolation=cv2.INTER_AREA)
    spin = 1 if 167 < frame < 284 or 358 < frame < 425 else -0.22
    direction = 1 if sin(frame * 0.081) > 0 else -1
    for step in (0.004, 0.009, 0.018, 0.036, 0.072, 0.144):
        matrix = cv2.getRotationMatrix2D(
            (side / 2, side / 2), step * weight * spin * 66, 1 + 1.42 * step * weight
        )
        if 275 < frame < 429 or 455 < frame < 503:
            matrix[0, 2] += direction * step * side * weight * 0.89
        shifted = cv2.warpAffine(reduced, matrix, (side, side), borderMode=cv2.BORDER_REFLECT_101)
        reduced = cv2.addWeighted(shifted, 0.5, reduced, 0.5, 0)
    soft = cv2.resize(reduced, (size, size))
    return cv2.addWeighted(soft, weight**0.61, pixels, 1 - weight**0.61, 0)


def halation(pixels, light):
    size = pixels.shape[0]
    small = cv2.resize(pixels, (size // 4, size // 4), interpolation=cv2.INTER_AREA)
    lights = cv2.subtract(small, (115, 106, 124, 0))
    close = cv2.GaussianBlur(lights, (0, 0), 2.3)
    far = cv2.GaussianBlur(cv2.resize(lights, (size // 16, size // 16)), (0, 0), 3.6)
    streaks = cv2.GaussianBlur(far, (45, 3), 15, 1)
    far = cv2.addWeighted(far, 0.57, streaks, 0.36, 0)
    glow = cv2.addWeighted(close, 0.52, cv2.resize(far, small.shape[:2]), 1.04, 0)
    return cv2.addWeighted(pixels, 0.95, cv2.resize(glow, (size, size)), light, 0)


def grade(pixels, frame):
    size = pixels.shape[0]
    edge, vignette, noise = lens_maps(size)
    pull = intensity(frame)
    if frame > 605:
        return halation(pixels, 0.21)
    if 145 <= frame < 181:
        rng = np.random.default_rng(int(frame * 1.5))
        for _ in range(8):
            row = rng.integers(size)
            strip = pixels[row : row + rng.integers(3, 38)]
            strip[:] = np.roll(strip, rng.integers(-39, 41), axis=1)
    if 145 < frame < 147 or 213 < frame < 215 or 426 < frame < 427:
        pixels = 255 - pixels
    if pull > 0.025:
        pixels = sweep(pixels, frame, pull * 0.93)
    depth = 1.3 + pull * 5 + 4 * bump(frame, 312, 4) + 5 * bump(frame, 459, 4)
    small = cv2.resize(pixels, (size // 3, size // 3))
    soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), depth), (size, size))
    pixels = cv2.add(cv2.multiply(pixels, 255 - edge, scale=1 / 255), cv2.multiply(soft, edge, scale=1 / 255))
    split = round(size * (0.00086 + 0.006 * pull + 0.003 * bump(frame, 160, 18)))
    pixels[:, :, 0] = np.roll(pixels[:, :, 0], split, axis=1)
    pixels[:, :, 2] = np.roll(pixels[:, :, 2], -split, axis=1)
    pixels = halation(pixels, 0.49 + 0.84 * pull)
    pixels = cv2.multiply(pixels, vignette, scale=1 / 255)
    energy = flash(frame)
    if energy > 0.001:
        pixels = cv2.convertScaleAbs(pixels, alpha=1 + 0.29 * energy, beta=135 * energy)
    if 559 <= frame < 567:
        pixels = cv2.convertScaleAbs(pixels, alpha=1 - ease(frame, 559, 567))
    grain = np.roll(noise, (int(frame * 137), int(frame * 159)), axis=(0, 1))
    return cv2.add(pixels, cv2.merge([grain] * 3), dtype=cv2.CV_8U)
