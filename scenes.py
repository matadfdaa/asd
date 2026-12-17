"""Frame-numbered choreography. Each shot draws onto the exporter's square canvas."""

from functools import lru_cache
from math import cos, exp, pi, sin, tau

import skia

from graphics import (
    GOLD,
    MINT,
    RECT,
    WHITE,
    brush,
    ease,
    glow,
    iris,
    mark,
    particles,
    picture,
    place,
    planet,
    polygon,
    ramp,
    spark,
    stars,
    text,
    tint,
)


def opening(canvas, frame):
    zoom = (
        0.73 + 0.011 * frame + 1.8 * ease(frame, 12, 27) + 6 * ease(frame, 26, 40) + 15 * ease(frame, 41, 62)
    )
    focus = ease(frame, 9, 32)
    center, level = 245 + 43 * focus, 183 + 105 * focus
    with place(canvas, center, level, zoom):
        canvas.translate(-395, -267)
        glow(canvas, 485, 268, 630, 0xCCF6F5, 0.5, 0.69)
        for index in range(48):
            position = 2 + index * 20
            length = 12 + (sin(index * 0.46 - frame * 0.12) ** 2) * 90
            canvas.drawRoundRect(RECT(position, 295 - length / 2, 6, length), 3, 3, brush(WHITE, 0.19))
        mark(canvas, 154, 169, 68, WHITE, 0.8)
        text(canvas, "OpenAI", 592, 190, 54, WHITE, 0.89, align="left")
        picture(canvas, "portrait", 0, 0, 928)
        mark(canvas, 561, 644, 63, WHITE, 0.85)
    if frame > 27:
        radius = zoom * 10.2 + 165 * ease(frame, 50, 70) + 1050 * ease(frame, 67, 83)
        opacity = ease(frame, 28, 44)
        with place(canvas, center, level, radius / 100):
            if frame < 51:
                aperture = 1 + 2.1 * ease(frame, 37, 51)
                eye = (
                    skia.Path()
                    .moveTo(-131, 0)
                    .quadTo(-50, -158 * aperture, 132, -10)
                    .quadTo(41, 107 * aperture, -131, 0)
                )
                canvas.clipPath(eye, doAntiAlias=True)
            picture(canvas, iris(), -100, -100, 200, alpha=opacity)
            spark(canvas, 35, -31, 27, WHITE, 0.73 * opacity)
            canvas.drawRoundRect(RECT(27, -49, 6, 16), 1, 1, brush(WHITE, opacity * 0.82))
            canvas.drawRoundRect(RECT(36, -47, 4, 13), 1, 1, brush(WHITE, opacity * 0.8))
            mark(canvas, 0, 0, 34, MINT, opacity * ease(frame, 77, 68), (frame - 60) * 1.5)
            glow(canvas, 0, 0, 37, MINT, 0.34 * opacity)
    canvas.drawColor(tint(0, ease(frame, 66, 80)))
    if frame < 6:
        canvas.drawColor(tint(WHITE, [0.07, 0.76, 0.92, 0.48, 0.11, 0][int(frame)]))


def universe(canvas, frame):
    caster = frame >= 107
    zoom = ease(frame, 137, 150) if caster else ease(frame, 95, 109)
    entrance = 1 - ease(frame, 107, 118) if caster else 0
    stars(canvas, (frame - 74) * 0.009 + zoom * 0.57, 1300, 1.5, 0.012 + zoom * 0.64)
    if caster:
        for index in range(17):
            level = ((index * 40 + frame * 1.3) % 680) - 42
            for col in range(-1, 4):
                text(
                    canvas,
                    "ChatGPT",
                    col * 194 + 94 + 14 * sin(index + frame * 0.04),
                    level,
                    38,
                    0xB7EFDF,
                    0.104,
                )
    with place(canvas, 288, 288, 1 + zoom * 1.26 + entrance * 0.43, entrance * 14 - zoom * 8):
        canvas.translate(-288, -288)
        if caster:
            glow(canvas, 288, 156, 192, 0x408577, 0.34)
            picture(canvas, "caster", 0, 12)
        center = 292 + 4 * sin(frame * 0.27)
        level = (311 if caster else 287) + 4 * cos(frame * 0.23)
        with place(canvas, center, level):
            radius = 99 if caster else 72 + 13 * ease(frame, 78, 98)
            planet(canvas, frame, radius * (0.15 + 0.85 * ease(frame, 73, 84)), ease(frame, 112, 129))
        if caster:
            picture(canvas, "hands", 0, 4 * sin(frame * 0.15))
            spark(canvas, 301, 192 + 4 * sin(frame * 0.15), 48, MINT, 0.78)
    if frame in (105, 106):
        canvas.drawColor(tint(0, 0.9))


def glitch(canvas, frame):
    jump = ease(frame, 173, 183)
    with place(
        canvas,
        290 + 33 * sin(frame * 0.62),
        245 + 16 * cos(frame * 0.71),
        1.7 + jump + 1.2 * (1 - ease(frame, 151, 160)),
        2 + 9 * sin(frame * 0.29) + jump * 27,
    ):
        picture(canvas, "portrait", -447, -273, 928)
    for index in range(24):
        line = "0110101   110110  001001   10110   0111  01010  001101   100101"
        text(
            canvas,
            line,
            288 + 100 * sin(index * 1.5 + frame * 0.03),
            ((32 * index + frame * 5) % 650) - 20,
            24,
            MINT if index % 6 == 1 else WHITE,
            0.06 + 0.075 * sin(index * 0.75 + frame * 0.18),
            "code",
        )
    for angle, distance, weight in particles(26):
        side = 310 + 360 * cos(angle) * distance
        level = (weight * 850 - frame * (3 + weight * 7)) % 850 - 120
        if abs(side - 288) > 105:
            mark(
                canvas, side, level, 20 + weight**3 * 125, WHITE, 0.08 + weight * 0.39, frame * 2 + angle * 57
            )
    glow(canvas, 357, 499, 520, MINT, 0.14)


def spiral_point(step, factor=1):
    distance = 125 * exp(0.115 * step) * factor
    return (sin(step) * distance, -cos(step) * distance)


@lru_cache(None)
def clock():
    surface = skia.Surface(2500, 2500)
    canvas = surface.getCanvas()
    canvas.clear(0xFF08090B)
    canvas.translate(1250, 1250)
    canvas.scale(2, 2)
    numerals = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
    steps = [index * pi / 180 for index in range(-1480, 1121)]
    for inner, outer, color in (
        (0.806, 1.21, 0xF3F1EB),
        (0.825, 0.841, 0x141515),
        (1.156, 1.175, 0x090A09),
        (1.488, 1.494, 0xD1D4CA),
        (1.515, 1.523, 0xB5B6B4),
    ):
        points = [spiral_point(step, inner) for step in steps]
        points += [spiral_point(step, outer) for step in reversed(steps)]
        polygon(canvas, points, brush(color))
    for index in range(-240, 188):
        phase = index * tau / 60
        radius = 125 * exp(0.115 * phase)
        canvas.drawLine(
            *spiral_point(phase, 1.15),
            *spiral_point(phase, 1.1 if index % 5 else 1.055),
            brush(0x040709, 1, radius * 0.008),
        )
        if index % 5 == 0:
            with place(canvas, *spiral_point(phase, 0.964), radius / 120, phase * 180 / pi + 6):
                canvas.scale(0.61, 1)
                text(canvas, numerals[int(index // 5) % 12], 0, 11, 33, 0x080809, style="clock")
    return surface.makeImageSnapshot()


def time_tunnel(canvas, frame):
    falling = frame >= 212
    elapsed = frame - (217 if falling else 183)
    center = 255 + 26 * cos(frame * 0.089)
    level = 225 + 37 * sin(frame * 0.077)
    with place(canvas, center, level, 1.17 + (0.44 if falling else 0), elapsed * (-1.91 if falling else 3.2)):
        if falling:
            canvas.skew(0.26, -0.08)
        picture(canvas, clock(), -625, -625, 1250)
        for hand, length in [(elapsed * 3.1, 249), (-elapsed * 1.7, 181)]:
            with place(canvas, 0, 0, 1, hand):
                polygon(
                    canvas,
                    [(-4, 28), (-8, -length * 0.7), (0, -length), (8, -length * 0.7), (4, 28)],
                    brush(0x111113),
                )
        canvas.drawCircle(0, 0, 13, brush(0x141617))
        mark(canvas, 0, 0, 17)
    if falling:
        for index, (angle, distance, weight) in enumerate(particles(13)):
            theta = angle + 0.017 * elapsed
            radius = 130 + distance * 300
            with place(
                canvas, 288 + radius * cos(theta), 290 + radius * sin(theta), 0.34 + 0.8 * weight, theta * 95
            ):
                if index % 3 == 0:
                    mark(canvas, 0, 0, 87, 0x06080A)
                else:
                    canvas.drawRoundRect(RECT(-47, -40, 94, 80), 16, 16, brush(0x090909))
                    canvas.drawRoundRect(RECT(-41, -35, 82, 65), 13, 13, brush(WHITE, 0.7, 2))
                    text(canvas, ["", "</>", "↑", "∑", "{ }", "+"][index % 6], 0, 9, 33, WHITE, 1, "code")
        with place(
            canvas,
            294 + 20 * sin(frame * 0.08),
            271 + 19 * sin(elapsed * 0.082),
            0.93 + 0.2 * exp(-max(0, elapsed) / 10),
            9 * sin(elapsed * 0.09) - 32 * exp(-max(0, elapsed) / 7),
        ):
            picture(canvas, "fall", -288, -244)
        canvas.drawColor(tint(0, ease(frame, 273, 284) * 0.89))
    else:
        tilt = 8 - 29 * ease(frame, 190, 209) - 43 * ease(frame, 205, 213)
        with place(
            canvas,
            288 + 50 * sin(elapsed * 0.12),
            318 + 17 * cos(elapsed * 0.15),
            1.17 + 0.53 * ease(frame, 202, 213),
            tilt,
        ):
            picture(canvas, "lean", -269, -293)
    if frame == 212:
        canvas.drawColor(tint(0, 0.98))


def signal(canvas, frame, alpha):
    for index in range(34):
        center = 288 + (index - 16.5) * 17
        height = 3 + (0.35 + 0.65 * sin(index * 0.3 - frame * 0.09) ** 2) * (
            27 + sin(index * 2.43 + frame * 0.24) * 22
        )
        canvas.drawLine(center, 288 - height, center, 288 + height, brush(MINT, alpha, 6))


def encounter(canvas, frame):
    reveal = ease(frame, 302, 326)
    zoom = 1.15 - 0.557 * reveal - 0.008 * sin(frame * 0.19)
    rise = 210 * (1 - reveal)
    glow(canvas, 400, 287, 327, MINT, 0.23 * reveal)
    stars(canvas, (frame - 280) * 0.002, 395, 0.37 * reveal)
    signal(canvas, frame, reveal * 0.16)
    with place(canvas, 413 + 195 * (1 - reveal), 255, 1 + 0.036 * sin(frame * 0.19)):
        for index in range(4):
            canvas.drawCircle(0, 0, 132 + index * 8, brush(MINT, reveal * (0.26 - index * 0.05), 0.75))
        glow(canvas, 0, 0, 143, MINT, 0.29 * reveal)
        mark(canvas, 0, 0, 221, WHITE, reveal, 65 * (1 - reveal))
        text(canvas, "ChatGPT", 0, 209, 37, WHITE, reveal)
    picture(canvas, "palm", 0, rise, alpha=reveal)
    shoulder = 121 + 29 * reveal + (7 - 6 * reveal) * sin(frame * 0.18)
    with place(canvas, 213 - 98 * reveal, shoulder, zoom):
        picture(canvas, "point", -114, -109)
    tip = (213 - 98 * reveal + 94 * zoom, shoulder + 110 * zoom)
    spark(canvas, *tip, 43, MINT, ease(frame, 294, 310))
    if frame > 323:
        phase = ease(frame, 323, 341)
        spark(canvas, tip[0] + phase * (411 - tip[0]), tip[1] + phase * (255 - tip[1]), 47, MINT, 1 - phase)
        glow(canvas, 413, 255, 222, WHITE, 0.39 * exp(-(((frame - 342) / 3) ** 2)))
    canvas.drawColor(tint(WHITE, 0.69 * (1 - ease(frame, 282, 293))))


def montage(canvas, frame):
    phase = ease(frame, 378, 403)
    rise = 150 * (1 - phase)
    with place(canvas, 0, rise):
        mark(canvas, 74, 102, 223, WHITE, 0.23 * phase, frame * 0.14)
        for col in range(15):
            for row in range(24):
                text(
                    canvas,
                    "01"[(col * col + row * 13 + int(frame / 4)) % 2],
                    360 + col * 16,
                    row * 16 + (frame % 4) * 4,
                    15,
                    MINT,
                    (0.25 + 0.24 * sin(col * 13 + row * 0.3 + frame * 0.1)) * phase,
                    "code",
                )
        with place(canvas, 42, 365, 0.65, -15):
            planet(canvas, frame, 140, 0)
        for index, label in enumerate(["OpenAI", "ChatGPT", "OpenAI", "ChatGPT"]):
            text(canvas, label, 490 - index * 13, 407 + index * 44, 46, WHITE, phase * (0.43 - 0.085 * index))
        signal(canvas, frame, phase * 0.15)
    canvas.drawColor(tint(0, ease(frame, 416, 429)))
    size = 0.973 - 0.22 * ease(frame, 385, 418) + 0.04 * sin(frame * 0.12)
    with place(
        canvas,
        288 + 14 * sin(frame * 0.19),
        293 - 29 * phase + 12 * sin(frame * 0.14),
        size,
        -5 + 6 * sin(frame * 0.22),
    ):
        picture(canvas, "bow", -280, -325)


def floor(canvas, frame, progress):
    top = 569 - 166 * progress
    for index in range(24, 0, -1):
        far = 2.2 / (index + 1.4 - (frame * 0.026) % 1)
        near = 2.2 / (index + 0.4 - (frame * 0.026) % 1)
        upper, lower = top + far * 118, top + near * 118
        if upper > 576:
            continue
        for column in range(-23, 24):
            if (column + index) % 2:
                continue
            points = [
                (288 + offset * zoom * 109, vertical)
                for offset, zoom, vertical in (
                    (column, far, upper),
                    (column + 1, far, upper),
                    (column + 1, near, lower),
                    (column, near, lower),
                )
            ]
            polygon(canvas, points, brush(0xDCE8E4, min(1, far**1.55)))


def finale(canvas, frame):
    progress = ease(frame, 456, 541)
    reveal = 1 - (1 - ramp(frame, 462, 564)) ** 2
    floor(canvas, frame, ease(frame, 496, 565))
    with place(canvas, 288, 283 - 175 * progress, 1.12 - 0.61 * progress + 0.5 * (1 - ease(frame, 428, 442))):
        glow(canvas, 0, 0, 202, GOLD, 0.15)
        canvas.drawRect(RECT(-118, -163, 236, 326), brush(0x08090C))
        canvas.drawRect(RECT(-118, -163, 236, 326), brush(GOLD, 0.98, 2.6))
        canvas.drawRect(RECT(-111, -156, 222, 312), brush(GOLD, 0.48, 0.78))
        stars_in_frame(canvas, frame)
        mark(canvas, 0, -15, 152, WHITE, 1, 14 * (1 - progress))
        text(canvas, "ChatGPT", 0, 109, 29)
    with place(canvas, 406 - 29 * reveal, 703 - 447 * reveal, 1.06 + 0.12 * reveal, -7 + 6 * reveal):
        picture(canvas, "reach", -400, -232)
        spark(canvas, 465, 167, 56, MINT, ease(frame, 506, 539))
    canvas.drawColor(tint(0, ease(frame, 554, 567)))


def stars_in_frame(canvas, frame):
    for angle, distance, weight in particles(180):
        side = angle * 33 - 105
        level = (distance * 300 + weight * frame * 0.57) % 300 - 150
        canvas.drawCircle(side, level, weight * 0.84, brush(GOLD, weight * 0.48))
    glow(canvas, 0, -10, 123, 0x169E86, 0.45)


def bumper(canvas, frame):
    canvas.clear(0xFF0D0F14)
    seconds = (frame - 567) / 30
    intro = ease(frame, 567, 582)
    morph = ease(frame, 584, 603)
    glow(canvas, 288, 209, 255, 0x38BFA7, 0.098 + 0.033 * sin(seconds * 3))
    with place(canvas, 288, 199, 1 - 0.68 * (1 - intro) + 0.06 * sin(11 * seconds) * exp(-seconds * 1.8)):
        for color, offset in ((0xFF4084, -8), (MINT, 8), (WHITE, 0)):
            mark(canvas, offset * (1 - intro), 0, 99, color, 1, -46 * (1 - intro))
        text(canvas, "ChatGPT", 0, 101, 42)
    width = 306 + 74 * morph
    height = 15 + 44 * morph
    field = RECT(288 - width / 2, 384 - height / 2, width, height)
    if morph < 1:
        canvas.drawRoundRect(field, height / 2, height / 2, brush(0x29383A))
        canvas.drawRoundRect(
            RECT(288 - width / 2, 384 - height / 2, width * ease(frame, 567, 589), height),
            height / 2,
            height / 2,
            brush(MINT),
        )
    canvas.drawRoundRect(field, height / 2, height / 2, brush(0x22252A, morph))
    canvas.drawRoundRect(field, height / 2, height / 2, brush(0x9AA6AB, 0.54 * morph, 1))
    if morph:
        canvas.drawLine(119, 384, 135, 384, brush(WHITE, morph, 2))
        canvas.drawLine(127, 376, 127, 392, brush(WHITE, morph, 2))
        canvas.drawCircle(448, 384, 20, brush(WHITE, morph))
        canvas.drawLine(448, 393, 448, 375, brush(0, morph, 2.3))
        for direction in (-1, 1):
            canvas.drawLine(448, 375, 448 + direction * 8, 383, brush(0, morph, 2.3))
        prompt = "Привет, ChatGPT!"[: int(16 * ramp(frame, 602, 644))]
        if frame % 27 < 16 or frame < 644:
            prompt += "│"
        text(canvas, prompt, 155, 391, 21, WHITE, morph, "normal", "left")


SHOTS = [
    (75, opening),
    (151, universe),
    (183, glitch),
    (282, time_tunnel),
    (357, encounter),
    (428, montage),
    (567, finale),
    (687, bumper),
]
