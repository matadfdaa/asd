"""Frame-numbered choreography. Each shot draws onto the exporter's square canvas."""

from functools import lru_cache
from math import cos, exp, pi, sin, tau

import skia

from graphics import (
    GOLD,
    MINT,
    RECT,
    WHITE,
    asset,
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
from optics import bump


def fog(canvas, frame, alpha=1):
    picture(
        canvas, "haze", -240 + 133 * cos(frame * 0.013), -232 + 124 * sin(frame * 0.019), 1024, alpha=alpha
    )
    glow(canvas, 94 + 74 * sin(frame * 0.062), 117, 378, 0x16B988, 0.31 * alpha)


def dust(canvas, frame, amount=1):
    for angle, distance, weight in particles(118):
        left = (angle * 119 + frame * (0.32 + weight) * 1.8) % 699 - 61
        top = (distance * 714 - frame * (weight + 0.4) * 2.9) % 698 - 63
        radius = 0.3 + weight**9 * 12
        strength = (0.37 + 0.28 * cos(frame * 0.11 + angle * 3)) * amount
        if radius > 3:
            glow(canvas, left, top, radius * 1.78, MINT, 0.52 * strength)
        else:
            canvas.drawCircle(left, top, radius, brush(WHITE, strength))


def soft(canvas, name, left, top, width, blur, opacity=1):
    image = asset(name)
    paint = brush(WHITE, opacity)
    paint.setImageFilter(skia.ImageFilters.Blur(blur, blur))
    canvas.drawImageRect(
        image,
        RECT(left, top, width, width * image.height() / image.width()),
        skia.SamplingOptions(skia.FilterMode.kLinear),
        paint,
    )


def chrome(canvas, frame, center, level, width, yaw, angle=0):
    with place(canvas, center, level, 1, angle):
        canvas.scale(max(0.036, abs(cos(yaw))), 1)
        depth = width * 0.067 * sin(yaw) / max(0.036, abs(cos(yaw)))
        for step in range(12, 0, -1):
            picture(
                canvas,
                "chrome",
                -width / 2 + depth * step / 12,
                -width / 2,
                width,
                color=0x8CD5C4 if step in (2, 12) else 0x134038,
            )
        picture(canvas, "chrome", -width / 2, -width / 2, width)
        spark(canvas, cos(frame * 0.096) * width * 0.39, -0.33 * width, 0.23 * width, WHITE, 0.81)


def face(canvas, center, eyes, scale, angle=0, plate="hero", alpha=1):
    with place(canvas, center, eyes, scale, angle):
        picture(canvas, plate, -446, -266, 928, alpha=alpha)


def title(canvas, label, level, width, color=WHITE, alpha=1):
    from graphics import typeface

    font = skia.Font(typeface("display"), 130)
    with place(canvas, 288, level):
        canvas.scale(width / font.measureText(label), 1)
        text(canvas, label, 0, 0, 130, color, alpha, "display")


def opening(canvas, frame):
    fog(canvas, frame, 0.73)
    if frame < 36:
        with place(canvas, 288, 212, 1 + frame * 0.008, -6 + frame * 0.23):
            canvas.translate(-288, -212)
            title(canvas, "OPENAI", 258, 538, WHITE, 0.83)
        zoom = 0.96 + 0.006 * frame + 1.14 * ease(frame, 13, 24) + 1.67 * ease(frame, 28, 37)
        center = 290 + 52 * zoom * ease(frame, 16, 36)
        face(canvas, center, 227 + 57 * ease(frame, 16, 36), zoom, 3.1 * cos(frame * 0.13))
        spark(canvas, 67 + 28 * frame, 334 - frame * 4, 124, MINT, 0.35)
        dust(canvas, frame)
    else:
        zoom = 4.2 + 0.23 * (frame - 36) + 12 * ease(frame, 44, 55) + 39 * ease(frame, 57, 72)
        aperture = 10.7 * zoom + 1320 * ease(frame, 68, 78)
        with place(canvas, 288, 287, 1, -5 + 7 * sin(frame * 0.098)):
            picture(canvas, "silver", -395 * zoom, -267.5 * zoom, 928 * zoom)
            with place(canvas, 0, 0, aperture / 100):
                limit = 1.32 + ease(frame, 46, 60) * 2.2
                aperture_path = (
                    skia.Path()
                    .moveTo(-149, 10)
                    .quadTo(-30, -151 * limit, 156, 1)
                    .quadTo(29, 124 * limit, -149, 10)
                )
                canvas.clipPath(aperture_path, doAntiAlias=True)
                picture(canvas, iris(), -100, -100, 200, alpha=0.55 + 0.45 * ease(frame, 35, 56))
                mark(canvas, 0, 0, 32, WHITE, ease(frame, 42, 53) * ease(frame, 73, 63), frame * 2.3)
                spark(canvas, 28, -29, 46, WHITE, 0.92)
                canvas.drawOval(RECT(-76, -48, 95, 13), brush(WHITE, 0.21))
        if frame > 59:
            stars(canvas, (frame - 60) * 0.021, 395, ease(frame, 60, 76), 0.087)
        canvas.drawColor(tint(0, ease(frame, 70, 76)))


def orbit(canvas, frame):
    reveal = ease(frame, 100, 111)
    with place(canvas, 288, 288, 1, 12 * sin(0.062 * frame)):
        canvas.translate(-288, -288)
        fog(canvas, frame, 0.38)
        stars(
            canvas,
            (frame - 75) * 0.013 + 0.44 * ease(frame, 98, 110),
            910,
            1.4,
            0.022 + 0.54 * bump(frame, 106, 5),
        )
    if frame >= 107:
        title(canvas, "CHATGPT", 190, 560, WHITE, 0.43)
        face(
            canvas,
            288 + 24 * sin(frame * 0.18),
            154 + 15 * cos(frame * 0.25),
            0.79 + 0.05 * sin(frame * 0.13) + 0.68 * ease(frame, 136, 148),
            -8 + 7 * sin(0.13 * frame),
        )
        canvas.drawRect(
            RECT(0, 210, 576, 366),
            skia.Paint(Shader=skia.GradientShader.MakeLinear([(0, 210), (0, 552)], [0, 0xFF000000])),
        )
    radius = (
        83 + 54 * ease(frame, 73, 93) + 124 * bump(frame, 107, 4) - 15 * reveal + 193 * ease(frame, 137, 148)
    )
    with place(canvas, 290 + 14 * sin(frame * 0.13), 283 + 111 * reveal + 11 * cos(frame * 0.18)):
        planet(canvas, frame, radius)
        for index in range(3):
            with place(canvas, 0, 0, radius / 100, frame * 1.4 + index * 33):
                canvas.drawOval(RECT(-146, -35, 292, 70), brush(MINT, 0.34, 0.44))
                phase = frame * 0.1 + index * 2.56
                spark(canvas, 146 * cos(phase), 35 * sin(phase), 20, WHITE, 0.91)
        if frame > 110:
            chrome(canvas, frame, 0, 0, radius * 0.97, ease(frame, 132, 111) * 1.52, frame * 0.8 - 84)
    dust(canvas, frame, 0.72)


def glitch(canvas, frame):
    zoom = 1.76 + 0.62 * bump(frame, 155, 3) + 0.96 * bump(frame, 168, 5)
    with place(canvas, 289, 224, 1, 9 * sin(frame * 0.31)):
        for sign in (-1, 1):
            face(canvas, sign * 180, -39, zoom, 5 * sign, "hero", 0.33)
        face(canvas, 29 * cos(frame * 0.33), 0, zoom, 0, "silver" if frame < 168 else "hero")
    for index in range(30):
        line = "  0 1 1 0   0 0 1   1 0   0 1 1  1 1 0   1 0 0 1   1 0   1 1 0"
        text(
            canvas,
            line,
            288 + 53 * sin(index + frame * 0.31),
            (index * 25 + frame * 6) % 660 - 33,
            18,
            MINT,
            0.22 + 0.21 * cos(index + frame * 0.24),
            "code",
        )
    with place(canvas, 288, 275, 1, -11):
        for index in range(4):
            left = (index * 211 - frame * 12) % 865 - 446
            soft(canvas, "chrome", left, -416 + index * 204, 169, 3 + index, 0.72)
    dust(canvas, frame, 1.35)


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


def tunnel(canvas, frame):
    dive = ease(frame, 205, 221)
    exit_shot = ease(frame, 272, 285)
    angle = (frame - 181) * 3.4 + 141 * dive - 9.3 * max(0, frame - 221) + exit_shot * 187
    with place(canvas, 288, 265, 1.18 + 0.39 * dive + exit_shot * 2, angle):
        canvas.skew(0.23 * dive, -0.13 * dive)
        picture(canvas, clock(), -625, -625, 1250)
        for hand, length in [(frame * 4.1, 262), (-frame * 2.6, 166)]:
            with place(canvas, 0, 0, 1, hand):
                polygon(
                    canvas,
                    [(-4, 28), (-8, -length * 0.7), (0, -length), (8, -length * 0.7), (4, 28)],
                    brush(0x111113),
                )
        canvas.drawCircle(0, 0, 13, brush(0x141617))
    canvas.drawColor(tint(0x011312, 0.18 + 0.21 * dive))
    glow(canvas, 266, 269, 201, MINT, 0.48 * dive)
    if frame < 213:
        face(
            canvas,
            278 + 38 * sin(0.17 * frame),
            239,
            1.16 + 0.38 * ease(frame, 181, 201) + dive * 1.4,
            6 - 28 * ease(frame, 188, 206) - 56 * dive,
        )
    else:
        scale = 1.42 - 0.61 * ease(frame, 213, 238) + 0.18 * cos(frame * 0.084) - 0.52 * exit_shot
        with place(
            canvas,
            289 + 17 * cos(frame * 0.16),
            276 + 31 * sin(frame * 0.11),
            scale,
            -41 * (1 - dive) + 17 * sin(frame * 0.11) + exit_shot * 99,
        ):
            picture(canvas, "fall", -272, -250)
    for index in range(14):
        depth = ((frame - 180) * 0.018 + index * 0.618) % 1
        theta = angle * 0.009 + index * 2.4
        radius = 100 + 237 * depth
        with place(
            canvas,
            288 + radius * cos(theta),
            289 + radius * sin(theta),
            0.12 + depth**2 * 1.38,
            angle * 0.42 + index * 39,
        ):
            soft(canvas, "chrome", -76, -76, 152, 0.7 + depth**4 * 6, depth**0.5)
    spark(canvas, 88 + 210 * dive, 384 + 98 * sin(frame * 0.07), 116, MINT, 0.49)


def touch(canvas, frame):
    fog(canvas, frame, 0.42)
    stars(canvas, frame * 0.003, 460, 0.84)
    appear = ease(frame, 307, 324)
    center = 268 - 125 * appear + 18 * cos(frame * 0.189)
    level = 214 + 53 * appear + 12 * sin(frame * 0.19)
    picture(canvas, "palm", center - 132, level - 244, 706)
    if frame > 305:
        face(canvas, 782 - 312 * appear, 211 + 14 * sin(frame * 0.16), 1.64 - 0.22 * appear, -5, alpha=appear)
    glow(canvas, center, level + 19, 237, MINT, 0.53)
    for index in range(6):
        radius = 122 + ((frame - 284) * 2.6 + index * 17) % 102
        with place(canvas, center, level, 1, -27 + index * 13 + frame * 0.19):
            canvas.drawOval(
                RECT(-radius, -0.56 * radius, 2 * radius, 1.12 * radius),
                brush(MINT, (223 - radius) / 200, 0.7),
            )
    chrome(
        canvas,
        frame,
        center,
        level,
        241 - 72 * appear,
        1.52 * ease(frame, 302, 282) + 0.5 * sin(frame * 0.14),
        frame * 0.89 - 278,
    )
    spark(canvas, center, level + 119 - 29 * appear, 135, MINT, 0.9)
    dust(canvas, frame)


@lru_cache(None)
def panel(index):
    surface = skia.Surface(650, 810)
    canvas = surface.getCanvas()
    canvas.clear(0xFF071010)
    canvas.scale(1.25, 1.25)
    fog(canvas, index * 37, 0.63)
    if index == 0:
        face(canvas, 258, 271, 1.34, -6, "silver")
        mark(canvas, 255, 557, 65)
    elif index == 1:
        with place(canvas, 258, 301):
            planet(canvas, 122, 199)
        text(canvas, "OpenAI", 258, 598, 57)
    elif index == 2:
        picture(canvas, clock(), -449, -363, 1302)
        picture(canvas, "fall", -20, 73, 509)
    elif index == 3:
        picture(canvas, iris(), -140, -81, 802)
        mark(canvas, 260, 319, 132)
    elif index == 4:
        chrome(canvas, 211, 260, 273, 397, 0.29, -7)
        text(canvas, "ChatGPT", 260, 568, 81)
    else:
        for row in range(8):
            text(canvas, "ChatGPT", 261, 86 * row + 84, 108, WHITE if row == 3 else MINT, 1, "display")
    return surface.makeImageSnapshot()


def gallery(canvas, frame):
    canvas.clear(0xFF020405)
    pan = (
        305 * ease(frame, 356, 373)
        + 65 * ease(frame, 373, 388)
        + 504 * ease(frame, 387, 397)
        + 92 * ease(frame, 397, 420)
    )
    with place(canvas, 288, 288, 1 + 1.3 * bump(frame, 391, 4), -13 + 23 * ease(frame, 359, 426)):
        for column in range(-2, 6):
            horizontal = 273 * column - pan
            if abs(horizontal) > 689:
                continue
            for row in range(-1, 2):
                level = 326 * row + 58 * sin(frame * 0.094 + column)
                picture(
                    canvas, panel((column + row * 2 + 7) % 6), horizontal - 128, level - 159, 254, alpha=0.65
                )
    canvas.drawColor(tint(0, 0.24))
    if frame < 391:
        face(
            canvas,
            288 + 40 * sin(frame * 0.14),
            232,
            1.24 + 0.25 * cos(frame * 0.16),
            -7 + 11 * sin(frame * 0.119),
        )
    else:
        chrome(
            canvas,
            frame,
            288,
            284,
            327 + 39 * sin(frame * 0.27),
            2.08 * ease(frame, 400, 390) - 1.48 * ease(frame, 416, 427),
            12 * sin(frame * 0.2),
        )
    dust(canvas, frame)


def finale(canvas, frame):
    fog(canvas, frame, 0.52)
    stars(canvas, frame * 0.006, 513, 0.77)
    if frame < 465:
        reveal = ease(frame, 422, 441)
        with place(canvas, 288, 279, 1.57 - 0.73 * reveal, 19 - 23 * reveal):
            for index in range(8, 0, -1):
                size = 1.26**index * (1 - reveal * 0.32)
                with place(canvas, 0, 0, size, index * (frame - 430) * 0.09):
                    canvas.drawRect(RECT(-172, -217, 344, 434), brush(MINT, 0.58, 1))
            picture(canvas, panel(0), -164, -204, 328)
            canvas.drawRect(RECT(-164, -204, 328, 408), brush(GOLD, 0.97, 3))
    elif frame < 500:
        with place(canvas, 286, 280, 1, -7 + 12 * ease(frame, 463, 498)):
            for index in range(-2, 3):
                horizontal = 261 * index - 337 + 337 * ease(frame, 463, 478) - 279 * ease(frame, 491, 503)
                picture(canvas, panel((4 + index) % 6), horizontal - 125, -162, 248, alpha=0.89)
            spark(canvas, 81, 127, 164, MINT, 0.72)
    else:
        reveal = ease(frame, 500, 519)
        zoom = 1 + 0.38 * ease(frame, 532, 555) + 2 * ease(frame, 553, 568)
        with place(canvas, 288, 290, zoom, 6 - 9 * reveal):
            canvas.translate(-288, -290)
            title(canvas, "CHATGPT", 177, 543, WHITE, 0.87)
            face(
                canvas,
                241 + 17 * cos(frame * 0.18),
                214,
                1.08 + 0.83 * (1 - reveal),
                -6 + 3 * sin(frame * 0.13),
                "warm",
            )
            spark(canvas, 63 + (frame - 500) * 8, 374, 154, 0xFFA465, 0.72)
        reach = ease(frame, 506, 535)
        with place(canvas, 580 + 113 * (1 - reach), 232 + 47 * (1 - reach), 1.41 + 0.31 * reach):
            soft(canvas, "reach", -576, -222, 576, 1.8 + 6 * (1 - reach))
        spark(
            canvas,
            580 + 113 * (1 - reach) - 110 * (1.41 + 0.31 * reach),
            232 + 47 * (1 - reach) - 58 * (1.41 + 0.31 * reach),
            111,
            0xFFB467,
            reach,
        )
        glow(canvas, 535, 349, 335, 0xFF5323, 0.45 * reach)
        glow(canvas, 37, 160, 233, 0x325BEA, 0.39)
    dust(canvas, frame, 1.18)


def bumper(canvas, frame):
    fog(canvas, frame, 0.22)
    reveal = ease(frame, 565, 600)
    width = 286 - 146 * reveal
    center = 288
    level = 288 - 84 * reveal
    glow(canvas, center, level, 265, MINT, 0.16)
    chrome(canvas, frame, center, level, width, (1 - reveal) * 3.75, 42 * (1 - reveal))
    text(canvas, "ChatGPT", 288, 362 - 34 * reveal, 47, WHITE, reveal)
    left = 288 - 176 * reveal
    canvas.drawRoundRect(RECT(left, 375, 352 * reveal, 55), 28, 28, brush(0x324542, 0.6 * reveal))
    canvas.drawRoundRect(RECT(left, 375, 352 * reveal, 55), 28, 28, brush(0xBBE0D2, 0.52 * reveal, 1))
    if frame >= 599:
        label = "Привет, ChatGPT!"[: int(16 * ramp(frame, 602, 644))]
        if frame % 27 < 14 or frame < 645:
            label += "│"
        text(canvas, label, 145, 410, 21, WHITE, 1, "normal", "left")
        canvas.drawCircle(435, 402, 18, brush(MINT))
        canvas.drawLine(435, 411, 435, 394, brush(0, 1, 2.4))
        for sign in (-1, 1):
            canvas.drawLine(435, 394, 435 + sign * 7, 401, brush(0, 1, 2.4))
    dust(canvas, frame, 0.45)


SHOTS = [
    (75, opening),
    (145, orbit),
    (181, glitch),
    (284, tunnel),
    (359, touch),
    (427, gallery),
    (567, finale),
    (687, bumper),
]
