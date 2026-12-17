"""Render the cut from the original MP4 and portrait, then mux the source music and outro cues."""

import argparse
import subprocess
import wave
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import skia

from graphics import GOLD, RECT, brush, picture, text
from plates import CAPTIONS, MEDIA, prepare
from scenes import SHOTS

FPS = 30
COUNT = SHOTS[-1][0]


def score():
    rate = 44100
    track = np.zeros(COUNT * rate // FPS)
    random = np.random.default_rng(157)
    for index in range(1, 17):
        start = round((602 + 42 * index / 16) * rate / FPS)
        time = np.arange(2205) / rate
        click = random.standard_normal(time.size) * 0.022 + 0.054 * np.sin(
            2 * np.pi * time * (650 + index % 3 * 140)
        )
        track[start : start + time.size] += click * np.exp(-140 * time)
    for number, frequency in ((581, 523.25), (590, 783.99), (646, 659.25), (650, 987.77)):
        start = number * rate // FPS
        time = np.arange(41895) / rate
        tone = np.sin(2 * np.pi * time * frequency) + 0.22 * np.sin(4 * np.pi * time * frequency)
        track[start : start + time.size] += 0.056 * tone * (1 - np.exp(-170 * time)) * np.exp(-6 * time)
    with wave.open(str(MEDIA / "keys.wav"), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes(np.int16(track * 32767).tobytes())


def caption(canvas, frame):
    for start, end, _, half in CAPTIONS:
        if start <= frame <= end:
            canvas.drawRect(RECT(282 - half, 536, 2 * half + 12, 28), brush(0, 0.92))
            picture(canvas, f"line{start}", 288 - half, 539, half * 2)
            break
    if 322 <= frame < 354:
        canvas.drawRect(RECT(229, 536, 118, 28), brush(0, 0.93))
        text(canvas, "CHATGPT", 288, 556, 17, GOLD, style="italic")


@lru_cache(None)
def grain(size):
    random = np.random.default_rng(18)
    return random.normal(0, 2.2, (size, size)).astype("int16")


def finish(pixels, frame):
    size = pixels.shape[0]
    if 151 <= frame <= 182:
        random = np.random.default_rng(frame)
        for _ in range(10):
            row = random.integers(size)
            section = pixels[row : row + random.integers(7, 77)]
            section[:] = np.roll(section, random.integers(-37, 38), axis=1)
        pixels[:, :, 0] = np.roll(pixels[:, :, 0], -6, axis=1)
        pixels[:, :, 2] = np.roll(pixels[:, :, 2], 5, axis=1)
    if 144 <= frame <= 150 or 213 <= frame <= 216 or 107 <= frame <= 110:
        matte = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(matte, 93, 255, cv2.THRESH_BINARY)
        if frame in (107, 108, 109, 110, 147, 148, 149, 150, 213):
            mask = 255 - mask
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    if frame >= 567:
        return pixels
    amount = 0
    for peak in (19, 36, 74, 105, 111, 151, 182, 184, 211, 217, 281, 321, 356, 428):
        amount = max(amount, 1 - abs(frame - peak) / 6)
    if amount:
        center = (size / 2, size / 2)
        for step in (1, 2, 3):
            matrix = cv2.getRotationMatrix2D(center, 0.17 * step * amount, 1 + 0.017 * step * amount)
            smear = cv2.warpAffine(pixels, matrix, (size, size))
            pixels = cv2.addWeighted(pixels, 0.78, smear, 0.22, 0)
    noise = np.roll(grain(size), (frame * 157, frame * 311), axis=(0, 1))
    return cv2.add(pixels, cv2.merge([noise] * 3), dtype=cv2.CV_8U)


def render(frame, size):
    surface = skia.Surface(size, size)
    canvas = surface.getCanvas()
    canvas.clear(0xFF020305)
    canvas.scale(size / 576, size / 576)
    draw = next(scene for end, scene in SHOTS if frame < end)
    draw(canvas, frame)
    caption(canvas, frame)
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kBGRA_8888_ColorType)
    return finish(cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR), frame).tobytes()


def encode(clip, output, size):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{size}x{size}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(clip),
        "-i",
        str(MEDIA / "keys.wav"),
        "-filter_complex",
        "[1:a]volume=-9dB[bed];[bed][2:a]amix=inputs=2:normalize=0:duration=shortest[sound]",
        "-map",
        "0:v",
        "-map",
        "[sound]",
        "-t",
        str(COUNT / FPS),
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with Pool(5) as pool, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for first in range(0, COUNT, 25):
            frames = range(first, min(first + 25, COUNT))
            for pixels in pool.imap(partial(render, size=size), frames):
                encoder.stdin.write(pixels)
            if first % 100 == 0:
                print(f"{frames.stop} / {COUNT}", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("MP4 encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--upscale",
        action="store_true",
        help="Use Real-ESRGAN x4v3 to enlarge the portrait (requires torch).",
    )
    args = parser.parse_args()
    if args.output.resolve() in (args.clip.resolve(), args.photo.resolve()):
        parser.error("Use a different output path to keep the inputs intact.")
    cv2.setNumThreads(1)
    prepare(args.clip, args.photo, args.upscale)
    score()
    encode(args.clip, args.output, 1080)


if __name__ == "__main__":
    main()
