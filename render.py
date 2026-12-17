"""Render the cut from the original MP4 and portrait, then mux the source music and outro cues."""

import argparse
import subprocess
import wave
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import skia

from graphics import GOLD, ease, picture, text
from optics import grade, shutter
from plates import CAPTIONS, MEDIA, prepare
from scenes import SHOTS

FPS = 60
COUNT = SHOTS[-1][0] * 2


def score():
    rate = 44100
    track = np.zeros(COUNT * rate // FPS)
    random = np.random.default_rng(157)
    for frame in (22, 51, 75, 107, 145, 181, 214, 250, 284, 320, 359, 391, 427, 465, 500, 535, 567):
        start = (frame - 6) * rate // 30
        time = np.arange(rate // 2) / rate - 0.2
        noise = random.standard_normal(time.size)
        air = np.convolve(noise, np.hanning(26) / 13, mode="same")
        whoosh = air * np.exp(-(((time + 0.035) / 0.077) ** 2)) * 0.19
        bass = np.sin(2 * np.pi * (58 * time + 1.1 * (1 - np.exp(-44 * time.clip(0)))))
        hit = bass * (time > 0) * np.exp(-15 * time.clip(0)) * 0.109
        track[start : start + time.size] += whoosh + hit
    for index in range(1, 17):
        start = round((602 + 42 * index / 16) * rate / 30)
        time = np.arange(2205) / rate
        click = random.standard_normal(time.size) * 0.022 + 0.054 * np.sin(
            2 * np.pi * time * (650 + index % 3 * 140)
        )
        track[start : start + time.size] += click * np.exp(-140 * time)
    for number, frequency in ((581, 523.25), (590, 783.99), (646, 659.25), (650, 987.77)):
        start = number * rate // 30
        time = np.arange(41895) / rate
        tone = np.sin(2 * np.pi * time * frequency) + 0.22 * np.sin(4 * np.pi * time * frequency)
        track[start : start + time.size] += 0.056 * tone * (1 - np.exp(-170 * time)) * np.exp(-6 * time)
    with wave.open(str(MEDIA / "keys.wav"), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes(np.int16(track * 32767).tobytes())


def render(index, size):
    frame = index / 2
    scene = next(draw for end, draw in SHOTS if frame < end)
    pixels = grade(shutter(scene, frame, size), frame)
    for start, end, _, half in CAPTIONS + [(322, 354, 0, 59)]:
        if start <= frame <= end:
            surface = skia.Surface(size, size)
            canvas = surface.getCanvas()
            canvas.scale(size / 576, size / 576)
            alpha = ease(frame, start, start + 2) * ease(frame, end, end - 2)
            level = 517 + (1 - alpha) * 13
            canvas.drawOval(
                skia.Rect.MakeXYWH(240 - half, level - 18, 2 * half + 96, 57),
                skia.Paint(Color=int(alpha * 168) << 24, ImageFilter=skia.ImageFilters.Blur(15, 15)),
            )
            if start == 322:
                text(canvas, "CHATGPT", 288, level + 17, 18, GOLD, alpha, "italic")
            else:
                picture(canvas, f"line{start}", 288 - half * 1.08, level, 2 * half * 1.08, alpha=alpha)
            layer = surface.makeImageSnapshot().toarray(alphaType=skia.AlphaType.kPremul_AlphaType)
            pixels = cv2.add(
                cv2.multiply(pixels, cv2.cvtColor(255 - layer[:, :, 3], cv2.COLOR_GRAY2BGR), scale=1 / 255),
                cv2.cvtColor(layer, cv2.COLOR_BGRA2BGR),
            )
            break
    return pixels.tobytes()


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
    with Pool(8) as pool, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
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
