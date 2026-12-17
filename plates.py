"""Prepare the renderer's cutouts from the two local inputs. Paths are in source pixels."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import cairosvg
import cv2
import numpy as np

MEDIA = Path("media")


def resource(name, url, digest):
    path = MEDIA / name
    data = path.read_bytes() if path.exists() else urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum: {name}")
    if not path.exists():
        path.write_bytes(data)
    return data


def enlarge(photo):
    import torch
    from torch.nn import functional

    resource(
        "weights.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    )
    weights = torch.load(MEDIA / "weights.pth", map_location="cpu", weights_only=True)["params"]
    torch.set_num_threads(4)
    source = torch.tensor(photo[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0) / 255
    result = source
    for index in range(0, 67, 2):
        result = functional.conv2d(
            result, weights[f"body.{index}.weight"], weights[f"body.{index}.bias"], padding=1
        )
        if index < 66:
            result = functional.prelu(result, weights[f"body.{index + 1}.weight"])
    result = functional.pixel_shuffle(result, 4) + functional.interpolate(
        source, scale_factor=4, mode="nearest"
    )
    return np.uint8(result[0].permute(1, 2, 0).numpy()[:, :, ::-1].clip(0, 1) * 255)


def raster(xml, width, height):
    data = cairosvg.svg2png(bytestring=xml, output_width=width, output_height=height)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def matte(path, width=576, height=576, scale=2):
    xml = f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg"><path fill-rule="evenodd" d="{path}"/></svg>'
    return raster(xml.encode(), width * scale, height * scale)[:, :, 3]


def save(name, image):
    if not cv2.imwrite(str(MEDIA / f"{name}.png"), image):
        raise OSError(name)


def mono(image, contrast=1, bias=0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(np.uint8(np.clip(gray * contrast + bias, 0, 255)), cv2.COLOR_GRAY2BGR)


HAIR = """M334 303 Q318 264 319 190 Q312 186 317 175 Q308 147 336 132
 L359 121 377 107 393 90 400 93 411 84 427 89 444 78 457 84 471 77 476 88
 490 82 497 91 512 96 530 114 536 130 557 129 553 137 Q574 161 569 201
 L577 246 574 259 Q599 315 577 342 L557 343 545 388"""
TORSO = (
    HAIR
    + """ L535 463 552 468 Q584 487 683 510 Q740 524 758 567
 Q783 630 788 752 L782 810 794 846 794 868 76 868 70 816 77 743 97 644 125 616
 Q122 552 157 535 L302 490 336 470 370 458 366 393 349 365 335 365 Q330 356 334 303 Z"""
)


def restore(original):
    import onnxruntime as ort

    resource(
        "restore.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
        "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
    )
    warp = np.float32([[1.27312324, -0.07423286, -284.936267], [0.07423286, 1.27312324, -128.671033]])
    face = cv2.warpAffine(original, warp, (512, 512), flags=cv2.INTER_CUBIC)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    session = ort.InferenceSession(str(MEDIA / "restore.onnx"), options, providers=["CPUExecutionProvider"])
    normalized = (face[:, :, ::-1].astype("float32") / 127.5 - 1).transpose(2, 0, 1)
    output = session.run(None, {"input": normalized[None]})[0][0].transpose(1, 2, 0)[:, :, ::-1]
    restored = np.uint8(np.clip(output * 127.5 + 127.5, 0, 255))
    return cv2.warpAffine(restored, 2 * cv2.invertAffineTransform(warp), (1856, 1736), flags=cv2.INTER_CUBIC)


def light_portrait(original, base, upscale):
    large = cv2.resize(base, (1856, 1736), interpolation=cv2.INTER_CUBIC)
    rows, cols = np.mgrid[:1736, :1856].astype("float32") / 2
    if upscale:
        restored = restore(original)
        blend = np.clip(2.35 - ((cols - 448) / 119) ** 2 - ((rows - 278) / 156) ** 2, 0, 1)
        blend *= np.clip(np.minimum(rows - 100, 463 - rows) / 36, 0, 1)
        large = np.uint8(large + (restored.astype("float32") - large) * blend[:, :, None] * 0.94)
    luminance = cv2.cvtColor(large, cv2.COLOR_BGR2GRAY).astype("float32")
    mask = matte(TORSO, 928, 868, 2)
    mask = cv2.GaussianBlur(mask, (0, 0), 2.3)
    rim = np.maximum(0, mask.astype("float32") - cv2.GaussianBlur(mask, (0, 0), 11))
    key = 1 / (1 + np.exp((435 - cols + (rows - 285) * 0.21) / 28))
    exposure = (luminance - 42) * 1.22 * (0.39 + 0.67 * key) + 6
    edge = np.exp(-(((cols - 336) / 36) ** 2) - ((rows - 266) / 126) ** 2)
    edge += 0.24 * np.exp(-(((cols - 387) / 142) ** 2) - ((rows - 107) / 65) ** 2)
    fill = (np.minimum(luminance, 178) * edge * 0.99 + rim * 1.4) * (1 - key)
    graded = exposure[:, :, None] * np.float32([1.02, 1.035, 1.0]) + fill[:, :, None] * np.float32(
        [0.83, 1.35, 0.19]
    )
    save("hero", np.dstack((np.uint8(graded.clip(0, 255)), mask)))
    save("silver", np.dstack((mono(large, 1.25, -42), mask)))
    warm = large.astype("float32") * (0.53 + 0.48 * key[:, :, None]) + fill[:, :, None] * np.float32(
        [1.48, 0.64, 0.29]
    )
    save("warm", np.dstack((np.uint8(warm.clip(0, 255)), mask)))


def portrait(photo, upscale):
    if photo is None or photo.shape[:2] != (217, 232):
        raise ValueError("Use the original 232 × 217 portrait")
    original = cv2.resize(photo, (928, 868), interpolation=cv2.INTER_LANCZOS4)
    face = cv2.addWeighted(enlarge(photo), 0.82, original, 0.18, 0) if upscale else original
    light_portrait(original, face, upscale)


def frame(video, number):
    video.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, image = video.read()
    if not ok or image.shape[:2] != (576, 576):
        raise ValueError("Use the original 576 × 576 reference clip")
    return cv2.resize(image, (1152, 1152), interpolation=cv2.INTER_CUBIC)


def figures(video):
    reach = frame(video, 550)
    hand = matte("""M389 390 Q378 376 420 352 Q461 339 468 294 L470 278 Q461 211 455 182
        Q451 149 470 163 Q487 182 497 258 Q501 295 519 278 Q552 242 576 231
        L576 261 543 301 576 319 576 393 549 366 Q527 414 492 398 L460 380
        Q444 378 406 395 Q393 399 389 390 Z""")
    save("reach", np.dstack((reach, cv2.GaussianBlur(hand, (0, 0), 2))))
    silhouette = matte("""
        M416 165 L432 183 465 213 458 229 457 272 437 335 409 387 389 417 374 421
        361 437 338 441 327 437 350 423 329 427 324 423 344 414 327 416 325 412
        348 401 340 387 345 384 363 405 393 356 406 295 362 326 355 336 326 360
        296 347 241 350 204 417 186 410 Q151 415 138 405 L146 396 184 389 204 354
        115 389 96 386 Q51 391 28 368 L31 361 98 369 160 335 225 310 274 257 320 222
        286 205 383 175 370 144 352 130 338 124 340 119 358 121 340 106 344 102
        361 113 350 90 354 87 371 104 368 80 375 80 387 111 391 100 396 99 393 128
        410 150 428 154Z""").copy()
    cv2.ellipse(silhouette, (942, 360), (78, 96), 54, 0, 360, 255, -1)
    silhouette = cv2.GaussianBlur(silhouette, (0, 0), 2)
    rim = cv2.subtract(silhouette, cv2.GaussianBlur(silhouette, (0, 0), 8))
    tint = mono(frame(video, 265), 0.16, 0)
    tint[240:450, 844:1060] = 9
    save("fall", np.dstack((cv2.add(tint, cv2.merge([rim] * 3)), silhouette)))
    palm = frame(video, 338)
    patch = matte("M59 319 H179 V409 L119 423 89 405 62 381Z")
    patch = cv2.GaussianBlur(patch, (0, 0), 8) / 255
    palm = np.uint8(palm * (1 - patch[:, :, None]) + patch[:, :, None] * 246)
    palm_alpha = matte(
        "M0 383 Q9 366 103 389 L80 364 Q68 326 98 351 L147 391 169 405 182 433 Q195 431 205 468 L214 501 232 539 252 576 0 576 Z"
    )
    palm_alpha = np.uint8(palm_alpha * np.clip(np.arange(1152) / 105, 0, 1))
    save(
        "palm",
        np.dstack(
            (
                mono(palm),
                palm_alpha,
            )
        ),
    )


CAPTIONS = [
    (15, 42, 23, 56),
    (48, 73, 57, 61),
    (78, 105, 82, 100),
    (111, 144, 125, 58),
    (152, 178, 164, 48),
    (185, 210, 201, 70),
    (217, 237, 227, 47),
    (246, 280, 265, 58),
    (292, 321, 311, 57),
    (357, 388, 375, 70),
    (391, 424, 416, 79),
    (431, 461, 449, 41),
    (465, 499, 480, 47),
    (504, 563, 538, 173),
]


def captions(video):
    for start, _, number, half in CAPTIONS:
        image = frame(video, number)
        strip = image[1101:1147, 2 * (283 - half) : 2 * (283 + half)]
        letter = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype("float32")
        opacity = np.clip((letter - 55) * 1.39, 0, 255).astype("uint8")
        save(f"line{start}", np.dstack((np.full_like(strip, 255), opacity)))


def studio_plates():
    random = np.random.default_rng(507)
    fog = np.zeros((1536, 1536), "float32")
    for octave in range(3, 11):
        noise = random.normal(size=(2**octave, 2**octave)).astype("float32")
        fog += cv2.resize(noise, fog.shape, interpolation=cv2.INTER_CUBIC) * 0.62 ** (octave - 3)
    fog = np.maximum(0, (fog + 2.55) * 0.21) ** 2
    save("haze", np.uint8(np.clip(fog[:, :, None] * np.float32([83, 104, 72]), 0, 255)))
    shape = cv2.imread(str(MEDIA / "mark.png"), -1)[:, :, 3]
    shape = cv2.copyMakeBorder(shape, 20, 20, 20, 20, cv2.BORDER_CONSTANT)
    field = cv2.distanceTransform(np.uint8(shape > 127), cv2.DIST_L2, 5)
    height = np.sqrt(np.clip(1 - ((np.minimum(field, 42) - 42) / 42) ** 2, 0, 1)) * 17 + np.minimum(field, 8)
    normal_y, normal_x = np.gradient(cv2.GaussianBlur(height, (0, 0), 1.65))
    normal = 1 / np.sqrt(1 + normal_x**2 + normal_y**2)
    rows, cols = np.mgrid[:1064, :1064].astype("float32") / 1064
    reflect = normal * (normal_y * 0.83 + normal_x * 0.41) + 0.43 * rows + 0.16 * cols
    band = np.cos(7.1 * reflect + 1.65 + 0.21 * np.sin(7 * cols))
    silver = np.interp(
        band,
        [-1, -0.98, -0.6, -0.4, -0.23, -0.175, 0.04, 0.16, 0.31, 0.75, 0.93, 1],
        [244, 145, 43, 56, 218, 254, 132, 16, 30, 151, 254, 225],
    )
    glint = (1 - normal) ** 2 * 340 + np.exp(-(((field - 8) / 1.6) ** 2)) * 77
    green = np.maximum(0, -normal_x * normal - 0.23) * np.clip(1.3 - rows, 0, 1) * 278
    metal = (silver + glint)[:, :, None] * [1.04, 1.02, 0.94] + green[:, :, None] * [0.63, 1, 0.07]
    save("chrome", np.dstack((np.uint8(metal.clip(0, 255)), shape)))


def prepare(clip, photo, upscale):
    MEDIA.mkdir(exist_ok=True)
    resource(
        "anton.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf",
        "a4ba3a92350ebb031da0cb47630ac49eb265082ca1bc0450442f4a83ab947cab",
    )
    resource(
        "earth.jpg",
        "https://raw.githubusercontent.com/mrdoob/three.js/r163/examples/textures/planets/earth_atmos_2048.jpg",
        "2faa400d1eade3bc44caf6750d1b772bd9bbb6d87362c02bc7c3304e78fa0a9d",
    )
    mark = resource(
        "openai.svg",
        "https://cdn.jsdelivr.net/npm/simple-icons@13.21.0/icons/openai.svg",
        "2b4a04ddc2395b20d168694d3850ce2050a702c4a0cdeb4d8b31b9a970481a8c",
    )
    save("mark", raster(mark.replace(b"<path ", b'<path fill="white" '), 1024, 1024))
    studio_plates()
    video = cv2.VideoCapture(str(clip))
    if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != 687:
        raise ValueError("The edit requires the 687-frame reference")
    portrait(cv2.imread(str(photo)), upscale)
    figures(video)
    captions(video)
    video.release()
