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
HEAD = HAIR + " Q508 452 446 442 Q395 446 363 390 L349 366 334 365 Q329 347 334 303 Z"
TORSO = (
    HAIR
    + """ L535 463 552 468 Q584 487 683 510 Q740 524 758 567
 Q783 630 788 752 L782 810 794 846 794 868 76 868 70 816 77 743 97 644 125 616
 Q122 552 157 535 L302 490 336 470 370 458 366 393 349 365 335 365 Q330 356 334 303 Z"""
)


def portrait(photo, upscale):
    if photo is None or photo.shape[:2] != (217, 232):
        raise ValueError("Use the original 232 × 217 portrait")
    original = cv2.resize(photo, (928, 868), interpolation=cv2.INTER_LANCZOS4)
    face = cv2.addWeighted(enlarge(photo), 0.82, original, 0.18, 0) if upscale else original
    rows, cols = np.mgrid[:868, :928]
    shade = np.exp(-(((cols - 486) / 22) ** 2) - ((rows - 261) / 11) ** 2)
    mirror = cv2.warpAffine(face, np.float32([[-1, 0, 882], [0, 1, -6]]), (928, 868))
    face = np.uint8(face + (mirror.astype(float) - face) * 0.74 * shade[:, :, None])
    body = mono(face, 1.18, -23)
    key = 0.36 + 0.72 / (1 + np.exp((399 - cols - 0.23 * (rows - 240)) / 44))
    body = np.uint8((body * key[:, :, None]).clip(0, 255))
    save("portrait", np.dstack((body, matte(TORSO, 928, 868, 1))))
    return np.dstack((face, matte(HEAD, 928, 868, 1)))


def frame(video, number):
    video.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, image = video.read()
    if not ok or image.shape[:2] != (576, 576):
        raise ValueError("Use the original 576 × 576 reference clip")
    return cv2.resize(image, (1152, 1152), interpolation=cv2.INTER_CUBIC)


def overlay(base, top):
    alpha = top[:, :, 3:] / 255
    base[:, :, :3] = np.uint8(base[:, :, :3] * (1 - alpha) + top[:, :, :3] * alpha)
    base[:, :, 3] = np.maximum(base[:, :, 3], top[:, :, 3])


def cutout(video, head, name, number, path, chin, width, angle, neck, stroke, flip=False):
    source = frame(video, number)
    if name == "reach":
        source[940:, 986:] = cv2.resize(source[929:1072, 920:980][:, ::-1], (166, 212))
    elif name == "caster":
        source = np.zeros_like(source)
    else:
        source = mono(source, 1.13, -10)
    if name in ("reach", "lean"):
        source[1080:] = source[1008:1080][::-1]
    body = np.dstack((source, matte(path)))
    skin = head[433:507, 388:521, :3]
    skin = cv2.addWeighted(skin, 0.53, mono(skin), 0.4, 0) if name == "reach" else mono(skin, 0.9)
    neck_mask = matte(neck)
    left, top, span, height = cv2.boundingRect(neck_mask)
    patch = np.zeros_like(source)
    patch[top : top + height, left : left + span] = cv2.resize(skin, (span, height))
    overlay(body, np.dstack((patch, neck_mask)))
    transform = cv2.getRotationMatrix2D((447, 440), -angle, width * 2 / 274)
    transform[:, 2] += np.array(chin) * 2 - (447, 440)
    color = head[:, :, :3] if name == "reach" else mono(head, 1.23, -23)
    if name == "reach":
        color = cv2.addWeighted(color, 0.61, mono(color), 0.46, 6)
    if name == "caster":
        shade = 0.12 + 1.1 / (1 + np.exp((454 - np.arange(928)) / 19))
        color = np.uint8((color * shade[None, :, None]).clip(0, 255))
    layer = np.dstack((color, head[:, :, 3]))
    if flip:
        layer = cv2.flip(layer, 1)
        transform[:, 2] -= transform[:, :2] @ [33, 0]
    layer = cv2.GaussianBlur(layer, (0, 0), max(0.5, 60 / width))
    overlay(body, cv2.warpAffine(layer, transform, (1152, 1152), flags=cv2.INTER_CUBIC))
    if stroke:
        alpha = body[:, :, 3].copy()
        size = 4 * stroke + 1
        edge = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        body[alpha < 126, :3] = 255
        body[:, :, 3] = cv2.GaussianBlur(edge, (3, 3), 0.55)
    save(name, body)


def figures(video, head):
    cutout(
        video,
        head,
        "lean",
        197,
        """
        M202 241 L224 267 294 227 354 263 405 286 Q420 293 427 327 L452 392
        462 461 456 547 451 576 408 576 383 490 390 454 378 475 395 576 186 576
        188 514 166 576 118 576 136 485 135 404 Q118 331 139 317 L194 276Z""",
        (242, 250),
        148,
        -13,
        "M207 198 L211 243 Q215 253 237 266 L287 230 276 192 Z",
        4,
    )
    cutout(
        video,
        head,
        "fall",
        265,
        """
        M416 165 L432 183 465 213 458 229 457 272 437 335 409 387 389 417 374 421
        361 437 338 441 327 437 350 423 329 427 324 423 344 414 327 416 325 412
        348 401 340 387 345 384 363 405 393 356 406 295 362 326 355 336 326 360
        296 347 241 350 204 417 186 410 Q151 415 138 405 L146 396 184 389 204 354
        115 389 96 386 Q51 391 28 368 L31 361 98 369 160 335 225 310 274 257 320 222
        286 205 383 175 370 144 352 130 338 124 340 119 358 121 340 106 344 102
        361 113 350 90 354 87 371 104 368 80 375 80 387 111 391 100 396 99 393 128
        410 150 428 154Z""",
        (432, 194),
        78,
        64,
        "M450 156 L416 182 434 208 472 217 487 187Z",
        4,
    )
    cutout(
        video,
        head,
        "point",
        319,
        """
        M96 194 L128 207 147 217 154 247 180 225 205 216 Q212 216 206 221 L194 226
        196 245 163 258 169 270 151 283 169 335 178 354 177 366 171 371 174 407 174 453
        177 506 Q197 518 209 524 L207 530 180 529 163 524 151 523 150 439 134 398
        122 450 121 506 138 541 Q138 553 114 542 L103 513 96 448 99 392 92 371 82 366
        92 296 68 247 Q56 224 84 209Z""",
        (117, 197),
        60,
        -3,
        "M98 166 L96 195 126 206 133 173Z",
        2,
        True,
    )
    cutout(
        video,
        head,
        "bow",
        385,
        """
        M194 190 L217 177 264 156 Q323 147 356 186 Q399 221 347 257 L359 305 Q359 337 345 346
        L336 393 332 461 321 530 340 565 Q334 571 312 566 L295 552 289 541 262 564 Q224 571 226 563
        L254 529 249 442 250 405 238 346 236 287 Q198 294 197 260 L189 204Z
        M293 351 L287 405 288 527 295 525 300 391Z""",
        (239, 197),
        80,
        -24,
        "M209 156 L246 204 275 170 252 135Z",
        4,
    )
    cutout(
        video,
        head,
        "reach",
        550,
        """
        M384 310 L445 276 468 292 470 277 Q459 202 455 178 Q454 151 471 164
        Q492 184 498 262 Q503 296 520 276 Q563 229 576 230 L576 261 544 302
        576 318 576 397 547 365 Q559 421 520 432 L497 429 493 463 518 482 545 474 576 474
        576 576 318 576 335 495 350 393 Q259 435 291 459 L311 481 304 513 291 493 272 472
        256 476 Q267 423 312 405 L356 382 369 330 381 325Z""",
        (400, 308),
        120,
        -6,
        "M379 256 L388 310 397 323 446 277 439 248 Z",
        0,
    )
    cutout(
        video,
        head,
        "caster",
        125,
        """
        M254 107 L222 135 153 252 158 293 197 275 221 288 276 411 315 416 356 410
        403 381 422 313 391 279 339 137 308 119Z""",
        (282, 142),
        97,
        -6,
        "M257 95 L264 143 305 162 311 100 Z",
        0,
    )
    hands = frame(video, 125)
    save(
        "hands",
        np.dstack(
            (
                mono(hands, 1.12, -12),
                matte("""M154 293 Q150 263 187 215 L212 219
        216 190 Q221 163 257 135 Q271 131 261 149 L245 173 275 143 Q303 125 291 145
        L262 174 Q279 157 303 159 Q317 158 310 169 L275 181 Q302 176 323 194 L326 212
        296 199 279 197 Q254 235 218 240 L198 260 173 286 Z
        M420 299 Q430 330 404 381 L378 385 380 416 Q351 487 339 471 L352 440
        Q332 484 313 475 L336 447 294 461 277 458 278 444 314 444 326 426
        Q282 437 276 425 L279 421 313 418 351 389 379 361 399 366Z"""),
            )
        ),
    )
    palm = frame(video, 338)
    patch = matte("M59 319 H179 V409 L119 423 89 405 62 381Z")
    patch = cv2.GaussianBlur(patch, (0, 0), 8) / 255
    palm = np.uint8(palm * (1 - patch[:, :, None]) + patch[:, :, None] * 246)
    save(
        "palm",
        np.dstack(
            (
                mono(palm),
                matte(
                    "M0 383 Q9 366 103 389 L80 364 Q68 326 98 351 L147 391 169 405 182 433 Q195 431 205 468 L214 501 232 539 252 576 0 576 Z"
                ),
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


def prepare(clip, photo, upscale):
    MEDIA.mkdir(exist_ok=True)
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
    video = cv2.VideoCapture(str(clip))
    if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != 687:
        raise ValueError("The edit requires the 687-frame reference")
    head = portrait(cv2.imread(str(photo)), upscale)
    figures(video, head)
    captions(video)
    video.release()
