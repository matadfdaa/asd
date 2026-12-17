# ChatGPT · монтаж по референсу

Сценарий собирает квадратный ролик на 1374 кадра (22,9 с, 60 кадров/с) из двух локальных файлов. На выходе — MP4, 1080 × 1080, H.264 и AAC. Видео содержит короткие вспышки.

## Сборка

Нужны Python 3.11, FFmpeg с libx264, Cairo, EGL, OpenGL и шрифты Liberation и DejaVu. На Debian:

```sh
sudo apt-get install python3-venv ffmpeg libcairo2 libegl1 libgl1 fonts-liberation2 fonts-dejavu-core
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python render.py original.mp4 portrait.png ChatGPT-Remix.mp4 --upscale
```

`original.mp4` — исходный клип 576 × 576, `portrait.png` — исходное фото 232 × 217. Маски, подписи и монтажные точки подобраны для этих конкретных файлов, а не для произвольных изображений тех же размеров. Без `--upscale` можно пропустить установку PyTorch: портрет будет увеличен методом Ланцоша.

`plates.py` готовит маски и фотослои. При первой сборке он загружает в `media/` текстуру Земли из примеров three.js, шрифт Anton, знак OpenAI из Simple Icons и, с `--upscale`, веса Real-ESRGAN general x4v3 и GFPGAN 1.4. Модель восстанавливает детали лица по исходному снимку, поэтому они могут отличаться от оригинала. Контрольные суммы проверяются перед использованием. Фото и клип обрабатываются локально. Не запускайте два рендера одновременно в одной папке: они используют общий рабочий каталог `media/`.

В `scenes.py` находятся сцены и границы склеек `SHOTS`, в `graphics.py` — отрисовка радужки, Земли и других эффектов. Точки монтажа задаются в кадрах оригинала (30 кадров/с). Каждый промежуточный кадр рассчитывается отдельно. `optics.py` объединяет до пяти моментальных экспозиций при движении, меняет фокус и добавляет свечение. `render.py` накладывает подписи, микширует музыку и звуковые эффекты и передаёт кадры в FFmpeg.

## Проверка экспорта

```sh
ffmpeg -v error -xerror -i ChatGPT-Remix.mp4 -f null -
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,duration,nb_frames -of compact ChatGPT-Remix.mp4
```

Длительность обеих дорожек должна быть 22,900 с, у видеодорожки — 1374 кадра. Для версии без заставки оставьте первые 18,9 с и добавьте плавное затухание звука с 18,53 с. Медиафайлы не входят в репозиторий.
