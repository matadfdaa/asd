# ChatGPT · монтаж по референсу

Сценарий собирает квадратный ролик на 687 кадров (22,9 с, 30 кадров/с) из двух локальных файлов. На выходе — MP4, 1080 × 1080, H.264 и AAC. Видео содержит короткие вспышки.

## Сборка

Нужны Python 3.11, FFmpeg с libx264, Cairo, EGL, OpenGL и шрифты Liberation и DejaVu. На Debian:

```sh
sudo apt-get install python3-venv ffmpeg libcairo2 libegl1 libgl1 fonts-liberation2 fonts-dejavu-core
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python render.py original.mp4 portrait.png ChatGPT-Edit.mp4 --upscale
```

`original.mp4` — исходный клип 576 × 576, `portrait.png` — исходное фото 232 × 217. Маски, подписи и монтажные точки подобраны для этих конкретных файлов, а не для произвольных изображений тех же размеров. Без `--upscale` можно пропустить установку PyTorch: портрет будет увеличен методом Ланцоша.

`plates.py` готовит маски и фотослои. При первой сборке он загружает в `media/` текстуру Земли из примеров three.js, знак OpenAI из Simple Icons и, с `--upscale`, веса Real-ESRGAN general x4v3. Контрольные суммы проверяются перед использованием. Исходные файлы обрабатываются локально. Не запускайте два рендера одновременно в одной папке: они используют общий рабочий каталог `media/`.

В `scenes.py` находятся сцены и границы склеек `SHOTS`, в `graphics.py` — отрисовка радужки, Земли и других эффектов. `render.py` накладывает подписи, собирает звук из оригинала и финальных звуков клавиш, затем передаёт кадры в FFmpeg.

## Проверка экспорта

```sh
ffmpeg -v error -xerror -i ChatGPT-Edit.mp4 -f null -
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,duration,nb_frames -of compact ChatGPT-Edit.mp4
```

Длительность обеих дорожек должна быть 22,900 с, у видеодорожки — 687 кадров. Медиафайлы не входят в репозиторий.
