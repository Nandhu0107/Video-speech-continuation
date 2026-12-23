"""run once: downloads every model the app uses, then marks the project as ready.
after this, app.py runs fully offline and never downloads again."""
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
flag = os.path.join(base_dir, ".models_ready")
if os.path.exists(flag):
    os.remove(flag)  # allow internet while downloading

import pipeline as p

steps = [
    ("demucs (music removal)", p.load_demucs),
    ("whisper (transcription)", p.load_whisper),
    ("qwen (text prediction)", p.load_llm),
    ("chatterbox english voice", p.load_tts_en),
    ("chatterbox multilingual voice", p.load_tts_multi),
]
p.device = "cpu"  # only downloading, no need for the gpu
for name, loader in steps:
    print(f"getting {name} ...", flush=True)
    model = loader()
    del model
    p.free_memory()

import imageio_ffmpeg
imageio_ffmpeg.get_ffmpeg_exe()

open(flag, "w").write("ok")
print("all models saved. the app will now run offline.")
