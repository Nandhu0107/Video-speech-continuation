import hashlib
import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import torch

import pipeline

base_dir = os.path.dirname(os.path.abspath(__file__))
jobs_dir = os.path.join(base_dir, "jobs")
static_dir = os.path.join(base_dir, "static")
cache_dir = os.path.join(base_dir, "cache", "videos")
video_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v", ".3gp"}
max_upload_mb = 1000
step_names = ["extract", "isolate", "transcribe", "predict", "speak"]

os.makedirs(jobs_dir, exist_ok=True)
app = FastAPI(title="video speech ai")
jobs = {}
job_queue = queue.Queue()
order = []


def set_step(job, name, state, detail=""):
    job["steps"][name] = state
    job["step"] = name
    job["detail"] = detail


def prepare_video(job, folder, ref, original):
    """extract, remove music and transcribe. results are saved per video, so the
    same video uploaded again skips these steps."""
    key = f'v2_{job["video_hash"]}_{int(job["remove_music"])}_{job["language"]}'
    saved = os.path.join(cache_dir, key)
    saved_json = os.path.join(saved, "result.json")
    if os.path.exists(saved_json) and os.path.exists(os.path.join(saved, "original_audio.wav")):
        for name in ("extract", "isolate", "transcribe"):
            set_step(job, name, "done", "reused from before")
        shutil.copy(os.path.join(saved, "reference_voice.wav"), ref)
        shutil.copy(os.path.join(saved, "original_audio.wav"), original)
        with open(saved_json, encoding="utf-8") as f:
            return json.load(f)

    audio = original
    voice = os.path.join(folder, "voice.wav")
    set_step(job, "extract", "running")
    pipeline.extract_audio(job["video"], audio)
    set_step(job, "extract", "done")

    if job["remove_music"]:
        set_step(job, "isolate", "running")
        pipeline.isolate_speech(audio, voice)
        set_step(job, "isolate", "done")
    else:
        shutil.copy(audio, voice)
        set_step(job, "isolate", "skipped")

    set_step(job, "transcribe", "running")
    forced = None if job["language"] == "auto" else job["language"]
    result = pipeline.transcribe(voice, ref, language=forced)
    set_step(job, "transcribe", "done")

    os.makedirs(saved, exist_ok=True)
    shutil.copy(ref, os.path.join(saved, "reference_voice.wav"))
    shutil.copy(original, os.path.join(saved, "original_audio.wav"))
    with open(saved_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    try:
        os.remove(voice)
    except OSError:
        pass
    return result


def run_job(job_id, retry=True):
    job = jobs[job_id]
    folder = os.path.join(jobs_dir, job_id)
    ref = os.path.join(folder, "reference_voice.wav")
    out = os.path.join(folder, "generated_speech.wav")
    original = os.path.join(folder, "original_audio.wav")
    full = os.path.join(folder, "full_audio.wav")
    transcript_speech = os.path.join(folder, "transcript_speech.wav")
    cloned = os.path.join(folder, "transcript_and_prediction.wav")
    job["status"] = "running"
    job["started"] = time.time()
    try:
        result = prepare_video(job, folder, ref, original)
        job["transcript"] = result["text"]
        job["detected_language"] = result["language"]
        job["reference_range"] = result["reference"]

        if job["mode"] == "custom":
            job["speech_text"] = job["custom_text"]
            set_step(job, "predict", "skipped")
        else:
            set_step(job, "predict", "running")
            job["speech_text"] = pipeline.predict_text(result["text"], job["sentences"])
            set_step(job, "predict", "done")

        set_step(job, "speak", "running")
        pipeline.speak(job["speech_text"], result["language"], ref, out,
                       on_part=lambda i, n: job.update(detail=f"part {i} of {n}"))
        pipeline.join_audio(original, out, full)
        if job["speak_transcript"]:
            pipeline.speak(result["text"], result["language"], ref, transcript_speech,
                           on_part=lambda i, n: job.update(detail=f"transcript part {i} of {n}"))
            pipeline.join_audio(transcript_speech, out, cloned, gap_sec=0.4)
        set_step(job, "speak", "done")

        job["status"] = "done"
        job["detail"] = ""
    except Exception as e:
        if retry and isinstance(e, torch.cuda.OutOfMemoryError):
            # gpu too small to keep every model loaded: unload after each step and redo the job
            print("gpu memory full, switching to unloading models after each step")
            job["status"] = "retry"
            return

        traceback.print_exc()
        if job.get("step"):
            job["steps"][job["step"]] = "error"
        job["status"] = "error"
        job["error"] = str(e) or e.__class__.__name__
        pipeline.free_memory()
    finally:
        job["finished"] = time.time()
        if job["status"] in ("done", "error"):
            try:
                os.remove(job["video"])
            except OSError:
                pass


def worker():
    while True:
        job_id = job_queue.get()
        run_job(job_id)
        if jobs[job_id]["status"] == "retry":
            pipeline.unload_all()
            jobs[job_id]["steps"] = {s: "pending" for s in step_names}
            run_job(job_id, retry=False)
        job_queue.task_done()


threading.Thread(target=worker, daemon=True).start()


def public(job):
    keys = ["id", "status", "step", "detail", "steps", "error", "transcript", "speech_text",
            "detected_language", "reference_range", "mode", "speak_transcript", "filename", "created", "started", "finished"]
    data = {k: job.get(k) for k in keys}
    if job["status"] == "queued":
        waiting = [j for j in order if jobs[j]["status"] == "queued"]
        data["queue_position"] = waiting.index(job["id"]) + 1
    return data


@app.get("/api/languages")
def languages():
    return {"speak": pipeline.chatterbox_languages, "device": pipeline.device}


@app.post("/api/jobs")
def create_job(
    video: UploadFile = File(...),
    mode: str = Form("predict"),
    sentences: int = Form(8),
    custom_text: str = Form(""),
    remove_music: bool = Form(True),
    speak_transcript: bool = Form(True),
    language: str = Form("auto"),
):
    ext = os.path.splitext(video.filename or "")[1].lower()
    if ext not in video_exts:
        raise HTTPException(400, f"this is not a supported video file. use: {', '.join(sorted(video_exts))}")
    if mode not in ("predict", "custom"):
        raise HTTPException(400, "mode must be 'predict' or 'custom'")
    if mode == "custom" and not custom_text.strip():
        raise HTTPException(400, "type the text you want the voice to say")
    if language != "auto" and language not in pipeline.chatterbox_languages:
        raise HTTPException(400, f"unsupported language '{language}'")
    sentences = max(1, min(int(sentences), 30))

    job_id = uuid.uuid4().hex[:12]
    folder = os.path.join(jobs_dir, job_id)
    os.makedirs(folder)
    video_path = os.path.join(folder, "input" + ext)
    size = 0
    video_hash = hashlib.sha1()
    with open(video_path, "wb") as f:
        while chunk := video.file.read(1024 * 1024):
            size += len(chunk)
            video_hash.update(chunk)
            if size > max_upload_mb * 1024 * 1024:
                f.close()
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(413, f"video is larger than {max_upload_mb} mb")
            f.write(chunk)

    jobs[job_id] = {
        "id": job_id, "status": "queued", "step": None, "detail": "", "error": None,
        "steps": {s: "pending" for s in step_names},
        "video": video_path, "video_hash": video_hash.hexdigest(),
        "filename": video.filename, "mode": mode,
        "sentences": sentences, "custom_text": custom_text.strip(),
        "remove_music": remove_music, "speak_transcript": speak_transcript, "language": language, "created": time.time(),
    }
    order.append(job_id)
    job_queue.put(job_id)
    return public(jobs[job_id])


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "job not found")
    return public(jobs[job_id])


def job_file(job_id, name, download_name):
    path = os.path.join(jobs_dir, job_id, name)
    if job_id not in jobs or not os.path.isfile(path):
        raise HTTPException(404, "file not ready")
    return FileResponse(path, media_type="audio/wav", filename=download_name)


@app.get("/api/jobs/{job_id}/audio")
def get_audio(job_id: str):
    return job_file(job_id, "generated_speech.wav", "generated_speech.wav")


@app.get("/api/jobs/{job_id}/original")
def get_original(job_id: str):
    return job_file(job_id, "original_audio.wav", "original_audio.wav")


@app.get("/api/jobs/{job_id}/full")
def get_full(job_id: str):
    return job_file(job_id, "full_audio.wav", "full_audio_with_prediction.wav")


@app.get("/api/jobs/{job_id}/transcript_audio")
def get_transcript_audio(job_id: str):
    return job_file(job_id, "transcript_speech.wav", "transcript_speech.wav")


@app.get("/api/jobs/{job_id}/cloned")
def get_cloned(job_id: str):
    return job_file(job_id, "transcript_and_prediction.wav", "transcript_and_prediction.wav")


@app.get("/api/jobs/{job_id}/reference")
def get_reference(job_id: str):
    return job_file(job_id, "reference_voice.wav", "reference_voice.wav")


app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
