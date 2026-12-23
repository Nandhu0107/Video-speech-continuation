import gc
import hashlib
import os
import re
import shutil
import subprocess
import warnings

# harmless notice from the voice watermark library (perth)
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

# once setup_once.py has downloaded every model, work fully offline:
# no internet checks, no re-downloads, faster start of every step
base_dir = os.path.dirname(os.path.abspath(__file__))
ready_flag = os.path.join(base_dir, ".models_ready")
if os.path.exists(ready_flag):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# hide terminal progress bars (sampling, loading weights); progress shows on the web page
os.environ["TQDM_DISABLE"] = "1"

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    # faster maths on the graphics card with no audible difference
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
whisper_model = "turbo"
demucs_model = "htdemucs"
llm = "Qwen/Qwen2.5-1.5B-Instruct"
context_words = 1200
llm_temperature = 0.8
ref_min_sec, ref_max_sec = 6.0, 10.0
max_chars = 250
pause_sec = 0.25
exaggeration = 0.5
cfg_weight = 0.5

chatterbox_languages = {
    "ar": "arabic", "da": "danish", "de": "german", "el": "greek", "en": "english",
    "es": "spanish", "fi": "finnish", "fr": "french", "he": "hebrew", "hi": "hindi",
    "it": "italian", "ja": "japanese", "ko": "korean", "ms": "malay", "nl": "dutch",
    "no": "norwegian", "pl": "polish", "pt": "portuguese", "ru": "russian",
    "sv": "swedish", "sw": "swahili", "tr": "turkish", "zh": "chinese",
}


# every model is loaded once and then stays in memory for all later videos.
# if the gpu runs out of memory, the app switches to unloading after each step.
keep_models_loaded = True
_models = {}


def get_model(name, loader):
    if name in _models:
        return _models[name]
    model = loader()
    if keep_models_loaded:
        _models[name] = model
    return model


def unload_all():
    global keep_models_loaded
    keep_models_loaded = False
    _models.clear()
    _conds.clear()
    free_memory()


def done_with():
    if not keep_models_loaded:
        free_memory()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def whisper_dir():
    cache = os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
    return os.path.join(cache, "whisper")


def extract_audio(video_path, wav_path):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", video_path,
         "-vn", "-ac", "2", "-ar", "44100", wav_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("could not read audio from this file. it may be broken or not a video")
    if sf.info(wav_path).duration < 1:
        raise RuntimeError("the video has no audio or it is too short")


def load_demucs():
    from demucs.pretrained import get_model as demucs_get
    return demucs_get(demucs_model).to(device).eval()


def load_whisper():
    import whisper
    # load the saved file directly: whisper's own check reads the whole 1.5 gb file
    # into memory every time, which is slow and can fail on windows
    saved = os.path.join(whisper_dir(), os.path.basename(whisper._MODELS[whisper_model]))
    if os.path.isfile(saved) and os.path.getsize(saved) > 100 * 1024 ** 2:
        return whisper.load_model(saved, device=device)
    return whisper.load_model(whisper_model, device=device, download_root=whisper_dir())


def load_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(llm)
    model = AutoModelForCausalLM.from_pretrained(
        llm, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    return tok, model


def isolate_speech(in_wav, out_wav):
    from demucs.apply import apply_model
    model = get_model("demucs", load_demucs)
    wav, file_sr = sf.read(in_wav, always_2d=True, dtype="float32")
    wav = wav.T
    if file_sr != model.samplerate:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=model.samplerate)
    if wav.shape[0] == 1:
        wav = np.vstack([wav, wav])
    wav = torch.from_numpy(np.ascontiguousarray(wav[:2]))
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(model, ((wav - mean) / std)[None], device=device,
                              split=True, overlap=0.25)[0]
    sources = sources * std + mean
    voice = sources[model.sources.index("vocals")].mean(0).cpu().numpy()
    peak = np.abs(voice).max()
    if peak > 1:
        voice = voice / peak
    sf.write(out_wav, voice.astype("float32"), model.samplerate)
    del model, sources
    done_with()


def best_reference(segs):
    best, best_score = None, -1e9
    for i in range(len(segs)):
        start, end, scores, j = segs[i]["start"], segs[i]["end"], [], i
        while j < len(segs) and segs[j]["end"] - start <= ref_max_sec:
            if j > i and segs[j]["start"] - segs[j - 1]["end"] > 1.0:
                break
            end = segs[j]["end"]
            scores.append(segs[j]["avg_logprob"] - segs[j]["no_speech_prob"])
            j += 1
        if ref_min_sec <= end - start <= ref_max_sec and scores:
            score = float(np.mean(scores))
            if score > best_score:
                best, best_score = (start, end), score
    return best


def detect_language(model, audio):
    """whisper normally guesses the language from the first 30 seconds only, which is
    often music or an intro. check up to 6 parts across the whole audio and take the
    language most of them agree on."""
    import whisper
    window = 30 * 16000
    starts = np.linspace(0, max(len(audio) - window, 0), num=6).astype(int)
    votes = {}
    for s in sorted(set(starts)):
        part = whisper.pad_or_trim(torch.from_numpy(audio[s:s + window]))
        if part.abs().max() < 0.01:
            continue
        mel = whisper.log_mel_spectrogram(part, n_mels=model.dims.n_mels).to(model.device)
        with torch.no_grad():
            _, probs = model.detect_language(mel)
        best = max(probs, key=probs.get)
        votes[best] = votes.get(best, 0) + probs[best]
    return max(votes, key=votes.get) if votes else None


def join_audio(original_wav, speech_wav, out_wav, gap_sec=0.6):
    """the full video audio, a short pause, then the predicted speech."""
    orig, sr = sf.read(original_wav, always_2d=True, dtype="float32")
    speech, speech_sr = sf.read(speech_wav, dtype="float32")
    if speech.ndim > 1:
        speech = speech.mean(1)
    if speech_sr != sr:
        speech = librosa.resample(speech, orig_sr=speech_sr, target_sr=sr)
    speech = np.repeat(speech[:, None], orig.shape[1], axis=1)
    gap = np.zeros((int(gap_sec * sr), orig.shape[1]), dtype=np.float32)
    sf.write(out_wav, np.concatenate([orig, gap, speech]), sr)


def transcribe(wav_path, ref_path, language=None):
    model = get_model("whisper", load_whisper)
    audio, _ = librosa.load(wav_path, sr=16000, mono=True)
    audio = audio.astype(np.float32)
    if language is None:
        language = detect_language(model, audio)
    # not feeding the previous text back in stops whisper from getting stuck repeating
    # one line (it re-runs those parts, which is slow and gives a wrong transcript)
    result = model.transcribe(audio, language=language, fp16=(device == "cuda"),
                              condition_on_previous_text=False)
    del model
    done_with()

    segs = [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip(),
             "avg_logprob": float(s["avg_logprob"]), "no_speech_prob": float(s["no_speech_prob"])}
            for s in result["segments"] if s["text"].strip()]
    if not segs:
        raise RuntimeError("no speech was found in this video")

    ref = best_reference(segs)
    if ref is None:
        longest = max(segs, key=lambda s: s["end"] - s["start"])
        if longest["end"] - longest["start"] < 3:
            raise RuntimeError("need at least 6 seconds of continuous clear speech to copy the voice")
        ref = (longest["start"], min(longest["end"], longest["start"] + ref_max_sec))
    start, end = ref
    y, file_sr = librosa.load(wav_path, sr=None, mono=True, offset=start, duration=end - start)
    sf.write(ref_path, y, file_sr)

    return {
        "text": " ".join(s["text"] for s in segs),
        "language": language or result["language"],
        "segments": segs,
        "reference": [round(start, 1), round(end, 1)],
    }


def predict_text(transcript, n_sentences):
    context = " ".join(transcript.split()[-context_words:])
    tok, model = get_model("llm", load_llm)
    messages = [
        {"role": "system", "content":
            "you continue transcripts of spoken audio. write only the words the same speaker "
            "says next: same language, same speaking style, same topic. plain spoken sentences, "
            "no headings, no quotes, no lists, no notes."},
        {"role": "user", "content":
            f"transcript:\n\n{context}\n\ncontinue what this speaker says next, "
            f"about {n_sentences} sentences."},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = ""
    # small models often stop early, so keep asking it to continue until there are
    # enough sentences (at most 5 rounds)
    for _ in range(5):
        inputs = tok(prompt + text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60 * n_sentences, do_sample=True,
                                 temperature=llm_temperature, top_p=0.9, repetition_penalty=1.1,
                                 pad_token_id=tok.eos_token_id)
        more = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if not more:
            break
        text = f"{text} {more}".strip()
        if count_sentences(text) >= n_sentences:
            break
    text = trim_sentences(text, n_sentences)
    del model, out
    done_with()
    if not text:
        raise RuntimeError("the language model returned no text, try again")
    return text


def sentence_list(text):
    return [s for s in re.split(r"(?<=[.!?।])\s+", " ".join(text.split())) if s]


def count_sentences(text):
    return len(sentence_list(text))


def trim_sentences(text, n):
    return " ".join(sentence_list(text)[:n])


def split_text(text, limit=max_chars):
    sentences = re.split(r"(?<=[.!?।])\s+", " ".join(text.split()))
    chunks, cur = [], ""
    for s in sentences:
        while len(s) > limit:
            cut = max(s.rfind(",", 0, limit), s.rfind(" ", 0, limit))
            cut = cut if cut > 0 else limit
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if len(cur) + len(s) + 1 <= limit:
            cur = f"{cur} {s}".strip()
        else:
            chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


def load_tts_en():
    from chatterbox.tts import ChatterboxTTS
    return ChatterboxTTS.from_pretrained(device=device)


def load_tts_multi():
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    return ChatterboxMultilingualTTS.from_pretrained(device=device)


def load_tts(language):
    if language == "en":
        return get_model("tts_en", load_tts_en), None
    if language not in chatterbox_languages:
        names = ", ".join(sorted(chatterbox_languages.values()))
        raise RuntimeError(f"the voice model can't speak '{language}'. supported languages: {names}")
    return get_model("tts_multi", load_tts_multi), language


speech_cache_dir = os.path.join(base_dir, "cache", "speech")


def file_hash(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


_conds = {}


def speak(text, language, ref_path, out_path, on_part=None):
    chunks = split_text(text)
    if not chunks:
        raise RuntimeError("there is no text to speak")
    ref_key = file_hash(ref_path)
    settings = f"{language}|{exaggeration}|{cfg_weight}|{ref_key}"

    # every sentence part is saved on its own, so any part already spoken in this
    # voice (a repeated line, the same video again) is reused without sampling
    def part_file(chunk):
        return os.path.join(speech_cache_dir,
                            hashlib.sha1(f"{chunk}|{settings}".encode()).hexdigest() + ".npy")

    todo = [c for c in dict.fromkeys(chunks) if not os.path.exists(part_file(c))]
    tts, language_id, sr = None, None, None
    if todo:
        tts, language_id = load_tts(language)
        sr = tts.sr
        # the voice sample is analysed once and reused for later jobs
        conds_key = (id(tts), ref_key)
        if conds_key in _conds:
            tts.conds = _conds[conds_key]
        else:
            tts.prepare_conditionals(ref_path, exaggeration=exaggeration)
            if keep_models_loaded:
                _conds.clear()
                _conds[conds_key] = tts.conds
        os.makedirs(speech_cache_dir, exist_ok=True)
        for i, chunk in enumerate(todo, 1):
            if on_part:
                on_part(i, len(todo))
            kwargs = {"exaggeration": exaggeration, "cfg_weight": cfg_weight}
            if language_id:
                kwargs["language_id"] = language_id
            with torch.inference_mode():
                wav = tts.generate(chunk, **kwargs)
            np.save(part_file(chunk), wav.squeeze(0).cpu().numpy().astype(np.float32))

    sr = sr or 24000  # chatterbox always speaks at 24 khz
    pause = np.zeros(int(pause_sec * sr), dtype=np.float32)
    audio = []
    for chunk in chunks:
        audio += [np.load(part_file(chunk)), pause]
    sf.write(out_path, np.concatenate(audio), sr)
    del tts
    done_with()
