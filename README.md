# Video Speech Continuation

A local FastAPI application that transcribes a video, predicts what the speaker might say next, and generates the result as speech in a similar voice.

## Pipeline

| Step | Tool |
|---|---|
| Extract audio | FFmpeg |
| Separate speech from music | Demucs |
| Detect language and transcribe | Whisper Turbo |
| Predict the next sentences | Qwen2.5-1.5B-Instruct |
| Generate speech | Chatterbox |

## Features

- Web interface with step-by-step progress
- Predicted or user-supplied text
- Speech output in 23 languages
- Background job queue and cached results for repeated videos
- Offline use after the models are downloaded
- Automatic model unloading when GPU memory runs out

## Getting Started

On Windows with Python 3.10 to 3.12 installed:

```bat
git clone https://github.com/Nandhu0107/Video-speech-continuation.git
cd Video-speech-continuation
run.bat
```

The first run creates an environment, installs packages, and downloads several large models. Then open `http://127.0.0.1:8000`. The pinned PyTorch build targets CUDA 12.8; an NVIDIA GPU is recommended.

To install manually, use both commands. Chatterbox is installed without its dependencies because it pins an older PyTorch version; the packages it needs are already in `requirements.txt`.

```bash
pip install -r requirements.txt
pip install --no-deps chatterbox-tts==0.1.7
```

## Responsible Use

Use only recordings of people who have agreed to have their voice reproduced, and label the output as AI-generated. Predicted text is invented by a language model and must not be presented as something the speaker said.

## Limitations

The server has no authentication and is intended for local use only. Job status is held in memory and is lost on restart.

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
