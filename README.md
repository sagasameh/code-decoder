# Code Decoder

A Flask web app that explains code line by line in English and Arabic, reads the explanation aloud, and animates common algorithms and data structures.

The app sends the code to a hosted large language model and shows the explanation next to it. It is a wrapper around hosted models: there is no trained model in this repository and no accuracy numbers are claimed.

## What it does

- **Line-by-line explanation** of pasted or uploaded code, in English and Arabic
- **Voice narration** of the explanation, through a text-to-speech service
- **Document and image input**: PDF pages and images of code are read and explained
- **Algorithm animations**: step-by-step visualisations of common algorithms and data structures
- **Complexity notes**: time and space complexity for the submitted code

## How it works

`app.py` is a Flask server. The browser page posts code to the server, the server asks a hosted model for a structured explanation, and returns it as JSON. Audio is generated through a TTS provider. Animations are rendered from the same explanation payload.

The model provider is configurable and falls back to a second provider when the first one is unavailable.

## Configuration

All keys are read from environment variables. Nothing is stored in the repository.

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Primary hosted model provider |
| `GROQ_API_KEY` | Optional fallback provider |
| `OPENCODE_API_KEY` | Optional third provider |

Optional settings such as model names, upload limits and page limits are also environment variables with sensible defaults in `app.py`.

## Running it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here
python app.py
```

The server listens on the port Flask chooses and serves the page at `/`.

## Deployment

It runs on a Hugging Face Space as a Flask app, with the API keys set as Space secrets.

## Status

This is a personal project, published as it was written. It depends on external model and TTS providers, so it needs its own keys to run.
