<h1 align="center">
  <img src="docs/images/ogmios.webp" width="640" alt="Ogmios">
</h1>

Named after the Gaulish god of eloquence, drawn with fine chains running from his tongue to the ears of those who
listen to him.

Self-hosted speech service on CPU: dictation (speech to text) and read-aloud (text to speech), behind the same
routes as the OpenAI audio API. No GPU, no call to a third party at run time, no audio or text kept or logged.

## Run

```sh
export API_KEY=$(openssl rand -hex 32)
docker run -d --name ogmios --restart unless-stopped -e API_KEY \
  --read-only --tmpfs /tmp:size=256m --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:3014:3014 ghcr.io/e-xode/ogmios:latest
```

The service speaks plain HTTP: put a TLS reverse proxy in front of it before exposing it. The Bearer key is its
only protection, so limit or ban repeated refused requests at the proxy.

## API

| Route | What it does |
| --- | --- |
| `POST /v1/audio/transcriptions` | multipart `file`, optional `model`, `language`, `response_format=text` |
| `POST /v1/audio/speech` | JSON `input`, optional `model`, `voice`, `response_format`, `speed`, `stream_format` |
| `GET /v1/models` | the models below |
| `GET /` | a small dictation page |
| `GET /healthz` | health check, no key |

```sh
curl -H "Authorization: Bearer $API_KEY" -F file=@memo.m4a -F language=en http://127.0.0.1:3014/v1/audio/transcriptions
curl -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":"The build is done."}' http://127.0.0.1:3014/v1/audio/speech -o reply.mp3
```

With `"stream_format": "audio"`, speech is sent while it is made, in every format; `pcm` is 16-bit little-endian mono at
24 kHz, the simplest to play on arrival. Over HTTP/1.1, an answer cut short lacks its last chunk, which HTTP clients
report as an error. Behind nginx older than 1.29.7, set `proxy_http_version 1.1;` to keep that sign. `sse` is not
offered: any other value gets the whole file. Four answers at most are streamed at a time, the next ones get the whole
file; a streamed answer still unread after 10 minutes is cut.

Both audio routes answer with a `Server-Timing` header: waiting and processing times, in milliseconds.

The published image reads aloud with one French voice, `estelle`: a text in another language is read by it too, with a
French accent, and its numbers and signs are said in French. An image built with `ENGLISH=1` also reads English: name `pocket-tts-french` or `pocket-tts-english` as
`model`, or let the service tell the language from the text.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `API_KEY` | none, required | at least 32 characters |
| `STT_ENGINE` | `canary` | default dictation model among those of the image: `canary`, `parakeet`, `cohere` |
| `STT_LANGUAGE` | `fr` | language assumed by Canary and Cohere when the request names none |
| `THREADS`, `TTS_THREADS` | `4`, `2` | CPU threads for dictation and read-aloud |
| `PORT` | `3014` | listening port |

The published image carries one dictation model, Canary, and one voice, French. To add the others, build your own:

```sh
docker build --build-arg PARAKEET=1 --build-arg COHERE=1 --build-arg ENGLISH=1 -t ogmios .
```

One dictation model is held in memory at a time; asking for another one by name loads it in its place.

## Development

| Path | What it holds |
| --- | --- |
| `src/` | the service: `server.py`, `spoken.py` (language and French numbers), `index.html` |
| `scripts/` | build-time downloads of the model weights, at pinned revisions |
| `tests/` | `smoke.py`, run inside a started container |

Build the image and try it, as the CI does:

```sh
docker build -t ogmios:check .
docker run -d --name ogmios-check --network none -e API_KEY="$(openssl rand -hex 32)" ogmios:check
docker logs -f ogmios-check                              # wait for "ready on", then Ctrl-C
docker exec -i ogmios-check python - < tests/smoke.py   # add -e ENGLISH=1 for an image built with it
docker rm -f ogmios-check
```

## Models, voices and licences

The code is MIT. The image also carries model weights, each under its own licence, fetched at pinned revisions.

| Model | Used for | Source | Licence |
| --- | --- | --- | --- |
| NVIDIA Parakeet TDT 0.6b v3 | dictation, fastest, optional | [istupakov/parakeet-tdt-0.6b-v3-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) (int8 ONNX conversion) | CC-BY-4.0 |
| NVIDIA Canary 1B v2 | dictation | [istupakov/canary-1b-v2-onnx](https://huggingface.co/istupakov/canary-1b-v2-onnx) (int8 ONNX conversion) | CC-BY-4.0 |
| Cohere Transcribe 03-2026 | dictation, slowest, optional | [OpenVoiceOS-Model-Exports/cohere-transcribe-2b-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/cohere-transcribe-2b-onnx) (third-party int8 export) | Apache-2.0 |
| Kyutai Pocket TTS, French, English optional | read-aloud | [kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) | CC-BY-4.0, see its prohibited uses |
| Voices `estelle`, and `alba` with the optional English | read-aloud | [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) (`alba`: Alba MacKenna) | CC-BY-4.0 |

The weights that can clone a voice are not included.
