# CLAUDE.md — Ogmios

> Self-hosted speech service on CPU: dictation and read-aloud behind the routes of the OpenAI audio API.
> Public repository, MIT licence. What ships is one container image.

## Stack

Python 3.13, the standard library HTTP server, onnx-asr (dictation), Pocket TTS on torch CPU (read-aloud), ffmpeg.
`Dockerfile` and `requirements*.txt` are authoritative for versions.

| File | Holds |
| --- | --- |
| `src/server.py` | routes, key check, limits, models, audio conversion |
| `src/spoken.py` | language of a text, numbers written out in French |
| `src/index.html` | the small dictation page |
| `scripts/fetch_*.py` | build-time download of the weights, at pinned revisions |
| `tests/smoke.py` | the test, run inside a started container |

## Commands

```sh
docker build -t ogmios:check .
docker run -d --name ogmios-check --network none -e API_KEY="$(openssl rand -hex 32)" ogmios:check
docker exec -i ogmios-check python - < tests/smoke.py    # once the log says "ready on"
```

The build downloads the models: it needs a few gigabytes of disk and several minutes. Nothing runs outside the image.

## Promises every change keeps

- CPU only; no network call at run time.
- No audio and no text logged or kept: logs carry durations, counts and exception types. Library errors may quote the
  text, so never print their message.
- Every route but `/`, `/healthz` and `OPTIONS` needs the key, compared in constant time.
- Every request body, input length and subprocess has a limit.
- The container runs unprivileged, with a read-only root and a writable `/tmp`.
- The API stays compatible with OpenAI clients: a removed route, field or format is a breaking change.

## Code rules

- English only: code, comments, docs, commits, pull requests. A comment says why, not what.
- No confidential information: no real host, address, key or recording in code, tests, docs or commits.
- A new dependency, model or voice needs a reason and a pinned version or revision; each model's licence is listed in
  `README.md`.
- Keep it small: no framework or abstraction the service does not need.
- A change of behaviour is covered by `tests/smoke.py`.

## CI and releases

`main` is protected: every change goes through a pull request, and the `build` check must pass.

`.github/workflows/docker-build.yml` builds the image and runs `tests/smoke.py` with no network on every pull request and push
to `main`. A tag `vX.Y.Z` also publishes the image to `ghcr.io/e-xode/ogmios`. GitHub hosted runners only; actions are
pinned by commit SHA.
