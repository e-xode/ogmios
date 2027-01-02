"""Minimal speech HTTP service: transcription (Canary 1B v2, and optionally Parakeet TDT 0.6b v3 or Cohere Transcribe) and speech
synthesis (Kyutai Pocket TTS, French, and optionally English).

OpenAI-compatible (POST /v1/audio/transcriptions, POST /v1/audio/speech, GET /v1/models), Bearer key from API_KEY.
A request may name a model; an absent or unknown name means the default one.
Neither the audio nor the text is ever logged or kept: only durations are printed.
"""
import ctypes
import gc
import hmac
import io
import itertools
import json
import logging
import os
import queue
import select
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave as wavefile
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnx_asr
import onnxruntime as rt
import torch
from pocket_tts import TTSModel

from spoken import language, spoken

RATE = 16000
PORT = int(os.environ.get("PORT", "3014"))
THREADS = int(os.environ.get("THREADS", "4"))
TTS_THREADS = int(os.environ.get("TTS_THREADS", "2"))
MAX_BYTES = 50 * 1024 * 1024
MAX_SPEECH_BYTES = 100 * 1024
MAX_INPUT_CHARS = 4096
CHUNK_MAX_S = 30
CHUNK_MIN_S = 20
# Below about -50 dBFS over every 100 ms there is no speech, and the decoder models invent text on silence.
SILENCE_RMS = 0.003
ENGINES = {
    "parakeet": ("nemo-parakeet-tdt-0.6b-v3", "/app/model", "parakeet-tdt-0.6b-v3", "nvidia"),
    "cohere": ("nemo-conformer-aed", "/app/model-cohere", "cohere-transcribe-03-2026", "cohere"),
    "canary": ("nemo-canary-1b-v2", "/app/model-canary", "canary-1b-v2", "nvidia"),
}
# An image carries only some of the models.
ENGINES = {engine: spec for engine, spec in ENGINES.items() if Path(spec[1]).is_dir()}
DEFAULT_ENGINE = os.environ.get("STT_ENGINE", "canary")
if DEFAULT_ENGINE not in ENGINES:
    raise SystemExit(f"STT_ENGINE {DEFAULT_ENGINE!r} is not in this image, which has: {', '.join(ENGINES)}")
TRANSCRIPTION_MODELS = {model_id: engine for engine, (_, _, model_id, _) in ENGINES.items()}
# Speech: language -> (package config, model id, voice).
SPEECH = {
    "fr": ("french", "pocket-tts-french", "estelle"),
    "en": ("english", "pocket-tts-english", "alba"),
}
# An image carries only some of the voices; French is always there.
HUB = Path(os.environ.get("HF_HOME", "/app/hf"))
SPEECH = {
    code: spec
    for code, spec in SPEECH.items()
    if code == "fr" or any(HUB.rglob(f"languages/{spec[0]}/model.safetensors"))
}
# OpenAI response_format: ffmpeg output arguments (None: written here) and content type.
FORMATS = {
    "mp3": (["-b:a", "64k", "-f", "mp3"], "audio/mpeg"),
    "opus": (["-c:a", "libopus", "-f", "ogg"], "audio/ogg"),
    "aac": (["-c:a", "aac", "-f", "adts"], "audio/aac"),
    "flac": (["-f", "flac"], "audio/flac"),
    "wav": (None, "audio/wav"),
    "pcm": (None, "audio/pcm"),
}
# What a streamed answer adds: no header to rewrite at the end, and pages short enough to be played on arrival.
STREAMED = {"mp3": ["-write_xing", "0"], "opus": ["-page_duration", "20000"]}
# A streamed answer lasts as long as its client takes to read it: both how long and how many at once are limited.
STREAM_MAX_S = 600
streams = threading.BoundedSemaphore(4)
# Cohere and Canary do not detect the language: the client's "language" field, else this default.
LANGUAGE = os.environ.get("STT_LANGUAGE", "fr")
LANGUAGES = {
    "cohere": frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split()),
    "canary": frozenset("bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split()),
}
API_KEY = os.environ.get("API_KEY", "")
if len(API_KEY) < 32:
    raise SystemExit("API_KEY is missing or shorter than 32 characters")


def load(engine):
    name, directory, _, _ = ENGINES[engine]
    options = rt.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    # Idle threads that spin eat the CPU quota of the container while the speech model runs.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return onnx_asr.load_model(
        name, directory, quantization="int8", sess_options=options, providers=["CPUExecutionProvider"]
    )


# One transcription model in memory: another one asked for by name takes its place.
loaded, model = DEFAULT_ENGINE, load(DEFAULT_ENGINE)


def use(engine):
    global loaded, model
    if engine != loaded:
        loaded, model = None, None
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        model, loaded = load(engine), engine


# The library's own messages may quote the text to be read.
logging.getLogger("pocket_tts").setLevel(logging.CRITICAL)
torch.set_num_threads(TTS_THREADS)
readers = {}
for code, (config, _, name) in SPEECH.items():
    tts = TTSModel.load_model(language=config, quantize=True)
    readers[code] = tts, tts.get_state_for_audio_prompt(name)
SPEECH_RATE = tts.sample_rate
speaking = threading.Lock()
busy = threading.Lock()
PAGE = (Path(__file__).parent / "index.html").read_bytes()


def wav_header(rate, riff_size, data_size):
    """The 44 bytes in front of 16-bit mono samples."""
    return struct.pack(
        "<4sI8sIHHIIHH4sI", b"RIFF", riff_size, b"WAVEfmt ", 16, 1, 1, rate, rate * 2, 2, 16, b"data", data_size
    )


def plain_wav(blob):
    """Samples of a WAV that already is what the models take, else None. Only the plain header with true sizes counts:
    ffmpeg judges everything else."""
    size = len(blob) - 44
    if size <= 0 or size % 2 or not blob.startswith(wav_header(RATE, size + 36, size)):
        return None
    return np.frombuffer(blob, dtype="<i2", offset=44).astype(np.float32) / 32768.0


def decode(blob):
    """Any browser or file format to 16 kHz mono float32, through ffmpeg unless it already is that."""
    wave = plain_wav(blob)
    if wave is not None:
        return wave
    with tempfile.NamedTemporaryFile() as source:
        source.write(blob)
        source.flush()
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", source.name, "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"],
            capture_output=True,
            check=True,
            timeout=120,
        ).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def chunks(wave):
    """Cut long audio at the quietest 100 ms found between CHUNK_MIN_S and CHUNK_MAX_S."""
    step = RATE // 10
    while len(wave) > CHUNK_MAX_S * RATE:
        start, stop = CHUNK_MIN_S * RATE, CHUNK_MAX_S * RATE
        energy = [float(np.square(wave[i : i + step]).mean()) for i in range(start, stop, step)]
        cut = start + int(np.argmin(energy)) * step + step // 2
        yield wave[:cut]
        wave = wave[cut:]
    yield wave


def silent(wave):
    step = RATE // 10
    return max(float(np.sqrt(np.square(wave[i : i + step]).mean())) for i in range(0, len(wave), step)) < SILENCE_RMS


def transcribe(wave, language):
    options = {}
    decoder = loaded in LANGUAGES
    if decoder:
        options = {"language": language if language in LANGUAGES[loaded] else LANGUAGE, "pnc": True}
    parts = [
        model.recognize(part, sample_rate=RATE, **options).replace("<unk>", "")
        for part in chunks(wave)
        if len(part) >= RATE // 4 and not (decoder and silent(part))
    ]
    return " ".join(p.strip() for p in parts if p.strip())


def ffmpeg_pcm(pcm, arguments):
    """Raw 16-bit mono audio at the synthesis rate through ffmpeg."""
    source = ["-f", "s16le", "-ar", str(SPEECH_RATE), "-ac", "1", "-i", "pipe:0"]
    return subprocess.run(
        ["ffmpeg", "-v", "error", *source, *arguments, "pipe:1"],
        input=pcm,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout


def reading_language(model, voice, text):
    """The one the request names by its model or voice, else the one of the text, as OpenAI voices do. French where
    the image has no voice for it."""
    for code, (_, model_id, name) in SPEECH.items():
        if model == model_id or voice == name:
            return code
    code = language(text)
    return code if code in SPEECH else "fr"


def pcm16(audio):
    return (audio.clamp(-1, 1).numpy() * 32767).astype(np.int16).tobytes()


def tempo(speed):
    # atempo goes no lower than 0.5: two steps reach the 0.25 of the API.
    return ["-af", f"atempo={speed}" if speed >= 0.5 else f"atempo=0.5,atempo={speed * 2}"]


def synthesize(code, text, kind, speed):
    """Text to (seconds of audio, file in the asked format)."""
    tts, state = readers[code]
    audio = tts.generate_audio(state, spoken(text) if code == "fr" else text)
    pcm = pcm16(audio)
    if speed != 1:
        pcm = ffmpeg_pcm(pcm, [*tempo(speed), "-f", "s16le"])
    seconds = len(pcm) / 2 / SPEECH_RATE
    if kind == "pcm":
        return seconds, pcm
    if kind == "wav":
        target = io.BytesIO()
        with wavefile.open(target, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(SPEECH_RATE)
            out.writeframes(pcm)
        return seconds, target.getvalue()
    return seconds, ffmpeg_pcm(pcm, FORMATS[kind][0])


def frames(code, text, stop, took):
    """16-bit sound as the model makes it. A thread of its own holds the lock, so that a slow client does not keep the
    voice from the others."""
    made = queue.SimpleQueue()

    def make():
        asked = time.monotonic()
        size = 0
        try:
            with speaking:
                began = time.monotonic()
                took["queue"] = began - asked
                tts, state = readers[code]
                # Once stopped, the loop still runs to its end: leaving it would free the lock while the model works.
                try:
                    for audio in tts.generate_audio_stream(state, spoken(text) if code == "fr" else text, stop=stop):
                        took.setdefault("first", time.monotonic() - began)
                        size += audio.shape[0]
                        made.put(pcm16(audio))
                except Exception:
                    stop.set()  # before the lock goes to the next reading
                    raise
                spent = time.monotonic() - began
            if not size and not stop.is_set():
                raise RuntimeError("no sound")
            print(
                f"streamed language={code} chars={len(text)} audio_s={size / SPEECH_RATE:.1f} "
                f"queue_s={took['queue']:.2f} first_s={took.get('first', 0):.2f} proc_s={spent:.2f} stopped={stop.is_set()}",
                flush=True,
            )
            made.put(None)
        except Exception as error:  # the message may quote the text: only its type is printed
            stop.set()
            print(f"synthesis failed: {type(error).__name__}", flush=True)
            made.put(error)

    threading.Thread(target=make, daemon=True).start()
    while (item := made.get()) is not None:
        if isinstance(item, Exception):
            raise item
        yield item


def encoded(pcm, arguments):
    """Sound through ffmpeg while it is made. Raises at the end if the sound or the encoder failed."""
    source = ["-probesize", "32", "-analyzeduration", "0", "-f", "s16le", "-ar", str(SPEECH_RATE), "-ac", "1", "-i", "pipe:0"]
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", *source, *arguments, "-flush_packets", "1", "pipe:1"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    failures = []

    def feed():
        try:
            with encoder.stdin:
                for data in pcm:
                    encoder.stdin.write(data)
                    encoder.stdin.flush()
        except Exception as error:
            failures.append(error)

    try:
        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        # poll, unlike select, takes any descriptor number.
        ready = select.poll()
        ready.register(encoder.stdout, select.POLLIN)
        while True:
            if not ready.poll(60_000):
                raise TimeoutError
            data = os.read(encoder.stdout.fileno(), 65536)
            if not data:
                break
            yield data
        feeder.join(60)
        if failures:
            raise failures[0]
        if encoder.wait(60):
            raise subprocess.CalledProcessError(encoder.returncode, "ffmpeg")
    finally:
        encoder.kill()
        encoder.wait()
        encoder.stdout.close()


def timing(**seconds):
    return ", ".join(f"{name};dur={value * 1000:.1f}" for name, value in seconds.items())


def form_fields(content_type, body):
    """multipart/form-data to {field name: bytes}."""
    message = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
    if not message.is_multipart():
        return {}
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
        for part in message.iter_parts()
    }


class Handler(BaseHTTPRequestHandler):
    timeout = 60  # a silent or trickling client does not keep its thread forever
    disable_nagle_algorithm = True  # small pieces of sound leave at once

    def cors(self):
        # Dictation apps call from their own window; the Bearer key is the only credential, never a cookie.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "Server-Timing")

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def reply(self, status, body, kind="application/json", took=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind if kind.startswith("audio/") else f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if took:
            self.send_header("Server-Timing", timing(**took))
        self.cors()
        self.end_headers()
        self.wfile.write(body)

    def fail(self, status, message):
        self.reply(status, {"error": {"message": message}})

    def authorized(self):
        given = self.headers.get("Authorization", "").encode("latin-1")
        return hmac.compare_digest(given, b"Bearer " + API_KEY.encode())

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "":
            self.reply(200, PAGE, "text/html")
        elif path == "/healthz":
            self.reply(200, {"status": "ok"})
        elif path not in ("/v1/models", "/models"):
            self.fail(404, "not found")
        elif not self.authorized():
            self.fail(401, "invalid API key")
        else:
            models = [(model_id, owner) for _, _, model_id, owner in ENGINES.values()]
            models += [(model_id, "kyutai") for _, model_id, _ in SPEECH.values()]
            data = [{"id": model_id, "object": "model", "owned_by": owner} for model_id, owner in models]
            self.reply(200, {"object": "list", "data": data})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/").removeprefix("/v1")
        if path == "/audio/transcriptions":
            handle, limit, too_large = self.transcription, MAX_BYTES, "empty or larger than 50 MB"
        elif path == "/audio/speech":
            handle, limit, too_large = self.speech, MAX_SPEECH_BYTES, "empty or larger than 100 kB"
        else:
            return self.fail(404, "not found")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= limit:
            return self.fail(413, too_large)
        if not self.authorized():
            # Discard the body without keeping it, or the client sees a broken pipe instead of the error.
            while length > 0 and (read := len(self.rfile.read(min(length, 65536)))):
                length -= read
            return self.fail(401, "invalid API key")
        handle(self.rfile.read(length))

    def transcription(self, body):
        fields = form_fields(self.headers.get("Content-Type", ""), body)
        if not fields.get("file"):
            return self.fail(400, "multipart field 'file' is missing")
        received = time.monotonic()
        try:
            wave = decode(fields["file"])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return self.fail(400, "unreadable audio")
        asked = (fields.get("model") or b"").decode("latin-1").strip()
        decoded = time.monotonic()
        with busy:
            began = time.monotonic()
            use(TRANSCRIPTION_MODELS.get(asked, DEFAULT_ENGINE))
            engine = loaded
            text = transcribe(wave, (fields.get("language") or b"").decode("latin-1").strip().lower())
            spent = time.monotonic() - began
        seconds = len(wave) / RATE
        took = {"decode": decoded - received, "queue": began - decoded, "model": spent}
        print(
            f"transcribed engine={engine} audio_s={seconds:.1f} decode_s={took['decode']:.3f} "
            f"queue_s={took['queue']:.2f} proc_s={spent:.2f}",
            flush=True,
        )
        if fields.get("response_format") == b"text":
            return self.reply(200, text.encode(), "text/plain", took)
        self.reply(200, {"text": text, "audio_s": round(seconds, 1), "proc_s": round(spent, 2)}, took=took)

    def speech(self, body):
        # Any "model" and "voice" are accepted: an unknown one (tts-1, alloy) leaves the choice to the text.
        try:
            fields = json.loads(body)
            text = fields["input"].strip()
            kind = fields.get("response_format") or "mp3"
            content_type = FORMATS[kind][1]
            speed = float(fields.get("speed") or 1)
            model_name, voice_name = fields.get("model"), fields.get("voice")
            stream_format = fields.get("stream_format")
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.fail(400, "expected JSON with 'input', a known 'response_format' and a numeric 'speed'")
        if not text or not 0.25 <= speed <= 4:
            return self.fail(400, "'input' is empty or 'speed' is outside 0.25 to 4")
        if len(text) > MAX_INPUT_CHARS:
            return self.fail(413, f"'input' is longer than {MAX_INPUT_CHARS} characters")
        # Any other value gets the whole file, as before the field was read.
        # So does one that finds every stream taken.
        if stream_format == "audio" and streams.acquire(blocking=False):
            try:
                return self.stream(reading_language(model_name, voice_name, text), text, kind, speed)
            finally:
                streams.release()
        asked = time.monotonic()
        audio = None
        try:
            with speaking:
                began = time.monotonic()
                code = reading_language(model_name, voice_name, text)
                seconds, audio = synthesize(code, text, kind, speed)
                spent = time.monotonic() - began
        except Exception as error:  # the message may quote the text: only its type is printed
            print(f"synthesis failed: {type(error).__name__}", flush=True)
        # Answered outside the handler: a failing write would print the error above, message included, with its own.
        if audio is None:
            return self.fail(500, "synthesis failed")
        waited = began - asked
        print(
            f"synthesized language={code} chars={len(text)} audio_s={seconds:.1f} queue_s={waited:.2f} proc_s={spent:.2f}",
            flush=True,
        )
        self.reply(200, audio, content_type, {"queue": waited, "model": spent})

    def stream(self, code, text, kind, speed):
        stop, took = threading.Event(), {}
        pcm = frames(code, text, stop, took)
        first = None
        try:
            first = next(pcm)  # until there is sound, a failure can still be a plain error
        except Exception:  # its type is already printed
            pass
        if first is None:
            return self.fail(500, "synthesis failed")
        deadline = time.monotonic() + STREAM_MAX_S  # waiting for the voice is not the client's doing
        waits = timing(queue=took["queue"], first=took["first"])
        pcm = itertools.chain([first], pcm)
        arguments = tempo(speed) if speed != 1 else []
        if FORMATS[kind][0]:
            arguments += STREAMED.get(kind, []) + FORMATS[kind][0]
        elif arguments:
            arguments += ["-f", "s16le"]
        sound = encoded(pcm, arguments) if arguments else (data for data in pcm)
        # A missing last chunk tells the client that the sound was cut; HTTP/1.0 has no such sign.
        chunked = self.request_version == "HTTP/1.1"
        try:
            if chunked:
                self.protocol_version = "HTTP/1.1"  # of this answer only: the connection still closes after it
            self.send_response(200)
            self.send_header("Content-Type", FORMATS[kind][1])
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Server-Timing", waits)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.cors()
            self.end_headers()
            header = [wav_header(SPEECH_RATE, 0xFFFFFFFF, 0xFFFFFFFF)] if kind == "wav" else []
            for data in filter(None, itertools.chain(header, sound)):
                if time.monotonic() > deadline:
                    raise TimeoutError
                self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data) if chunked else data)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        except Exception as error:  # the client left, or the sound failed: too late for a status
            print(f"stream cut: {type(error).__name__}", flush=True)
        finally:
            stop.set()
            sound.close()

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # The default prints the whole traceback, and a library message may quote the text.
        print(f"request failed: {sys.exc_info()[0].__name__}", flush=True)


print(f"{loaded} and {', '.join(m for _, m, _ in SPEECH.values())} ready on :{PORT}, threads={THREADS}+{TTS_THREADS}", flush=True)
Server(("0.0.0.0", PORT), Handler).serve_forever()
