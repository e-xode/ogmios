"""Run inside a started container: reads French and English sentences aloud, then has every dictation model of the
image write them back. Without the English voice, the French one reads the English sentence; run with ENGLISH=1 against
an image built with it."""
import http.client
import io
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave

BASE = f"http://127.0.0.1:{os.environ.get('PORT', '3014')}/v1/"
KEY = {"Authorization": "Bearer " + os.environ["API_KEY"]}
SENTENCES = {
    "fr": ("Le train part demain matin de la gare centrale.", ("train", "gare")),
    "en": ("The weather is nice today and the train leaves at noon.", ("weather", "train")),
}


def call(path, data=None, headers=KEY):
    return urllib.request.urlopen(urllib.request.Request(BASE + path, data, headers), timeout=600).read()


def transcribe(audio, model, language):
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in (("model", model), ("language", language))
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.mp3"\r\n\r\n'.encode()
        + audio
        + f"\r\n--{boundary}--\r\n".encode()
    )
    headers = {**KEY, "Content-Type": "multipart/form-data; boundary=" + boundary}
    return json.loads(call("audio/transcriptions", b"".join(parts), headers))["text"]


try:
    call("models", headers={"Authorization": "Bearer wrong"})
    raise SystemExit("a wrong key was accepted")
except urllib.error.HTTPError as error:
    assert error.code == 401, error.code

models = [m["id"] for m in json.loads(call("models"))["data"]]
dictation = [m for m in models if not m.startswith("pocket-tts")]
voices = ["pocket-tts-french"] + (["pocket-tts-english"] if os.environ.get("ENGLISH") == "1" else [])
assert "canary-1b-v2" in dictation and models == dictation + voices, models



def read_aloud(text, **fields):
    return call("audio/speech", json.dumps({"input": text, **fields}).encode(), {**KEY, "Content-Type": "application/json"})


# A client that still names the English voice is served, whether the image has it or not.
assert read_aloud("The build is done.", model="pocket-tts-english", voice="alba")


def send_speech(text, version=11, **fields):
    """The connection of a speech request whose answer is not asked for yet."""
    link = http.client.HTTPConnection("127.0.0.1", int(os.environ.get("PORT", "3014")), timeout=600)
    link._http_vsn, link._http_vsn_str = version, f"HTTP/1.{version - 10}"
    headers = {**KEY, "Content-Type": "application/json"}
    link.request("POST", "/v1/audio/speech", json.dumps({"input": text, **fields}), headers)
    return link


def open_speech(text, version=11, **fields):
    """(link, answer) of a speech request, its body left unread."""
    link = send_speech(text, version, **fields)
    return link, link.getresponse()


def durations(headers):
    return {name: float(ms) for name, ms in re.findall(r"(\w+);dur=([\d.]+)", headers["Server-Timing"])}


FRENCH = SENTENCES["fr"][0]
# Without stream_format, or with a value that is not offered, the answer is the whole file.
for fields in ({}, {"stream_format": "sse"}):
    link, whole = open_speech(FRENCH, **fields)
    assert len(whole.read()) == int(whole.headers["Content-Length"]) and not whole.headers["Transfer-Encoding"], fields
    assert whole.version == 10 and set(durations(whole.headers)) == {"queue", "model"}
    assert whole.headers["Access-Control-Expose-Headers"] == "Server-Timing"

MAGIC = {"wav": b"RIFF", "opus": b"OggS", "flac": b"fLaC"}
for fields in [{"response_format": kind} for kind in ("mp3", "opus", "aac", "flac", "wav", "pcm")] + [
    {"response_format": "pcm", "speed": 0.25},
    {"response_format": "mp3", "speed": 2},
]:
    link, answer = open_speech(FRENCH, stream_format="audio", **fields)
    sound = answer.read()  # raises IncompleteRead without the last chunk
    assert answer.status == 200 and answer.headers["Transfer-Encoding"] == "chunked", fields
    assert not answer.headers["Content-Length"] and answer.headers["X-Accel-Buffering"] == "no"
    assert set(durations(answer.headers)) == {"queue", "first"}
    assert len(sound) > 4000 and sound.startswith(MAGIC.get(fields["response_format"], b"")), fields

link, answer = open_speech(FRENCH, version=10, stream_format="audio", response_format="pcm")
assert not answer.headers["Transfer-Encoding"] and len(answer.read()) > 4000

began = time.monotonic()
link, answer = open_speech(" ".join([FRENCH] * 6), stream_format="audio", response_format="pcm")
answer.read(1)
first = time.monotonic() - began
answer.read()
assert first < (time.monotonic() - began) / 2, "the sound came all at once"

# A client that leaves frees the voice: read to its end, this text would keep it far longer.
link, answer = open_speech(" ".join([FRENCH] * 80), stream_format="audio", response_format="pcm")
answer.read(1)
answer.close()
link.close()
link, answer = open_speech(FRENCH)
answer.read()
assert durations(answer.headers)["queue"] < 5000, durations(answer.headers)

# Four streams at most: the next one gets the whole file, and the places come back.
held = [send_speech(" ".join([FRENCH] * 80), stream_format="audio", response_format="pcm") for _ in range(4)]
time.sleep(2)
fifth = send_speech(FRENCH, stream_format="audio")
time.sleep(2)
for link in held:
    link.close()
answer = fifth.getresponse()
assert answer.headers["Content-Length"] and answer.read(), answer.headers
for _ in range(30):
    link, answer = open_speech(FRENCH, stream_format="audio")
    answer.read()
    if answer.headers["Transfer-Encoding"] == "chunked":
        break
    time.sleep(1)
else:
    raise SystemExit("the streaming places were not given back")


def dictate(audio):
    """(status, text, durations) of a file sent to the default model."""
    body = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n' + audio + b"\r\n--b--\r\n"
    headers = {**KEY, "Content-Type": "multipart/form-data; boundary=b"}
    request = urllib.request.Request(BASE + "audio/transcriptions", body, headers)
    try:
        with urllib.request.urlopen(request, timeout=600) as answer:
            return answer.status, json.load(answer)["text"], durations(answer.headers)
    except urllib.error.HTTPError as error:
        return error.code, None, None


raw = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
    input=read_aloud(FRENCH),
    capture_output=True,
    check=True,
).stdout
target = io.BytesIO()
with wave.open(target, "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(16000)
    out.writeframes(raw)
plain = target.getvalue()
# The same samples behind one more header block go through ffmpeg.
tagged = plain[:4] + (len(plain) + 4).to_bytes(4, "little") + plain[8:36] + b"junk\x04\0\0\0\0\0\0\0" + plain[36:]
(status, text, fast), (_, same, slow) = dictate(plain), dictate(tagged)
assert status == 200 and text and text == same, (text, same)
assert set(fast) == {"decode", "queue", "model"} and fast["decode"] < slow["decode"], (fast, slow)
for broken in (plain[:30], plain[:44], plain[:-1], plain[:40] + b"\xff" * 4 + plain[44:], plain[:22] + b"\0\0" + plain[24:]):
    assert dictate(broken)[0] in (200, 400)
assert dictate(plain)[0] == 200

for model in dictation:
    for language, (text, expected) in SENTENCES.items():
        # Synthesis is not deterministic, and the French voice reading English is hard to understand: three tries.
        for _ in range(3):
            heard = transcribe(read_aloud(text), model, language)
            print(f"{model} {language}: {heard}")
            if all(word in heard.lower() for word in expected):
                break
        else:
            raise SystemExit(f"{model} did not write back {expected}")
print("ok")
