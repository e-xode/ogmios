"""Run inside a started container: reads French and English sentences aloud, then has every dictation model of the
image write them back. Without the English voice, the French one reads the English sentence."""
import json
import os
import urllib.error
import urllib.request
import uuid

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
assert "canary-1b-v2" in dictation and "pocket-tts-french" in models, models

spoken = {
    language: call("audio/speech", json.dumps({"input": text}).encode(), {**KEY, "Content-Type": "application/json"})
    for language, (text, _) in SENTENCES.items()
}
for model in dictation:
    for language, (_, expected) in SENTENCES.items():
        heard = transcribe(spoken[language], model, language)
        print(f"{model} {language}: {heard}")
        assert all(word in heard.lower() for word in expected), f"{model} did not write back {expected}"
print("ok")
