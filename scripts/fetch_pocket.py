"""Build-time download of Pocket TTS French with the voice "estelle" (CC-BY-4.0, Kyutai), and with ENGLISH=1 of
Pocket TTS English with the voice "alba" (CC-BY-4.0, Alba MacKenna), at the revisions the pinned package names.
Without a Hugging Face account the package takes the weights that cannot clone a voice."""
import hashlib
import os
from pathlib import Path

from pocket_tts import TTSModel

VOICES = {
    "french": ("estelle", "56366cfed6c25bfcd3bf4c61e66e06efaf52e78a5d06e1dcade1c588495bc699"),
    "english": ("alba", "4c56cbd171c63e8a26ea61f5d48b8a0cd8f3c51f4652c0ab9a19bfcced8c931d"),
}

if os.environ.get("ENGLISH") != "1":
    del VOICES["english"]

for config, (voice, sha256) in VOICES.items():
    TTSModel.load_model(language=config, quantize=True).get_state_for_audio_prompt(voice)
    weights = next(Path("/app/hf").rglob(f"languages/{config}/model.safetensors"))
    if hashlib.sha256(weights.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"unexpected {config} model weights")
