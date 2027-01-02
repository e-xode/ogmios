"""Build-time download of the int8 Cohere Transcribe model, pinned to one revision."""
import json
from pathlib import Path

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="OpenVoiceOS-Model-Exports/cohere-transcribe-2b-onnx",
    revision="4864772d909c20afa8acab2248db01cecb1e47fe",
    local_dir="/app/model-cohere",
    allow_patterns=[
        "config.json",
        "vocab.txt",
        "encoder-model.int8.onnx",
        "encoder-model.int8.onnx.data",
        "decoder-model.int8.onnx",
    ],
)

# The decoder loops to this many tokens when it finds no end of sentence (measured on silence: 1024 tokens,
# 167 s). 300 is well above 30 s of speech, the longest part handed to the model.
config = Path("/app/model-cohere/config.json")
config.write_text(json.dumps(json.loads(config.read_text()) | {"max_sequence_length": 300}))
