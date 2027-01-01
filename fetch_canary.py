"""Build-time download of the int8 Canary 1B v2 model (CC-BY-4.0), pinned to one revision."""
import json
from pathlib import Path

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="istupakov/canary-1b-v2-onnx",
    revision="0398abf37d0cdcd77e9cefcbfe5f5f5e946bf68c",
    local_dir="/app/model-canary",
    allow_patterns=["config.json", "vocab.txt", "encoder-model.int8.onnx", "decoder-model.int8.onnx"],
)

# Same guard as Cohere: a decoder that finds no end of sentence stops at 300 tokens, well above 30 s of speech.
config = Path("/app/model-canary/config.json")
config.write_text(json.dumps(json.loads(config.read_text()) | {"max_sequence_length": 300}))
