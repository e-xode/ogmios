"""Build-time download of the int8 Parakeet model, pinned to one revision."""
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
    revision="14bad591109f9512ad41f964d38c55b3c5d4a67e",
    local_dir="/app/model",
    allow_patterns=[
        "config.json",
        "vocab.txt",
        "nemo128.onnx",
        "encoder-model.int8.onnx",
        "decoder_joint-model.int8.onnx",
    ],
)
