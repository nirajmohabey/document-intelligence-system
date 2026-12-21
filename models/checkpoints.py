"""Only the two reviewed model snapshots may reach the model loaders."""

from __future__ import annotations

import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

SUMMARIZER = "sshleifer/distilbart-cnn-12-6"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

# The upstream DistilBART default branch has no safetensors weights.
# Use its SFconvertbot conversion (PR 29) at the exact commit.
REVISIONS = {
    SUMMARIZER: "e9f0c28b06171c3fc52cd02cc8481cb7350fd32e",
    EMBEDDER: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}

# Include the module graph, tokenizer and pooling configuration. The approved
# modules.json contains only the built-in Transformer, Pooling and Normalize.
SHA256 = {
    SUMMARIZER: {
        "config.json": "028d72a28b90a369eff3f99ceb585fbd2ababf070e8577d72c315757a49b8917",
        "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
        "model.safetensors": "e2066e04a60fa631d651ffb27f8875f766f7782fcb9c8e9ef25cb0d164336b21",
        "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
        "vocab.json": "06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab",
    },
    EMBEDDER: {
        "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
        "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
        "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
        "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
        "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
        "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    },
}


def require_model(name: str, expected: str) -> None:
    if name != expected:
        raise ValueError(f"Only {expected} is approved for this model role.")


def checkpoint(name: str, expected: str) -> str:
    require_model(name, expected)
    files = SHA256[name]
    directory = Path(snapshot_download(
        repo_id=name, revision=REVISIONS[name], allow_patterns=list(files),
        cache_dir=Path(HF_HUB_CACHE) / "document-intelligence", token=False,
    ))
    # Reject extra files in a reused cache before any tokenizer or model is read.
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(files) or any(p.is_symlink() and p.is_dir() for p in directory.rglob("*")):
        raise ValueError(f"Unexpected or incomplete model snapshot for {name}")
    for filename, digest in files.items():
        with (directory / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Model verification failed for {name}/{filename}")
    return str(directory)
