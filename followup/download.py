"""Fetch only model data, never custom code. Use the original checksums for the pilot."""

from pathlib import Path
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor

MODELS = {
    "model": (
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "ea3f2471cf1b1f0db85067f1ef93848e38e88c25",
    ),
    "smol": (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "a10cc1512eabd3dde888204e902eca88bddb4951",
    ),
    "llama": (
        "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "7f0dc925e0d0afb0322d96f9255cfddf2ba5636e",
    ),
    "gemma": (
        "mlx-community/gemma-3-1b-it-4bit",
        "2d44e83dc9e80843d22fb941d3d699a0b1351aa6",
    ),
}


def fetch(key):
    repo, rev = MODELS[key]
    folder = Path(".venv") / "weights" / key
    folder.mkdir(parents=True, exist_ok=True)
    names = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]
    if key in ["llama", "gemma"]:
        names += ["special_tokens_map.json", "model.safetensors.index.json"]
    for name in names:
        dest = folder / name
        if not dest.exists():
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "-o",
                    str(dest) + ".part",
                    f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                ],
                check=True,
            )
            Path(str(dest) + ".part").rename(dest)
        with dest.open("rb") as f:
            print(
                hashlib.file_digest(f, "sha256").hexdigest(),
                " ",
                dest,
                sep="",
                flush=True,
            )


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, MODELS))
