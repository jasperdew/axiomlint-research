"""Model identifiers and immutable weight hashes for the crossover study."""

import hashlib
import pathlib
import subprocess
import sys

from followup.download import MODELS as PRIOR

P = pathlib.Path(__file__).parent
CACHE = pathlib.Path(".venv/weights")
MODELS = {
    "llama": PRIOR["llama"],
    "gemma": PRIOR["gemma"],
    "little": (
        "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "08231374eeacb049a0eade7922910865b8fce912",
    ),
    "q05": PRIOR["model"],
    "q15": (
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "2e1fd397ee46e1388853d2af2c993145b0f1098a",
    ),
}
SHA = {
    "llama": "d75e1ee0ea653cc5b76191ec934c7c0d568e94d4e47846619f1f4bc715b7b265",
    "gemma": "229f1dfe07d60d4af01e7b2e356b3d33f00c2c1c1b02394d7b3a70e6700405de",
    "little": "35e396644bca888eec399f9c0f843ec7fa78b8f8c5e06841661be62b4edf96dd",
    "q05": "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44",
    "q15": "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8",
}


def fetch(key):
    repo, rev = MODELS[key]
    folder = CACHE / key
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "tokenizer.json", "model.safetensors"]:
        path = folder / name
        if not path.exists():
            part = path.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "--retry-all-errors",
                    "-o",
                    str(part),
                    f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                ],
                check=True,
            )
            part.rename(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if name == "model.safetensors" and digest != SHA[key]:
            raise ValueError(f"{key} weight mismatch")
        print(digest, " " + str(path), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:] or MODELS:
        fetch(key)
