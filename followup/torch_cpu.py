"""Prespecified Linux CPU fallback for the two pinned MLX affine checkpoints."""

import csv
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
)

from followup.collect import CACHE, HERE, write
from followup.score import boundary, prompt
from followup.transfer_score import run


def unpack(w, scale, bias):
    assert w.dtype == torch.uint32 and scale.shape == bias.shape
    assert w.shape == (len(scale), scale.shape[1] * 8)
    out = torch.empty((len(w), w.shape[1] * 8), dtype=torch.bfloat16)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    for i in range(0, len(w), 1024):
        s = slice(i, i + 1024)
        q = ((w[s].view(torch.int32).unsqueeze(-1) >> shifts) & 15).reshape(
            len(w[s]), -1, 64
        )
        out[s] = (
            q.float() * scale[s, :, None].float() + bias[s, :, None].float()
        ).flatten(1)
    return out


class CPU:
    def __init__(self, key):
        folder = Path(".venv/weights") / key
        self.t = Tokenizer.from_file(str(folder / "tokenizer.json"))
        cfg = json.loads((folder / "config.json").read_text())
        for field in ("quantization", "quantization_config"):
            assert cfg.pop(field) == {"bits": 4, "group_size": 64}
        src = load_file(folder / "model.safetensors")
        cfg["tie_word_embeddings"] = "lm_head.weight" not in src
        config, model = {
            "llama": (LlamaConfig, LlamaForCausalLM),
            "little": (LlamaConfig, LlamaForCausalLM),
            "gemma": (Gemma3TextConfig, Gemma3ForCausalLM),
        }[key]
        with torch.device("meta"):
            self.model = model(config(**cfg))
        params = {}
        for name, value in src.items():
            if not name.endswith(".weight"):
                assert name.endswith((".scales", ".biases"))
                continue
            prefix = name[:-6]
            if prefix + "scales" in src:
                params[name] = unpack(
                    value, src[prefix + "scales"], src[prefix + "biases"]
                )
            else:
                params[name] = value.bfloat16()
        if cfg["tie_word_embeddings"]:
            params["lm_head.weight"] = params["model.embed_tokens.weight"]
        self.model.load_state_dict(params, strict=True, assign=True)
        self.model.eval()
        # Transformers initializes rotary buffers on the current device. Meta buffers
        # are not persistent in state_dict, so reconstruct these on the CPU.
        for mod in self.model.modules():
            if hasattr(mod, "inv_freq") and mod.inv_freq.is_meta:
                mod.inv_freq, mod.attention_scaling = mod.rope_init_fn(
                    mod.config, device=torch.device("cpu")
                )
                mod.original_inv_freq = mod.inv_freq
        if key == "gemma":
            # Gemma3TextScaledWordEmbedding keeps this scalar outside state_dict.
            self.model.model.embed_tokens.embed_scale = torch.tensor(
                cfg["hidden_size"] ** 0.5
            )
        assert all(not x.is_meta for x in self.model.buffers())

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    @torch.inference_mode()
    def batch(self, texts):
        seq, choices = zip(*(boundary(self.encode, t) for t in texts))
        lengths = list(map(len, seq))
        ids = torch.tensor([v + [0] * (max(lengths) - len(v)) for v in seq])
        h = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[
            torch.arange(len(seq)), torch.tensor(lengths) - 1
        ]
        if getattr(self, "check_head", False):
            # Two float32 dot products avoid rounding two large logits before subtraction.
            head = self.model.lm_head.weight[torch.tensor(choices)].float()
            direct = (head * h[:, None, :].float()).sum(-1)
            self.direct = (direct[:, 0] - direct[:, 1]).tolist()
        z = self.model.lm_head(h)
        pair = z.gather(1, torch.tensor(choices)).float()
        score = pair[:, 0] - pair[:, 1]
        assert torch.isfinite(score).all()
        return score.tolist(), lengths, choices, str(z.dtype)


def bridge(key, engine, split):
    with (CACHE / (split + ".csv")).open() as stream:
        d = list(csv.DictReader(stream))
    out = [{"fingerprint": r["fingerprint"]} for r in d]
    for mode in ["base", "opposite"]:
        texts = [
            prompt(
                key,
                r["spec"],
                r["call"] if mode == "base" else "(not " + r["call"] + ")",
                "base",
            )
            for r in d
        ]
        order = sorted(range(len(d)), key=lambda i: len(texts[i]))
        for off in range(0, len(d), 8):
            idx = order[off : off + 8]
            values, lens, _, _ = engine.batch([texts[i] for i in idx])
            for i, v, n in zip(idx, values, lens):
                out[i][mode] = v
                out[i][mode + "_tokens"] = n
        print(split, mode, len(d), flush=True)
    write(HERE / f"bridge_{split}_{key}.csv", out)


if __name__ == "__main__":
    key = sys.argv[1]
    start = time.monotonic()
    e = CPU(key)
    print(
        "loaded",
        key,
        torch.__version__,
        torch.get_num_threads(),
        time.monotonic() - start,
        flush=True,
    )
    run(key, e)
    for split in ("dev", "validation"):
        bridge(key, e, split)
    print("elapsed", time.monotonic() - start)
