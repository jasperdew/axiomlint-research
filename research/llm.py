"""Local forward passes only. No model-supplied code is run."""

import os, time
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


class Engine:
    def __init__(self, path):
        self.t = Tokenizer.from_file(path + "/tokenizer.json")
        self.m = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).eval()
        self.pad = self.t.token_to_id("<|endoftext|>")

    def chat(self, query, prefix="", system="You are a helpful assistant."):
        return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n{prefix}"

    @torch.inference_mode()
    def forward(self, prompts, choices, features=False):
        ids = [self.t.encode(p).ids for p in prompts]
        n = list(map(len, ids))
        c = [self.t.encode(x).ids for x in choices]
        assert all(len(x) == 1 for x in c)
        tokens = torch.tensor([x + [self.pad] * (max(n) - len(x)) for x in ids])
        out = self.m.model(
            input_ids=tokens, use_cache=False, output_hidden_states=features
        )

        def take(z):
            return z[range(len(n)), torch.tensor(n) - 1].float()

        h = take(out.last_hidden_state)
        s = h @ self.m.lm_head.weight[[x[0] for x in c]].float().T
        return s.numpy(), (
            [take(out.hidden_states[l]).numpy() for l in (8, 16, 24)]
            if features
            else []
        )
