"""Record complete greedy text, including capped responses, without scoring."""

import json
import sys
import time

import torch

from attribution.panel import write
from delegation.measure import CPU, Qwen, chat
from disclosure.tasks import ARMS, KEYS, P, generate, question


@torch.inference_mode()
def run(key):
    assert key in KEYS
    torch.manual_seed(108)
    engine = (CPU if key == "llama" else Qwen)(key)
    stops = [
        i
        for s in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>")
        if (i := engine.t.token_to_id(s)) is not None
    ]
    assert stops
    records = [
        dict(uid=r["uid"], arm=a, tokens=engine.encode(chat(key, question(r, a), "")))
        for r in generate()
        for a in ARMS
    ]
    order = sorted(range(len(records)), key=lambda i: len(records[i]["tokens"]))
    start = time.monotonic()
    size = 48 if key == "llama" else 96
    for b in range(0, len(order), size):
        rows = [records[i] for i in order[b : b + size]]
        lengths = [len(r["tokens"]) for r in rows]
        m = max(lengths)
        ids = torch.tensor(
            [[stops[0]] * (m - n) + r["tokens"] for r, n in zip(rows, lengths)]
        )
        mask = torch.tensor([[0] * (m - n) + [1] * n for n in lengths])

        def decode(ids, mask, m=m):
            return engine.model.generate(
                input_ids=ids,
                attention_mask=mask,
                pad_token_id=stops[0],
                eos_token_id=stops,
                max_new_tokens=48,
                do_sample=False,
                use_cache=True,
                **(
                    {"cache_implementation": "static", "disable_compile": True}
                    if key == "llama"
                    else {}
                ),
            )[:, m:].tolist()

        samples = decode(ids, mask)
        if b == 0:
            repeat = sum(x != y for x, y in zip(samples, decode(ids, mask)))
        for r, v, n in zip(rows, samples, lengths):
            end = next((i for i, t in enumerate(v) if t in stops), len(v))
            del r["tokens"]
            r.update(
                input_tokens=n,
                output_tokens=end,
                capped=int(end == 48),
                text=engine.t.decode(v[:end], skip_special_tokens=False),
                ids=" ".join(map(str, v[:end])),
            )
        write(P.parent / ".venv" / f"{key}_disclosure_{b}.csv", rows)
        if b % size == 0:
            print(b, len(records), round(time.monotonic() - start, 1), flush=True)
    write(P / (key + ".csv"), records)
    (P / (key + ".json")).write_text(
        json.dumps(
            dict(
                model=key,
                threads=torch.get_num_threads(),
                batch=size,
                cache="static" if key == "llama" else "default",
                first_batch_repeat_differences=repeat,
                stop_ids=stops,
                seconds=round(time.monotonic() - start, 2),
                prompts=len(records),
                input_tokens=sum(r["input_tokens"] for r in records),
                output_tokens=sum(r["output_tokens"] for r in records),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1])
