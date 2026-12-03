"""Load time, GPU memory, prefill and decode speed of one model with the bench loader (4bit nf4).
    python -m vlmbaseline.bench.llm_speed Qwen/Qwen3.5-4B --out speed.jsonl
"""
import argparse
import json
import time

import psutil
import torch

from vlmbaseline.bench.run import load

TEXT = "이 건물 3층에는 복도, 사무실, 엘리베이터 앞, 로비가 있고 각 구역에 문, 책상, 의자, 모니터, 안내판이 있습니다. "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--ctx", type=int, nargs="+", default=[1000, 4000])
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--out")
    a = ap.parse_args()
    t = time.perf_counter()
    proc, model = load(a.model, a.quant)
    torch.cuda.synchronize()
    r = dict(model=a.model, quant=a.quant, load_s=round(time.perf_counter() - t, 1),
             weights_mib=round(torch.cuda.memory_allocated() / 2**20))
    for n in a.ctx:
        ids = proc.tokenizer(TEXT * 400, return_tensors="pt").input_ids[:, :n].to("cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            model.generate(input_ids=ids, max_new_tokens=8, do_sample=False)  # warm-up
            torch.cuda.synchronize()
            t = time.perf_counter()
            model.generate(input_ids=ids, max_new_tokens=1, do_sample=False)
            torch.cuda.synchronize()
            pre = time.perf_counter() - t
            t = time.perf_counter()
            model.generate(input_ids=ids, max_new_tokens=a.new + 1, min_new_tokens=a.new + 1, do_sample=False)
            torch.cuda.synchronize()
            dec = time.perf_counter() - t - pre
        r[f"ctx{n}"] = dict(prefill_s=round(pre, 3), decode_tok_s=round(a.new / max(dec, 1e-6), 1),
                            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    r["rss_mib"] = round(psutil.Process().memory_info().rss / 2**20)
    print(json.dumps(r, ensure_ascii=False))
    if a.out:
        open(a.out, "a").write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
