"""Phi-3-mini / Phi-4-mini inference benchmark on ONNX Runtime GenAI (CUDA), run on Modal.

Measures, per model variant (batch 1, greedy): time to first token (TTFT), time per output
token (TPOT), decode tokens/s, peak GPU memory, model size on disk, and quality (perplexity on
WikiText-2 test when full-sequence logits are available, else greedy agreement with FP16).

    modal run bench.py            # download models (CPU), then benchmark (GPU)
"""
import json
import pathlib
import modal

GPU = "L4"
PHI3 = "microsoft/Phi-3-mini-4k-instruct-onnx"
PHI4 = "microsoft/Phi-4-mini-instruct-onnx"
REVISIONS = {PHI3: "5f5f794c1c23c9d5ee142af85df02a6cc52d6945", PHI4: "fc04c8f93df696602fd9f300a30d1bf2e3081347"}
VARIANTS = [
    ("phi3-mini fp16", PHI3, "cuda/cuda-fp16", None),
    ("phi3-mini int4 RTN (block 32)", PHI3, "cuda/cuda-int4-rtn-block-32", None),
    ("phi3-mini int4 AWQ (block 128)", PHI3, "directml/directml-int4-awq-block-128", "cuda"),
    ("phi4-mini int4 RTN (block 32)", PHI4, "gpu/gpu-int4-rtn-block-32", "cuda"),
]
INPUT_LENS = [128, 1024]
OUTPUT_LEN = 128
RUNS = 5
PPL_TOKENS = 8192
PPL_WINDOW = 1024

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("onnxruntime-gpu[cuda,cudnn]==1.32.0", "onnxruntime-genai-cuda==0.20.0",
                 "huggingface_hub", "datasets", "nvidia-ml-py", "numpy")
)
vol = modal.Volume.from_name("phi-bench-models", create_if_missing=True)
app = modal.App("phi-inference-bench", image=image)


@app.function(cpu=4, memory=8192, timeout=25 * 60, volumes={"/models": vol})
def download():
    from huggingface_hub import snapshot_download
    for _, repo, sub, _ in VARIANTS:
        snapshot_download(repo, revision=REVISIONS[repo], allow_patterns=[f"{sub}/*"], local_dir=f"/models/{repo}")
    vol.commit()


def _bench_variant(name, repo, sub, provider_override, text_ids_cache):
    import os, time, threading, numpy as np
    import onnxruntime, onnxruntime_genai as og, pynvml
    onnxruntime.preload_dlls()
    path = pathlib.Path(f"/models/{repo}/{sub}")
    size_gb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9
    cfg = og.Config(str(path))
    if provider_override:
        cfg.clear_providers(); cfg.append_provider(provider_override)
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    base_mem = pynvml.nvmlDeviceGetMemoryInfo(h).used
    peak = [base_mem]; stop = [False]
    def poll():
        while not stop[0]:
            peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(h).used); time.sleep(0.01)
    t = threading.Thread(target=poll, daemon=True); t.start()
    model = og.Model(cfg)
    tok = og.Tokenizer(model)
    ids = np.array(tok.encode(text_ids_cache["text"]), dtype=np.int32)
    res = {"variant": name, "repo": repo, "subfolder": sub, "size_on_disk_gb": round(size_gb, 2),
           "provider": provider_override or "as shipped", "lengths": {}}

    def run_once(prompt, n_out):
        p = og.GeneratorParams(model)
        p.set_search_options(do_sample=False, max_length=len(prompt) + n_out, min_length=len(prompt) + n_out)
        g = og.Generator(model, p)
        t0 = time.perf_counter(); g.append_tokens(prompt); g.generate_next_token(); t1 = time.perf_counter()
        n = 1
        while not g.is_done():
            g.generate_next_token(); n += 1
        t2 = time.perf_counter()
        out = g.get_sequence(0)[len(prompt):].tolist()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3 / max(n - 1, 1), out

    outputs = {}
    for L in INPUT_LENS:
        prompt = ids[:L]
        run_once(prompt, OUTPUT_LEN)  # warmup
        ttft, tpot = [], []
        for _ in range(RUNS):
            a, b, out = run_once(prompt, OUTPUT_LEN); ttft.append(a); tpot.append(b)
        outputs[L] = out
        m_tpot = float(np.median(tpot))
        res["lengths"][str(L)] = {"ttft_ms": round(float(np.median(ttft)), 1), "tpot_ms": round(m_tpot, 2),
                                  "decode_tok_s": round(1000.0 / m_tpot, 1), "runs": RUNS}

    # Quality: perplexity from full-window logits if exposed, else none (agreement computed by caller).
    ppl = None
    try:
        nll, count = 0.0, 0
        ppl_ids = text_ids_cache.get(("ppl", repo))
        if ppl_ids is None:
            ppl_ids = np.array(tok.encode(text_ids_cache["ppl_text"]), dtype=np.int32)[:PPL_TOKENS]
            text_ids_cache[("ppl", repo)] = ppl_ids
        for s in range(0, len(ppl_ids) - PPL_WINDOW + 1, PPL_WINDOW):
            w = ppl_ids[s:s + PPL_WINDOW]
            p = og.GeneratorParams(model); p.set_search_options(max_length=PPL_WINDOW + 1)
            g = og.Generator(model, p); g.append_tokens(w)
            logits = np.asarray(g.get_output("logits"), dtype=np.float32)
            if logits.ndim != 3 or logits.shape[1] != PPL_WINDOW:
                raise RuntimeError(f"logits shape {logits.shape}")
            lg = logits[0, :-1]; tgt = w[1:]
            lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
            nll += float((lse - lg[np.arange(len(tgt)), tgt]).sum()); count += len(tgt)
        ppl = round(float(np.exp(nll / count)), 3)
        res["ppl_tokens"] = count
    except Exception as e:  # noqa: BLE001
        res["ppl_error"] = repr(e)[:200]
    res["perplexity_wikitext2"] = ppl
    stop[0] = True; t.join()
    res["peak_gpu_mem_gb"] = round(peak[0] / 1e9, 2)
    res["peak_gpu_mem_above_idle_gb"] = round((peak[0] - base_mem) / 1e9, 2)
    return res, outputs


@app.function(gpu=GPU, timeout=25 * 60, volumes={"/models": vol})
def bench(variant_index: int):
    import onnxruntime_genai as og, pynvml, subprocess, platform
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ppl_text = "\n\n".join(t for t in ds["text"] if t.strip())[:200000]
    prompt_text = "\n\n".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"][:4000] if t.strip())
    cache = {"text": prompt_text, "ppl_text": ppl_text}
    name, repo, sub, prov = VARIANTS[variant_index]
    try:
        res, outputs = _bench_variant(name, repo, sub, prov, cache)
    except Exception as e:  # noqa: BLE001
        res, outputs = {"variant": name, "subfolder": sub, "error": repr(e)[:400]}, {}
    pynvml.nvmlInit()
    env = {"gpu": pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0)),
           "driver": pynvml.nvmlSystemGetDriverVersion(), "onnxruntime_genai": og.__version__,
           "python": platform.python_version()}
    return {"result": res, "outputs": {str(k): v for k, v in outputs.items()}, "env": env}


@app.local_entrypoint()
def main(skip_download: bool = False, only: str = ""):
    if not skip_download:
        download.remote()
    idxs = [int(x) for x in only.split(",")] if only else list(range(len(VARIANTS)))
    rows = list(bench.map(idxs))
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/raw.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(json.dumps(r["result"]))
    print(json.dumps(rows[0]["env"]))
