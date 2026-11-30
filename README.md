# phi-inference-bench

A reproducible benchmark of quantized small-language-model inference on GPUs. It measures what quantization actually buys, under fixed prompts, greedy decoding and pinned software versions: time to first token (TTFT), time per output token (TPOT), decode throughput, peak GPU memory, model size on disk and WikiText-2 perplexity. It also checks that a quantized build produces valid output, not just fast output.

## Results so far (NVIDIA L4, ONNX Runtime GenAI 0.20)

| Phi-3-mini | FP16 | INT4 RTN | Change |
|---|---|---|---|
| Size on disk | 7.65 GB | 2.29 GB | 3.3x smaller |
| Peak GPU memory | 10.34 GB | 4.97 GB | about half |
| Decode tok/s (128 / 1,024-token prompt) | 29.1 / 27.6 | 96.1 / 82.4 | 3.3x / 3.0x |
| TTFT (128-token prompt) | 36.6 ms | 58.4 ms | slower |
| WikiText-2 perplexity | 7.54 | 9.30 | +23% |

The only published AWQ build of Phi-3-mini (a DirectML build) runs on the CUDA execution provider but produces invalid output (perplexity ~29,836). Full table and notes: [results/results.md](results/results.md); raw data: `results/raw.json`.

## Setup

- GPU: NVIDIA L4 (24 GB) on [Modal](https://modal.com), driver 620.70.06
- onnxruntime-genai-cuda 0.20.0, onnxruntime-gpu 1.32.0 (`[cuda,cudnn]` wheels), Python 3.12
- Models (pinned revisions):
  - `microsoft/Phi-3-mini-4k-instruct-onnx` @ `5f5f794c`: `cuda/cuda-fp16`, `cuda/cuda-int4-rtn-block-32`, `directml/directml-int4-awq-block-128`
  - `microsoft/Phi-4-mini-instruct-onnx` @ `fc04c8f9`: `gpu/gpu-int4-rtn-block-32`

## Method

- Batch 1, greedy decoding, 128 output tokens (EOS suppressed via `min_length`), prompts of exactly 128 and 1,024 tokens taken from WikiText-2 train.
- TTFT = `append_tokens` (prefill) + first `generate_next_token`; TPOT = remaining decode time / 127. Median of 5 runs after 1 warmup.
- Peak GPU memory: device-wide NVML polling at 10 ms during load and benchmark (includes the ONNX Runtime memory arena).
- Perplexity: WikiText-2 test, first 8,192 tokens in non-overlapping 1,024-token windows, from full-window logits (`get_output("logits")`). Tokenizers differ between Phi-3 and Phi-4, so their perplexities are not comparable.

## Run

```bash
pip install modal && modal setup
modal run bench.py                 # download models to a Modal volume, then benchmark all variants
modal run bench.py --skip-download --only 1   # one variant
```

## Roadmap

- Megakernel decode study: compare single-kernel decode (MegaBake, Mirage Persistent Kernel) against CUDA graphs plus fused kernels (vLLM, SGLang) on the same small models on Hopper GPUs, with per-phase timing to show where launch overhead, barriers and memory traffic go.
- More runtimes on the same models and settings: vLLM and SGLang next to ONNX Runtime GenAI.
- More models: Phi-4-mini (FP16 once published), Llama-3.2, Qwen3 and Gemma small models.
- More hardware and formats: L4, A100 and H100; FP16, INT8, FP8 and INT4 (AWQ, GPTQ, round-to-nearest), with correctness checks against FP16 references.
- Decoding techniques: speculative decoding and batch-size sweeps.
- Investigate the high Phi-4-mini INT4 perplexity (20.5) before drawing conclusions from it.

## License

MIT
