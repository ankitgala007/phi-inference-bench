# phi-inference-bench

Inference benchmark of Phi-3-mini and Phi-4-mini on ONNX Runtime GenAI (CUDA): FP16 vs INT4 quantization, measuring time to first token (TTFT), time per output token (TPOT), decode throughput, peak GPU memory, model size on disk and WikiText-2 perplexity.

Results: [results/results.md](results/results.md) (raw data in `results/raw.json`).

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
