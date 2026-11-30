# Results

Hardware: NVIDIA L4 (driver 620.70.06), onnxruntime-genai 0.20.0, onnxruntime-gpu 1.32.0, Python 3.12.10. Batch 1, greedy, 128 output tokens, median of 5 runs after 1 warmup. Peak GPU memory is device-wide (includes the ORT memory arena). Perplexity: WikiText-2 test, 8,184 predicted tokens in 1,024-token windows; not comparable across Phi-3 and Phi-4 (different tokenizers).

| Variant | Size on disk | Peak GPU mem | TTFT @128 in | TTFT @1024 in | TPOT @128 | TPOT @1024 | Decode tok/s @128 | Decode tok/s @1024 | WikiText-2 PPL |
|---|---|---|---|---|---|---|---|---|---|
| phi3-mini fp16 | 7.65 GB | 10.34 GB | 36.6 ms | 180.3 ms | 34.42 ms | 36.19 ms | 29.1 | 27.6 | 7.537 |
| phi3-mini int4 RTN (block 32) | 2.29 GB | 4.97 GB | 58.4 ms | 195.4 ms | 10.4 ms | 12.13 ms | 96.1 | 82.4 | 9.295 |
| phi3-mini int4 AWQ (block 128) (DirectML build on CUDA EP: invalid output) | 2.14 GB | 4.98 GB | 69.3 ms | 230.8 ms | 10.53 ms | 12.41 ms | 94.9 | 80.6 | 29836.441 |
| phi4-mini int4 RTN (block 32) | 3.44 GB | 6.85 GB | 59.4 ms | 210.2 ms | 10.94 ms | 11.72 ms | 91.4 | 85.3 | 20.53 |

## Phi-3-mini: FP16 vs INT4 RTN

- Size on disk: 7.65 GB -> 2.29 GB (3.3x smaller).
- Peak GPU memory: 10.34 GB -> 4.97 GB.
- Decode throughput @128 input: 29.1 -> 96.1 tok/s (3.3x); @1024: 27.6 -> 82.4 tok/s (3.0x).
- TTFT @128: 36.6 -> 58.4 ms (prefill is compute-bound; INT4 dequantization adds work).
- WikiText-2 perplexity: 7.537 -> 9.295 (+23.3%).

## Notes

- AWQ: the only AWQ build in the repo is DirectML (`directml-int4-awq-block-128`). It loads and runs on the CUDA execution provider with similar speed, but its outputs are wrong (perplexity ~29,836), so it is excluded from comparisons. A CUDA-native AWQ build would be needed.
- Phi-4-mini: only an INT4 GPU build is published (no FP16). Its `genai_config.json` lists no provider, so ORT GenAI falls back to CPU; the CUDA provider is set explicitly here.
- Speculative decoding: not measured. onnxruntime-genai 0.20 has no draft-model speculative decoding in its Python API.
