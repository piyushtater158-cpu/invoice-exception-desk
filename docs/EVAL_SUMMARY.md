# Eval summary

Golden sweeps only: 14 readable invoices. Explain scores were graded by frozen `qwen3.5:4b` / `judge_v1`. p50 is extraction latency. Cost is not measured: no run logged tokens or a list price.

| model | provider | prompt | match | extract | explain | p50 s | cost/invoice |
|---|---|---|---:|---:|---:|---:|---|
| qwen3.5:0.8b | Ollama GPU | extraction_v1 | 11/14 | 0.97 | 0.79 | 2.48 | not measured |
| qwen3.5:2b | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.75 | 5.20 | not measured |
| phi4-mini | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.95 | 5.08 | not measured |
| qwen3.5:4b | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.95 | 6.25 | not measured |
| invoice 0.5B | Ollama GPU | extraction_v1 | 3/14 | 0.84 | 0.71 | 1.63 | not measured |
| NuExtract-2.0-2B | Ollama GPU | extraction_v1 | 1/14 | 0.43 | 0.32 | 2.32 | not measured |
| nuextract3 | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.95 | 8.21 | not measured |
| Coder 0.5B INT4 | OpenVINO NPU | extraction_v1 | 12/14 | 0.98 | 0.29 | 4.95 | not measured |
| TinyLlama 1.1B | OpenVINO NPU | extraction_v1 | 12/14 | 0.95 | 0.80 | 3.21 | not measured |
| Qwen2.5-1.5B INT4 | OpenVINO NPU | extraction_v1 | 14/14 | 1.00 | 0.80 | 6.96 | not measured |
| Phi-4-mini INT4 | OpenVINO NPU | extraction_v1 | 14/14 | 1.00 | 1.00 | 9.59 | not measured |
| qwen2.5:0.5b | Ollama GPU | extraction_v1 | 11/14 | 0.97 | 0.62 | 1.36 | not measured |
| qwen2.5-coder:0.5b | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.50 | 1.58 | not measured |
| qwen3:0.6b | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.70 | 1.43 | not measured |
| LFM2.5-1.2B INT4 | OpenVINO NPU | extraction_v1 | 14/14 | 1.00 | 0.75 | 4.34 | not measured |
| gemma3:1b | Ollama GPU | extraction_v1 | 10/14 | 0.95 | 0.92 | 2.99 | not measured |
| Coder-1.5B INT4 | OpenVINO NPU | extraction_v1 | 14/14 | 1.00 | 0.80 | 6.58 | not measured |
| qwen2.5:1.5b | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.85 | 2.73 | not measured |
| nuextract-tiny | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.75 | 2.27 | not measured |
| qwen3:1.7b | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.75 | 3.23 | not measured |
| Phi-3.5-mini INT4 | OpenVINO NPU | extraction_v1 | 14/14 | 0.86 | 0.95 | 10.17 | not measured |
| gpt-4o-mini | OpenRouter | extraction_v1 | 14/14 | 1.00 | 0.85 | 2.99 | not measured |
| phi4-mini | Ollama GPU | extraction_v1 | 14/14 | 1.00 | 0.95 | 4.91 | not measured |
| phi4-mini | Ollama GPU | extraction_v2 | 14/14 | 1.00 | 0.95 | 4.91 | not measured |
| Phi-4-mini INT4 | OpenVINO CPU | extraction_v2 | 14/14 | 1.00 | 1.00 | 4.98 | not measured |

- Best accuracy: `phi4-mini` on Arc GPU with `extraction_v2` — parse 100%, extract 1.00, match 14/14, explain 0.95, figures yes, hard extract 1.00 and match 6/6. `qwen3.5:4b` matched that hard slice on v1, but it also graded its own notes.
- Best cost: not measured for any model. No token counts or list prices were recorded, and no API key was available to re-run the hosted sweep.
- Best latency among golden passers: `qwen2.5:1.5b` on GPU, p50 2.73s. `gpt-4o-mini` was next among hosted/cloud at p50 2.99s.
- Production pick: OpenVINO Phi-4-mini INT4 on CPU. It is the live local path, passed golden 14/14 with explain 1.00 and p50 4.98s, and needs no hosted key. Its hard match was 5/6 after the date fix; GPU `phi4-mini` on v2 kept hard match 6/6.
- Not measured: tokens, cost per run, cost per invoice, most Dec 22 p95 values, `gpt-4o-mini` p95, Claude Haiku, and Gemini Flash. The 2026-12-28 v5 snapshot matched 14/14 with self-judged explain 0.90; that is not a frozen-judge sweep. Ingestion runs are a separate five-image score, not this table.
