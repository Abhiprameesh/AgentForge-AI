# AgentForge AI — Benchmarking & Performance Evaluation (`benchmarks/`)

Isolated, reproducible benchmarking suite measuring **AgentForge AI** across 50 public/synthetic tasks (`15` career, `15` research, `10` resume, `10` interview) without polluting production vector memory, user profiles, or approval databases.

> **Strict Zero-Cost Local Policy:** Every live benchmark run uses only locally installed **Ollama** models (`gemma3:4b`, `mistral:latest`, `llama3:latest`) with `concurrency=1`. Benchmark code does not call Groq, Gemini, OpenAI, or Tavily and never falls back to a cloud provider. If Ollama is unavailable, the run fails; if a local judge is unavailable, judge metrics are reported unavailable while deterministic evaluation remains active.

### Evaluation and measurement interpretation

- `run_status=completed` means the workflow returned without an execution exception. It does not mean the task was completed successfully. Phase 5 completion status and deterministic checks are separate quality signals.
- Deterministic checks do not decide whether free-form explanation text is semantically correct using cue words. Semantic correctness remains an automated judge estimate and needs evidence; it is not verified ground truth.
- The independent judge must assess every dataset mandatory requirement and attach a verbatim quote from the response or supplied tool/RAG evidence for each `satisfied` rating. Invalid or unsupported assessments make judge evaluation unavailable for that case; they do not affect deterministic results.
- Router output, normalized selected specialist, final workflow response, and Phase 5 evaluation are persisted for case-level audit. Response content is redacted before persistence.
- Workflow latency spans one full LangGraph invocation, including internal retries and Phase 5 refinement. It is measured once and excludes the separate independent judge call. Recorded token counts are actual observed input/output usage metadata from workflow model calls; judge-call usage is separate and is not included unless the judge adapter reports it. Missing token or resource readings remain unavailable.
- Resource snapshots are best-effort. Process RSS and system available RAM use Windows APIs where supported; GPU utilization/memory use `nvidia-smi`. Ollama loaded-model, processor placement, and context data can be unavailable if the daemon does not expose them at snapshot time. Estimated model memory in the model catalog is not a live process measurement.
- Resource artifacts distinguish benchmark Python-process RSS, system available RAM sampled before/during/after each workflow, and Ollama model resident size/VRAM placement. A live local run performs a RAM preflight before constructing the runner model or starting a case. The default threshold uses the model catalog RAM estimate; configure `BENCHMARK_MIN_AVAILABLE_RAM_GB` or `--min-available-ram-gb` only after reviewing machine capacity. If available RAM cannot be measured, the live run stops safely. No process is unloaded or terminated.
- Dataset-authored expected tools are recorded separately from mandatory requirements and successful tool execution. A tool call affects tool-selection/execution metrics; it invalidates a mandatory item only when that item explicitly requires the tool or its output.
- Judge artifacts retain a redacted raw output, actual token metadata when present (including invalid-output cases), judge latency, and bounded verbatim evidence excerpts. Invalid judge payloads are marked unavailable and receive no score.
- The current three-case Gemma smoke is historical and immutable. Its `0/3` deterministic pass rate is explained by the then-current Phase 5 heuristics (tool-dependent requirements were unmet in the career and interview cases, while the research case was falsely rejected for lacking an explanation cue word). Its independent judge score of `1.0` was unsupported: the original judge schema had no requirement-level evidence validation. Do not compare that historical score directly to runs using the evidence-validated judge.

## Structure
- `datasets/` — Validated 50-case synthetic/public benchmark suite (`easy`, `medium`, `hard`).
- `model_config.py` — Local Ollama discovery (`/api/tags`, `/api/show`), disk size & estimated RAM/VRAM reporting, tool-calling capability checks, deterministic prompt versioning, and pricing provenance.
- `metrics.py` — Strict separation of Verified Objective Results, Automated Judge Estimates, and Human Review records (`avg`, `P50`, `P95`, tokens, latency, rate-limit vs agent-failure accounting).
- `evaluators.py` — Deterministic checks + Phase 5 evaluator reuse + tool-free local Ollama Independent Benchmark LLM-as-a-Judge (gracefully reporting `unavailable` when local judge is absent).
- `runner.py` — Sequential benchmark & ablation runner (`full`, `no_rag`, `no_eval_refinement`, `no_memory`) writing immutable `results.jsonl`, `summary.json`, `summary.csv`, `cases.csv`, and appending `history.jsonl`.
- `report_generator.py` — Generates 13-section `report.md` and Pillow PNG charts strictly from recorded outputs.

## Usage

Check installed local Ollama models first:
```bash
ollama list
```

Run a zero-cost **3-case local smoke test** (`concurrency=1`, `temperature=0.0`):
```bash
.venv\Scripts\python -m benchmarks.runner --smoke --model ollama_gemma3_4b --concurrency 1
```

The **10-case pilot** covers all 4 specialists (`3` career, `3` research, `2` resume, `2` interview). Its configuration is [`configs/local_ollama_pilot.json`](configs/local_ollama_pilot.json), marked `prepared_not_executed`. Review it before starting the pilot:
```bash
.venv\Scripts\python -m benchmarks.runner --model ollama_gemma3_4b --pilot --limit 10 --concurrency 1 --judge-model ollama_gemma3_4b
```

Do not run the full 50-case dataset until the pilot has been reviewed. The smoke run recorded on 2026-12-04 used Gemma 3 4B: 3 workflows completed, average latency 119.3 seconds, 9,594 reported tokens, 0 tool calls, and $0 external API cost. Deterministic completion was 0.0, routing accuracy 0.6667, and requirement coverage 0.5. The local judge returned a mean quality estimate of 1.0; automated judge scores are estimates, not verified ground truth. See the run artifacts under `results/run_20261204_065057_ollama_gemma3_4b_full_e2c147/`.

Model sizes and estimated RAM needs from the local inspection are: Gemma 3 4B, 3.3 GB / ~5.3 GB RAM; Mistral, 4.4 GB / ~6.7 GB RAM; Llama 3, 4.7 GB / ~7.1 GB RAM. Estimates are approximate. The smoke machine ran Gemma on CPU (2.9 GB active model size, 4,096-token context); host RAM and GPU inventory were unavailable.

Run local ablation studies (`full`, `no_rag`, `no_eval_refinement`, `no_memory`) after reviewing the pilot:
```bash
.venv\Scripts\python -m benchmarks.runner --pilot --model ollama_gemma3_4b --ablation no_rag --concurrency 1
```
