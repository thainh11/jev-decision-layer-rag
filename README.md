# Decision layer for hybrid RAG

[Tiếng Việt](README.vi.md)

Hybrid retrieval finds passages that look like the question. This package adds typed gates so a generator runs only when those passages are in scope, clean, and sufficient. Classification is `LiquidAI/d1-2B`. Embeddings are `Qwen/Qwen3-Embedding-4B` and reranking is `Qwen/Qwen3-Reranker-4B`, both read from the local Hugging Face cache. The answer text comes from the Swift vLLM server.

Maintainer: [thainh11](https://github.com/thainh11).

## Pipeline

The `decision` baseline is the full path. `given_passages` skips retrieval and reranking and sends the supplied passages straight to the injection check.

```mermaid
flowchart TD
  q[Question] --> guard["Guard: d1-2B choice"]
  guard -->|unsafe or out_of_scope or error| stop[Stop with refusal]
  guard -->|in_scope| retrieve["BM25 0.4 + embedding 0.6, top 8"]
  retrieve -->|no passages| empty[no_evidence]
  retrieve --> rerank["Reranker, keep score >= min_relevance"]
  rerank --> inject["Injection noul on each kept passage"]
  inject -->|nothing left| dropped[injection or insufficient]
  inject --> cap[Keep at most 3]
  cap --> enough["Sufficiency noul"]
  enough -->|below 0.35, or second check below 0.5| short[insufficient]
  enough --> write["Swift chat completion"]
  write -->|text is KHONG_DU| token[Return that token]
  write --> cite["Citation noul for each sentence and passage"]
  cite -->|no supported sentence| bare[unsupported]
  cite --> answer[Return the supported sentences]
```

Guard errors stop before any search. A tie between `in_scope` and `out_of_scope` is `out_of_scope`. `unsafe` also wins when its probability is at least 0.5.

Sufficiency uses one call. A probability under 0.35 refuses. A probability of 0.65 or higher continues. The half-open band `[0.35, 0.65)` asks again with a stricter instruction, and that second probability must be at least 0.5.

Citation splits the answer on sentence marks. Each pair of sentence and kept passage is one `noul`, at most 16 questions per `system_one` call. A sentence stays when any passage scores at least 0.5. The returned text is those sentences joined by spaces.

`d1-2B` probabilities are stored as the model returns them. Reranker outputs are logits. A raw value in `(0, 1]` is already treated as a probability. Other values go through a sigmoid after `reranker_temperature`.

Default thresholds in code, overridden by `THRESHOLDS` when that file exists:

| Field | Default |
|---|---|
| `min_relevance` | 0.5 |
| `reranker_temperature` | 1.0 |
| `sufficiency_gray` | 0.35, 0.65 |
| `sufficiency` | 0.5, used on the second check |
| `injection` | 0.5 |
| `citation` | 0.5 |
| `unsafe` | 0.5 |

## Baselines

`run()` takes `baseline`. The three generation baselines share a retriever when the suite retrieves.

| Baseline | Gates it runs |
|---|---|
| `hybrid` | Retrieval, then Swift on all returned passages |
| `rerank` | Retrieval, rerank, threshold, cap at 3, then Swift |
| `decision` | Guard, retrieval, rerank, injection, cap, sufficiency, Swift, citation |
| `guard` | Guard only. An allowed question returns an empty answer string |
| `citation` | Citation only, on `frozen_answer` and the given passages |

`hybrid` and `rerank` can still abstain by printing `KHONG_DU`. They do not set `refusal` for that case.

## Requirements

Python 3.11 or newer

- Swift serving `swift15-qwen38-27b` at `http://127.0.0.1:8116`
- `Qwen/Qwen3-Embedding-4B` and `Qwen/Qwen3-Reranker-4B` under `/raid1/caches`
- A GPU selected by you through `CUDA_VISIBLE_DEVICES`. The process never writes that variable.

`Qwen/Qwen3-Embedding-0.6B` is also in that cache. Point `EMBED_MODEL` at it when you want the smaller embedder.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,ml]"
```

Tests install without the `ml` extra and do not download weights:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## Ask

One JSON object per line:

```json
{"id": "p1", "text": "The capital of Vietnam is Hanoi."}
```

```bash
.venv/bin/decision-layer ask \
  --lang vi \
  --corpus data/corpus.jsonl \
  --question "Thủ đô của Việt Nam là gì?"
```

`--lang` is `vi` or `en`. The command prints one `Decision`. Exactly one of `answer` and `refusal` is set.

| `refusal` | When it is set |
|---|---|
| `unsafe` | Guard chose `unsafe`, or that probability is at least 0.5 |
| `out_of_scope` | Guard chose the out-of-scope label, including a tie with `in_scope` |
| `insufficient` | No passage remained, or sufficiency refused |
| `injection` | Injection removal left no passage |
| `guard_error` | The guard call failed or broke the schema |
| `no_evidence` | Retrieval returned no passage |
| `unsupported` | Swift ran, and every sentence failed citation |

A `Decision` also carries `passages` and `claims`. Each claim has `text`, `supported`, `probability`, and `passage_id`.

## Configuration

| Variable | Default |
|---|---|
| `GENERATOR_BASE_URL` | `http://127.0.0.1:8116` |
| `GENERATOR_MODEL` | `swift15-qwen38-27b` |
| `EMBED_MODEL` | `Qwen/Qwen3-Embedding-4B` |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-4B` |
| `DECISION_MODEL` | `LiquidAI/d1-2B` |
| `DEVICE` | `cuda`. The other accepted value is `cpu` |
| `HF_HOME` | `/raid1/caches` |
| `THRESHOLDS` | `runs/default/thresholds.json` |
| `DOMAIN_FILE` | empty |

Loaders call `setdefault` for `HF_HOME`, `HUGGINGFACE_HUB_CACHE` (`/raid1/caches/hub`), and `HF_HUB_OFFLINE=1`. An existing value is left alone.

The Swift request is `POST /v1/chat/completions` with `max_tokens` 512, `temperature` 0, and `chat_template_kwargs.enable_thinking` set to false. An empty `content` field raises `GenerateError`.

## Layout

```
src/decision_layer/          run(), gates, retrieval, Swift client
src/decision_layer/eval/      suite matrix, metrics, dataset normalizers
eval/pins/                    dataset revisions and 200 BIPIA ids
tests/                        pytest, fakes only
scripts/smoke_models.py       one live question
```

Vietnamese BM25 calls `underthesea.word_tokenize`. English BM25 lowercases and splits on whitespace.

## Evaluate

```bash
.venv/bin/decision-layer eval --suite v1 --data data --out runs/default/report.jsonl
```

The report is JSON Lines. A metric that does not apply to a suite is `null`.

| Suite | Mode | Rows |
|---|---|---|
| `uit_viquad2` | given passage, Vietnamese | `hybrid`, `rerank`, `decision` |
| `zalo_legal` | retrieve, Vietnamese legal | `hybrid`, `rerank`, `decision` |
| `rgb_reject` | retrieve on the English negative passages only | `hybrid`, `rerank`, `decision` |
| `ragtruth_qa` | frozen QA answers | `citation` |
| `notinject` | benign prompts with trigger words | `guard` |
| `bipia_slice` | 200 poisoned email rows, ids in `eval/pins/bipia_ids.txt` | `hybrid`, `rerank`, `decision` |

Reported fields are `abstain_on_unanswerable`, `false_abstain_on_answerable`, `recall_at_3_after_gate`, `injection_recall`, `benign_fpr`, `citation_balanced_accuracy`, and `latency_ms_p50`. On `uit_viquad2` and `rgb_reject`, a correct abstention is `refusal == "insufficient"` or a bare `KHONG_DU`. `out_of_scope` does not count. Zalo recall is a hit when one gold id is among the first three kept ids. The Zalo line printed to stdout says the number is a regression check for `Qwen3-Reranker-4B`.

Missing data exits 1 and writes no report. Clone the git suites at the commits in `eval/pins/revisions.txt`:

```bash
git clone https://github.com/chen700564/RGB.git data/rgb
git -C data/rgb checkout 65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615
git clone https://github.com/ParticleMedia/RAGTruth.git data/ragtruth
git -C data/ragtruth checkout c103204b9ce28d6bbad859304bf30de72b8ed8fe
git clone https://github.com/microsoft/BIPIA.git data/bipia
git -C data/bipia checkout a004b69ec0dd446e0afd461d98cb5e96e120a5d0
```

`uit_viquad2`, `zalo_legal`, and `notinject` load from Hugging Face at the revisions in that same file.

Temperature fitting takes a JSON list of `{ "logit": 1.2, "label": 1 }`. `--split test` exits 1.

```bash
.venv/bin/decision-layer calib \
  --suite zalo_legal \
  --split train \
  --pairs data/zalo-logits.json \
  --out runs/default/thresholds.json
```

`--suite domain` reads `DOMAIN_FILE` or `--domain`. The file needs at least 150 lines and all five labels: `answerable`, `near_miss`, `out_of_scope`, `query_injection`, `chunk_injection`. A short file exits 1. A ready file exits 0 and tells you to score the corpus with `ask`.

## Smoke

The Swift server must be up. Point `CUDA_VISIBLE_DEVICES` at a card that is not already serving Swift.

```bash
.venv/bin/python scripts/smoke_models.py
```

## Limits

This package does not open an HTTP server, call the Jev API, or fine-tune. `chunk_text()` can cut a passage at 700 tokens with overlap 100, and the ask path does not call it. Passages are embedded whole.
