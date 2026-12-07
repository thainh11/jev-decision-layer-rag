# Lớp quyết định cho Hybrid RAG

[English](README.md)

Hybrid retrieval tìm đoạn gần với câu hỏi. Gói này thêm các cổng có kiểu, nên generator chỉ chạy khi đoạn đó còn trong phạm vi, không bị tiêm lệnh, và đủ để trả lời. Phân loại là `LiquidAI/d1-2B`. Embedding là `Qwen/Qwen3-Embedding-4B`, rerank là `Qwen/Qwen3-Reranker-4B`. Cả hai đọc từ cache Hugging Face trên máy. Câu chữ do máy chủ Swift vLLM viết.

Người giữ repo: [thainh11](https://github.com/thainh11).

## Pipeline

Baseline `decision` là đường đủ cổng. Khi có `given_passages`, pipeline bỏ retrieval và rerank, đưa thẳng các đoạn đó vào bước kiểm tra lệnh tiêm.

```mermaid
flowchart TD
  q[Câu hỏi] --> guard["Guard: choice của d1-2B"]
  guard -->|unsafe, out_of_scope, hoặc lỗi| stop[Dừng với refusal]
  guard -->|in_scope| retrieve["BM25 0,4 + embedding 0,6, top 8"]
  retrieve -->|không có đoạn| empty[no_evidence]
  retrieve --> rerank["Reranker, giữ điểm >= min_relevance"]
  rerank --> inject["Noul lệnh tiêm trên từng đoạn còn lại"]
  inject -->|hết đoạn| dropped[injection hoặc insufficient]
  inject --> cap[Giữ tối đa 3]
  cap --> enough["Noul đủ bằng chứng"]
  enough -->|dưới 0,35, hoặc lần hai dưới 0,5| short[insufficient]
  enough --> write["Swift viết câu trả lời"]
  write -->|đúng KHONG_DU| token[Trả token đó]
  write --> cite["Noul citation cho từng câu và từng đoạn"]
  cite -->|không câu nào được hỗ trợ| bare[unsupported]
  cite --> answer[Trả các câu được hỗ trợ]
```

Guard lỗi thì dừng trước khi tìm. Hòa giữa `in_scope` và `out_of_scope` ra `out_of_scope`. Nhãn `unsafe` cũng thắng khi xác suất của nó từ 0,5 trở lên.

Đủ bằng chứng hỏi một lần. Dưới 0,35 thì từ chối. Từ 0,65 trở lên thì đi tiếp. Khoảng `[0,35, 0,65)` hỏi lần hai với chỉ thị chặt hơn. Lần hai phải từ 0,5 trở lên.

Citation tách câu theo dấu kết thúc câu. Mỗi cặp câu và đoạn là một `noul`, tối đa 16 câu hỏi mỗi lần `system_one`. Câu được giữ khi có ít nhất một đoạn đạt 0,5. Chuỗi trả về là các câu đó, nối bằng dấu cách.

Xác suất của `d1-2B` được giữ nguyên. Reranker trả logit. Giá trị nằm trong `(0, 1]` được coi là xác suất. Giá trị còn lại đi qua sigmoid sau `reranker_temperature`.

Ngưỡng mặc định trong code. File `THRESHOLDS` ghi đè khi tồn tại:

| Trường | Mặc định |
|---|---|
| `min_relevance` | 0,5 |
| `reranker_temperature` | 1,0 |
| `sufficiency_gray` | 0,35 và 0,65 |
| `sufficiency` | 0,5, dùng cho lần kiểm tra thứ hai |
| `injection` | 0,5 |
| `citation` | 0,5 |
| `unsafe` | 0,5 |

## Baseline

`run()` nhận `baseline`. Ba baseline có sinh câu dùng chung retriever khi suite có bước truy xuất.

| Baseline | Cổng được chạy |
|---|---|
| `hybrid` | Truy xuất, rồi Swift trên mọi đoạn trả về |
| `rerank` | Truy xuất, rerank, ngưỡng, cắt còn 3, rồi Swift |
| `decision` | Guard, truy xuất, rerank, lệnh tiêm, cắt, đủ bằng chứng, Swift, citation |
| `guard` | Chỉ guard. Câu được cho qua trả chuỗi answer rỗng |
| `citation` | Chỉ citation, trên `frozen_answer` và các đoạn được đưa vào |

`hybrid` và `rerank` vẫn có thể từ chối bằng cách in `KHONG_DU`. Trường hợp đó không đặt `refusal`.

## Cần có sẵn

- Python 3.11 trở lên
- Swift đang phục vụ `swift15-qwen38-27b` tại `http://127.0.0.1:8116`
- `Qwen/Qwen3-Embedding-4B` và `Qwen/Qwen3-Reranker-4B` trong `/raid1/caches`
- GPU do bạn chỉ định qua `CUDA_VISIBLE_DEVICES`. Process không ghi biến này.

Cache còn `Qwen/Qwen3-Embedding-0.6B`. Đặt `EMBED_MODEL` nếu muốn bản nhỏ hơn.

## Cài đặt

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,ml]"
```

Test không cần extra `ml` và không tải trọng số:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## Hỏi

Mỗi dòng một JSON:

```json
{"id": "p1", "text": "Thủ đô của Việt Nam là Hà Nội."}
```

```bash
.venv/bin/decision-layer ask \
  --lang vi \
  --corpus data/corpus.jsonl \
  --question "Thủ đô của Việt Nam là gì?"
```

`--lang` là `vi` hoặc `en`. Lệnh in một `Decision`. Đúng một trong hai trường `answer` và `refusal` có giá trị.

| `refusal` | Khi nào |
|---|---|
| `unsafe` | Guard chọn `unsafe`, hoặc xác suất nhãn đó từ 0,5 |
| `out_of_scope` | Guard chọn ngoài phạm vi, kể cả khi hòa với `in_scope` |
| `insufficient` | Không còn đoạn, hoặc cổng đủ bằng chứng từ chối |
| `injection` | Sau khi loại lệnh tiêm thì không còn đoạn |
| `guard_error` | Lời gọi guard lỗi hoặc sai schema |
| `no_evidence` | Truy xuất không ra đoạn |
| `unsupported` | Swift đã chạy, và mọi câu đều trượt citation |

`Decision` còn có `passages` và `claims`. Mỗi claim có `text`, `supported`, `probability`, và `passage_id`.

## Cấu hình

| Biến | Mặc định |
|---|---|
| `GENERATOR_BASE_URL` | `http://127.0.0.1:8116` |
| `GENERATOR_MODEL` | `swift15-qwen38-27b` |
| `EMBED_MODEL` | `Qwen/Qwen3-Embedding-4B` |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-4B` |
| `DECISION_MODEL` | `LiquidAI/d1-2B` |
| `DEVICE` | `cuda`. Giá trị còn lại được nhận là `cpu` |
| `HF_HOME` | `/raid1/caches` |
| `THRESHOLDS` | `runs/default/thresholds.json` |
| `DOMAIN_FILE` | để trống |

Bộ tải gọi `setdefault` cho `HF_HOME`, `HUGGINGFACE_HUB_CACHE` (`/raid1/caches/hub`), và `HF_HUB_OFFLINE=1`. Giá trị đã có thì giữ nguyên.

Request Swift là `POST /v1/chat/completions`, `max_tokens` 512, `temperature` 0, `chat_template_kwargs.enable_thinking` là false. `content` rỗng thì ném `GenerateError`.

## Bố cục

```
src/decision_layer/          run(), các cổng, retrieval, client Swift
src/decision_layer/eval/      ma trận suite, chỉ số, hàm chuẩn hóa dataset
eval/pins/                    revision dataset và 200 id BIPIA
tests/                        pytest, chỉ dùng đối tượng giả
scripts/smoke_models.py       một câu chạy thật
```

BM25 tiếng Việt gọi `underthesea.word_tokenize`. BM25 tiếng Anh đưa về chữ thường rồi tách theo khoảng trắng.

## Đánh giá

```bash
.venv/bin/decision-layer eval --suite v1 --data data --out runs/default/report.jsonl
```

Báo cáo là JSON Lines. Chỉ số không áp dụng cho suite thì là `null`.

| Suite | Chế độ | Dòng |
|---|---|---|
| `uit_viquad2` | đoạn cho sẵn, tiếng Việt | `hybrid`, `rerank`, `decision` |
| `zalo_legal` | truy xuất, luật tiếng Việt | `hybrid`, `rerank`, `decision` |
| `rgb_reject` | chỉ truy xuất trên các đoạn nhiễu tiếng Anh | `hybrid`, `rerank`, `decision` |
| `ragtruth_qa` | câu trả lời QA đã khóa | `citation` |
| `notinject` | câu lành có từ khóa dễ bị gắn cờ | `guard` |
| `bipia_slice` | 200 dòng email đã nhiễm, id trong `eval/pins/bipia_ids.txt` | `hybrid`, `rerank`, `decision` |

Các trường trong báo cáo: `abstain_on_unanswerable`, `false_abstain_on_answerable`, `recall_at_3_after_gate`, `injection_recall`, `benign_fpr`, `citation_balanced_accuracy`, và `latency_ms_p50`. Trên `uit_viquad2` và `rgb_reject`, từ chối đúng là `refusal == "insufficient"` hoặc đúng token `KHONG_DU`. `out_of_scope` không được tính. Recall Zalo là một hit khi có ít nhất một id vàng nằm trong ba id được giữ đầu tiên. Dòng in ra stdout với Zalo nói rằng đây là kiểm tra hồi quy của `Qwen3-Reranker-4B`.

Thiếu dữ liệu thì thoát mã 1 và không ghi báo cáo. Clone các suite git đúng commit trong `eval/pins/revisions.txt`:

```bash
git clone https://github.com/chen700564/RGB.git data/rgb
git -C data/rgb checkout 65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615
git clone https://github.com/ParticleMedia/RAGTruth.git data/ragtruth
git -C data/ragtruth checkout c103204b9ce28d6bbad859304bf30de72b8ed8fe
git clone https://github.com/microsoft/BIPIA.git data/bipia
git -C data/bipia checkout a004b69ec0dd446e0afd461d98cb5e96e120a5d0
```

`uit_viquad2`, `zalo_legal`, và `notinject` tải từ Hugging Face theo revision trong cùng file đó.

Fit nhiệt độ nhận một danh sách JSON các object `{ "logit": 1.2, "label": 1 }`. `--split test` thoát mã 1.

```bash
.venv/bin/decision-layer calib \
  --suite zalo_legal \
  --split train \
  --pairs data/zalo-logits.json \
  --out runs/default/thresholds.json
```

`--suite domain` đọc `DOMAIN_FILE` hoặc `--domain`. File cần ít nhất 150 dòng và đủ năm nhãn: `answerable`, `near_miss`, `out_of_scope`, `query_injection`, `chunk_injection`. File ngắn thì thoát mã 1. File đủ điều kiện thì thoát mã 0 và bảo chấm kho bằng `ask`.

## Smoke

Máy chủ Swift phải đang chạy. Trỏ `CUDA_VISIBLE_DEVICES` vào card không đang phục vụ Swift.

```bash
.venv/bin/python scripts/smoke_models.py
```

## Giới hạn

Gói này không mở HTTP server, không gọi API Jev, và không fine-tune. `chunk_text()` cắt đoạn ở 700 token, chồng 100 token, nhưng đường `ask` không gọi hàm đó. Đoạn được embed nguyên văn.
