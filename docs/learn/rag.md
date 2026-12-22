# Hiểu sâu RAG qua ragkit

Trang này giải thích **vì sao** `ragkit` được thiết kế như hiện tại, chứ không chỉ liệt kê nó làm gì. Mỗi phần bám vào một hàm trong repo `~/Desktop/tue/coding/ragkit`, kèm một đoạn code ngắn đã chạy offline và kết quả thật, rồi nối với số đo của chính dự án. Các câu quiz đã hỏi (BM25 xếp hạng thế nào, chunk dài có bị phạt không, RRF, cắt 500 ký tự, so sánh theo cặp) nằm ở [quiz.md](quiz.md); trang này chỉ liên kết tới chúng, không lặp lại.

Quy ước đọc:

- Số đo của dự án lấy từ `README.md`, `docs/*.md`, `docs/sota-runs/*.txt`, hoặc từ lần chạy offline của chính tôi (ghi rõ "chạy lại"). Mọi đoạn code trong trang đều đã chạy và khớp số trong README khi README có số tương ứng; ngoại lệ được ghi chú tại chỗ.
- Số **trong văn liệu** (không do repo đo) luôn kèm nguồn, theo cách `docs/sota-review.md` trích dẫn.
- Thuật ngữ tiếng Anh giữ nguyên, có chú thích tiếng Việt ở lần đầu.
- Đường dẫn rút gọn: `src/ragkit/x.py:N` nghĩa là `~/Desktop/tue/coding/ragkit/src/ragkit/x.py` dòng `N`.
- `[INFERENCE]`: suy luận của người viết, repo không đo trực tiếp.

Mọi đoạn code chạy bằng `cd ~/Desktop/tue/coding/ragkit && uv run --offline python - <<'EOF' ... EOF`, không gọi API, không tải gì, không ghi vào repo. Các đoạn dùng mô hình neural cần thêm `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` (mô hình đã nằm trong cache Hugging Face cục bộ). Đoạn nào chạy tiếp từ đoạn trước thì có một câu báo ngay phía trên; dán các đoạn nối tiếp chung một heredoc. Tên bắt đầu bằng `_` (như `_load_documents`) là hàm nội bộ của repo, chưa có bản công khai: code import chúng bằng `as` và có một dòng chú thích.

---

## 1. Vì sao cần RAG: so với fine-tune và nhét hết vào context

**Ý tưởng.** Một mô hình ngôn ngữ (LLM) chỉ biết điều nó đã học và điều bạn đưa vào prompt. Có ba cách để nó trả lời về một kho tài liệu riêng:

| Cách | Kiến thức nằm ở đâu | Cập nhật khi tài liệu đổi | Trích nguồn | Đo trong repo? |
|---|---|---|---|---|
| Fine-tune (huấn luyện thêm trên tài liệu) | Trong trọng số | Phải huấn luyện lại | Khó, mô hình không "biết" nó học câu nào từ đâu | Không. Đây là lập luận chung, không phải số đo của dự án |
| Full context (đưa **toàn bộ** kho vào prompt) | Trong prompt | Thay file là xong | Dễ, mọi nguồn đều ở trước mắt mô hình | Có: 41/42 câu đúng |
| RAG (retrieval-augmented generation, truy hồi rồi sinh) | Trong chỉ mục bên ngoài; prompt chỉ chứa phần truy hồi được | Thêm vào chỉ mục | Dễ, nếu truy hồi đúng | Có: 12/42 (chunk), 28/42 (điều nguyên văn) |

Fine-tune dạy mô hình *phong cách và kỹ năng* tốt hơn là dạy nó *sự kiện chính xác kèm trích dẫn*; đó là lý do repo không thử nó (nhận định chung, `[INFERENCE]`, repo không có thí nghiệm fine-tune).

**Phép tính quyết định.** Full context chỉ khả thi khi kho nhỏ hơn cửa sổ context, và chi phí mỗi câu hỏi tỉ lệ với kích thước kho. RAG đổi lấy chi phí thấp bằng rủi ro truy hồi sai.

**Code và số đo.** Kho EU gồm 94 điều luật. Đoạn đầu đo cỡ kho bằng ước lượng `chars/4` của repo:

```python
# _load_documents là hàm nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_CORPUS_DIR, _load_documents as load_documents
from ragkit.parent import estimate_tokens

articles = load_documents(EU_CORPUS_DIR)
corpus_text = "".join(text for _, text in articles)
estimated_tokens = estimate_tokens(corpus_text)

print("articles:", len(articles))
print("characters:", f"{len(corpus_text):,}")
print("estimated tokens (chars/4):", f"{estimated_tokens:,}")
```

Kết quả (đầu ra thật):

```
articles: 94
characters: 318,896
estimated tokens (chars/4): 79,724
```

Chi phí tính từ cache lời gọi LLM `data/llm_cache/generation.jsonl` (các lời gọi thật đã ghi sẵn, ở đây chỉ đọc). Bước 1: nạp cache và xem prompt full-context dài bao nhiêu token:

```python
import json
import statistics


def load_records(path):
    with open(path) as file:
        return [json.loads(line) for line in file]


def prompt_tokens(usage):
    # prompt = token mới + token ghi vào cache + token đọc từ cache
    fresh = usage.get("input_tokens", 0)
    written = usage.get("cache_creation_input_tokens", 0)
    read = usage.get("cache_read_input_tokens", 0)
    return fresh + written + read


records = load_records("data/llm_cache/generation.jsonl")
full_context = [record for record in records if record["kind"] == "FC"]
tokens = [prompt_tokens(record["usage"]) for record in full_context]

print("FC calls:", len(full_context))
print("mean prompt tokens per question:", round(statistics.mean(tokens)))
```

Kết quả (đầu ra thật):

```
FC calls: 87
mean prompt tokens per question: 99360
```

Bước 2 chạy tiếp ngay sau bước 1 (dùng lại `prompt_tokens` và `full_context`): chi phí mỗi câu hỏi full-context, có và không có prompt caching:

```python
def cost(usage, with_cache):
    # Giá giả định: 3 USD vào, 15 USD ra, mỗi triệu token
    output = usage.get("output_tokens", 0)
    if with_cache:
        # ghi cache đắt 1.25x, đọc cache chỉ 0.1x
        fresh = usage.get("input_tokens", 0)
        written = usage.get("cache_creation_input_tokens", 0)
        read = usage.get("cache_read_input_tokens", 0)
        input_tokens = fresh + 1.25 * written + 0.1 * read
    else:
        input_tokens = prompt_tokens(usage)
    return (input_tokens * 3 + output * 15) / 1_000_000


costs_with_cache = [cost(record["usage"], with_cache=True) for record in full_context]
costs_without_cache = [cost(record["usage"], with_cache=False) for record in full_context]

print("mean cost per question, with cache (USD):", f"{statistics.mean(costs_with_cache):.4f}")
print("mean cost per question, no cache   (USD):", f"{statistics.mean(costs_without_cache):.4f}")
```

Kết quả (đầu ra thật):

```
mean cost per question, with cache (USD): 0.0378
mean cost per question, no cache   (USD): 0.3020
```

Bước 3 chạy tiếp ngay sau bước 2 (dùng lại `records`, `prompt_tokens` và `cost`): chi phí một câu RAG, tách theo loại ngữ cảnh:

```python
def is_chunk_prompt(record):
    # prompt ngắn (< 4500 ký tự) chứa chunk; prompt dài chứa điều nguyên văn
    return len(record["request"]["user"]) < 4500


def summarize(name, calls):
    tokens = [prompt_tokens(call["usage"]) for call in calls]
    costs = [cost(call["usage"], with_cache=True) for call in calls]
    median_tokens = round(statistics.median(tokens))
    mean_cost = f"{statistics.mean(costs):.4f}"
    print(
        name.ljust(16),
        "n =",
        len(calls),
        "| median input tokens =",
        median_tokens,
        "| mean cost =",
        mean_cost,
        "USD",
    )


generation = [record for record in records if record["kind"] == "GEN"]
chunk_calls = [record for record in generation if is_chunk_prompt(record)]
article_calls = [record for record in generation if not is_chunk_prompt(record)]

summarize("chunk context", chunk_calls)
summarize("article context", article_calls)
```

Kết quả (đầu ra thật):

```
chunk context    n = 180 | median input tokens = 1016 | mean cost = 0.0069 USD
article context  n = 262 | median input tokens = 5446 | mean cost = 0.0204 USD
```

Đọc kết quả:

- Ước lượng `chars/4` cho 79.7k token, nhưng prompt full-context thật tốn 99,317 token (trường `cache_creation_input_tokens` ở bản ghi FC đầu tiên). Quy tắc chars/4 lệch khoảng 25% với văn bản pháp lý tiếng Anh này; `src/ragkit/parent.py:20` ghi "khoảng 85k" cho các file thô. Đừng tin ước lượng token khi cần ngân sách chặt.
- Một câu hỏi full-context tốn trung bình 0,0378 USD **nhờ prompt caching** (tiền tố 99k token chỉ trả đắt một lần, các lần sau đọc cache với 0,1x giá). Không có cache là 0,3020 USD, gấp 8 lần. Một câu RAG với chunk tốn 0,0069 USD (median 1.016 token vào), với điều nguyên văn 0,0204 USD (median 5.446 token).
- Chất lượng: full context đúng 41/42 và trả lời nhầm 0/45 câu không có đáp án; RAG chunk đúng 12/42 (nghiêm ngặt) hoặc 28/42 (khoan dung, tính cả `partial`); RAG điều nguyên văn đúng 28/42 (nghiêm ngặt), 35/42 (khoan dung). Nguồn: `README.md` và `docs/generation_protocol.md`; chạy lại bằng `ragkit generation` và `ragkit generation --context article` (không gọi API, chỉ đọc cache). Người chấm là LLM cùng họ với mô hình trả lời, **không có kiểm tra bằng người** (README nói rõ), nên một thiên lệch chung không loại trừ được.

**Khi nào hỏng / đánh đổi.** Kết luận "full context thắng" chỉ đúng cho kho vừa cửa sổ context: `docs/generation_protocol.md` ghi thẳng rằng kết quả 41/42 "không nói gì về kho không vừa prompt". Kho tăng gấp 10 lần (khoảng 850k token) sẽ vượt cửa sổ context của nhiều mô hình `[INFERENCE]`: hãy kiểm tra giới hạn của mô hình bạn dùng. Ngoài ra full context không có điểm trích dẫn cao hơn đáng kể (phần 9). Văn liệu về chủ đề này (so sánh RAG với long-context) là arXiv 2407.16833, được trích ở `docs/techniques/rag.md` của umbrella repo.

**Tự kiểm tra.** Kho tăng lên 1.000 điều luật nhưng mỗi câu hỏi vẫn chỉ cần 2–3 điều. Trong ba cách ở bảng, cách nào thay đổi chi phí mỗi câu ít nhất, và vì sao điều đó không tự động làm nó đúng hơn?

<details><summary>Gợi ý</summary>
RAG: chi phí mỗi câu gần như không đổi vì prompt vẫn chỉ chứa vài đoạn. Nhưng độ đúng phụ thuộc truy hồi tìm đúng 2–3 điều trong 1.000 điều (nhiều nhiễu hơn), điều mà bảng ở phần 3 cho thấy là điểm yếu thực sự của dự án (12/42 khi chỉ dùng chunk).
</details>

---

## 2. Phễu RAG: từ tài liệu tới câu trả lời có từ chối

**Ý tưởng.** RAG là một chuỗi lọc: mỗi tầng rẻ hơn tầng sau nhưng ít chính xác hơn, và mỗi tầng chỉ quyết định phần còn lại cho tầng sau.

```mermaid
flowchart LR
  A["Kho: 94 điều luật"] --> B["Chunk recursive 500/50: 934 đoạn"]
  B --> C1["BM25 (từ khoá)"]
  B --> C2["Dense bge-small (nghĩa)"]
  C1 --> D["Fuse: RRF hoặc convex"]
  C2 --> D
  D --> E["Rerank: cross-encoder, depth 20"]
  E --> F["Expand to parent: điều nguyên văn, xếp theo thứ hạng tới ngân sách 12k token"]
  F --> G["Generate + citations"]
  G --> H{"Đủ bằng chứng?"}
  H -->|có| I["Trả lời kèm nguồn"]
  H -->|không| J["Abstain: từ chối"]
```

Sơ đồ là biến thể đầy đủ nhất (`--retriever hybrid+ce`). Cấu hình mặc định offline của repo thay dense bằng `HashingEmbedder` và rerank bằng `LexicalReranker`.

| Tầng | Hàm chính | Mục đích | Số đo đại diện (EU, 42 câu gốc) |
|---|---|---|---|
| Chunk | `src/ragkit/chunking.py:177` `recursive` | Cắt thành đoạn đủ nhỏ để chấm điểm | 934 chunk, median 397 ký tự |
| Retrieve | `src/ragkit/bm25.py:23` `BM25Index`; `src/ragkit/dense.py:13` `DenseIndex` | Tìm ứng viên | BM25 Recall@5 0,857 |
| Fuse | `src/ragkit/hybrid.py:13` `rrf`, `:48` `weighted_fusion` | Gộp hai danh sách | Hybrid hashing 0,786 |
| Rerank | `src/ragkit/rerank.py:157` `CrossEncoderReranker`; `src/ragkit/neural.py:212` `rerank_head` | Chấm lại ứng viên đầu bảng | Hybrid+Rerank (lexical) 0,821 |
| Expand to parent | `src/ragkit/parent.py:31` `parent_articles`, `:71` `pack_articles` | Trả lại điều nguyên văn (`ragkit answer` mặc định đóng gói theo ngân sách) | Đúng 12/42 → 28/42 |
| Generate | `src/ragkit/generation.py:27` `GEN_INSTRUCTIONS`, `:155` `LLMAnswerer` | Viết câu trả lời có trích dẫn | Citation `yes` 0,42–0,66 |
| Abstain | `src/ragkit/pipeline.py:35` `DEFAULT_MIN_SUPPORT`; `src/ragkit/abstention.py` | Biết khi nào không nên trả lời | AUROC 0,587 → 0,967 |

(Các số trong bảng đến từ `README.md`, mục EU eval: BM25 0,857 / MRR 0,676; Dense 0,619; Hybrid 0,786; Hybrid+Rerank 0,821 / MRR 0,591.)

**Điểm mấu chốt.** Phễu có hai loại lỗi khác bản chất. Lỗi *truy hồi* (đáp án không nằm trong thứ tìm được) và lỗi *đọc* (đáp án có đó mà mô hình trả lời sai hoặc từ chối). Phần 3 cho thấy phần lớn "RAG sai" của dự án là lỗi thứ hai bị nhầm thành lỗi thứ nhất: chỉ 6/42 đáp án vắng mặt trong top-5 chunk, nhưng chỉ 12/42 câu đúng.

**Tự kiểm tra.** Nếu Recall@5 của truy hồi là 0,857 nhưng câu trả lời đúng chỉ 12/42 (0,286), con số nào là trần của cái kia, và đo gì để biết phần chênh lệch đến từ đâu?

---

## 3. Chunking và parent-document: vì sao 12/42 thành 28/42

**Ý tưởng.** Chunk là đoạn văn bản nhỏ đủ để chấm điểm và đủ ngắn để nằm vừa prompt. Chunk nhỏ giúp truy hồi chính xác (ít nhiễu trong điểm), nhưng cắt mất ngữ cảnh. Đây là xung đột nền tảng: *đơn vị để tìm* và *đơn vị để đọc* không nên là một.

Ba chiến lược trong `src/ragkit/chunking.py`:

| Chiến lược | Cách cắt | Hàm |
|---|---|---|
| fixed | Cắt cứng mỗi 500 ký tự, chồng 50 | `fixed` (dòng 43) |
| recursive | Thử tách theo dấu phân cách thô trước (đoạn, dòng), rồi mịn dần, gộp tới 500 ký tự | `recursive` (dòng 177) |
| structured | Tách theo cấu trúc pháp lý: khối bắt đầu bằng `N.` hoặc `(N)` mở một đơn vị mới, các điểm `(a)` đi theo đơn vị của nó, gộp đơn vị ngắn hơn 250 ký tự, cắt ở 1.000 | `structured` (dòng 286) |

**Code (chạy lại).** Kích thước thật trên 94 điều, và số chunk của ba chiến lược:

```python
import statistics
from functools import partial

from ragkit.chunking import fixed, recursive, structured

# _load_documents là hàm nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_CORPUS_DIR, _load_documents as load_documents

articles = load_documents(EU_CORPUS_DIR)
article_sizes = [len(text) for _, text in articles]
print(
    "article chars: min",
    min(article_sizes),
    "| median",
    int(statistics.median(article_sizes)),
    "| max",
    max(article_sizes),
)

chunkers = {
    "fixed 500/50": partial(fixed, size=500, overlap=50),
    "recursive 500/50": partial(recursive, chunk_size=500, overlap=50),
    "structured": partial(structured, prepend_heading=False),
}

for name, chunker in chunkers.items():
    sizes = []
    for doc_id, text in articles:
        for chunk in chunker(text, doc_id):
            sizes.append(chunk.end - chunk.start)  # độ dài phần thân chunk
    print(
        name.ljust(18),
        "chunks",
        len(sizes),
        "| median",
        int(statistics.median(sizes)),
        "| max",
        max(sizes),
    )
```

Kết quả:

```
article chars: min 670 | median 2899 | max 11631
fixed 500/50       chunks 746 | median 500 | max 500
recursive 500/50   chunks 934 | median 397 | max 552
structured         chunks 585 | median 464 | max 999
```

Ví dụ cắt cụt: lấy top-5 chunk BM25 cho một câu hỏi, rồi xem mỗi chunk kết thúc ở đâu:

```python
from ragkit.bm25 import BM25Index

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
bm25 = BM25Index()
bm25.add(chunks)

question = "When may non-market-based redispatching of generation, energy storage and demand response be used?"
hits = bm25.search(question, 5)

for chunk, score in hits:
    chunk_end = repr(chunk.text.strip()[-48:])
    print(f"{score:6.2f}  {chunk.id:28s}", "...", chunk_end)
```

Kết quả:

```
 37.54  reg_2019_943_art13#rec_1     ... ':\n\n(a) no market-based alternative is available;'
 31.52  reg_2019_943_art13#rec_0     ... 'r Member States unless technically not feasible.'
 27.83  reg_2019_943_art13#rec_15    ... 'there is no guarantee of firm delivery of energy'
 23.10  reg_2019_943_art6#rec_1      ... 'rgy sources, demand response and energy storage;'
 22.59  reg_2019_943_art3#rec_9      ... 'mic and financial viability of their operations;'
```

Đoạn sau chạy tiếp ngay sau đoạn trên (dùng lại `articles` và `hits`): thay các chunk bằng điều nguyên văn chứa chúng (parent-document):

```python
from ragkit.generation import Passage, context_block
from ragkit.parent import estimate_tokens, parent_articles

articles_by_id = dict(articles)
chunk_passages = [Passage(chunk.doc_id, chunk.text) for chunk, _ in hits]
article_passages = parent_articles(chunk_passages, articles_by_id)

chunk_context = context_block(chunk_passages)
article_context = context_block(article_passages)

print("chunk context  :", len(chunk_context), "chars")
print("parent articles:", [passage.article_id for passage in article_passages])
print(
    "article context:", len(article_context), "chars, ~", estimate_tokens(article_context), "tokens"
)
```

Kết quả:

```
chunk context  : 2113 chars
parent articles: ['reg_2019_943_art13', 'reg_2019_943_art6', 'reg_2019_943_art3']
article context: 17388 chars, ~ 4347 tokens
```

Đọc kết quả:

- Điều 13 của quy định 2019/943 dài 6.389 ký tự, bị cắt thành 19 chunk. Chunk trúng cao nhất là `rec_1`, kết thúc bằng điểm `(a) no market-based alternative is available;` và **dừng ngay ở điểm (a)**; các điều kiện (b), (c) nằm ở chunk khác không lọt top-5. Trả lời câu hỏi "khi nào được dùng redispatching phi thị trường" đúng ra cần đọc cả danh sách điều kiện.
- Bản cache lời gọi LLM trả lời trên các chunk này nói: "The passages cut off after point (a), so any further conditions are not shown" (đọc từ `data/llm_cache/generation.jsonl`). Đây không phải ảo giác mà là trung thực: mô hình thấy câu cụt.
- Parent-document (còn gọi small-to-big: tìm bằng chunk nhỏ, đọc bằng đơn vị lớn) thay năm chunk bằng điều nguyên văn nhờ `parent_articles`: nhóm chunk theo điều, giữ thứ hạng của chunk tốt nhất, thêm điều vào cho tới khi đủ `ARTICLE_K = 3` hoặc vượt `ARTICLE_BUDGET_TOKENS = 12_000` (`src/ragkit/parent.py:16-17`; `k=3` vẫn là mặc định của hàm, còn `ragkit answer` nay đóng gói theo ngân sách, xem bullet "Giới hạn cũ và cách sửa" bên dưới). Context tăng từ 2.113 lên 17.388 ký tự (~4.347 token), vẫn rẻ (phần 1: 0,0204 USD so với 0,0069 USD).
- 16 trong 442 bản ghi GEN trong cache có nhắc tới việc ngữ cảnh bị cụt; trong phân tích của `docs/generation_protocol.md`, 26 trong 30 verdict không-`yes` của chunk-RAG nói rằng ngữ cảnh bị cụt hoặc không nêu sự kiện (0,87), còn với điều nguyên văn là 12/14.
- Kết quả đo: chunk 12/42 → điều nguyên văn 28/42 (nghiêm ngặt), chênh lệch ghép cặp +0,381 [+0,214, +0,548]; `README.md` và `generation_article_default.txt`.

**Khi nào hỏng / đánh đổi.**

- Parent-document không miễn phí: top-3 điều chứa đáp án vàng ở 33/42 câu so với 36/42 của top-5 chunk (đáp án vắng mặt 9 so với 6 câu) vì chỉ giữ ba điều, dù ngân sách 12.000 token hầu như không bao giờ đầy (trung bình 3.229–3.526 token ước lượng trên 130 câu giữ lại). Khi đáp án có mặt, điều nguyên văn cho `yes` ở 28/33 câu, chunk chỉ 11/36 (bảng "post-hoc" trong `docs/sota-runs/generation_article_default.txt`, đánh dấu không đăng ký trước).
- **Giới hạn cũ và cách sửa: đóng gói theo ngân sách (Phase N).** Vì ngân sách không bao giờ đầy, `pack_articles` (`parent.py:71`) thay luật "đúng $k$ điều" bằng "thêm điều theo thứ hạng cho tới khi đầy ngân sách", từ top-10 chunk; điều không vừa thì dừng cả (`stop`) hoặc chỉ bỏ điều đó (`skip`). Tham số (`stop`, độ sâu 10 chunk) chọn trên tập phát triển (29 câu mới + 40 câu tổng hợp), rồi chấm một lần trên 130 câu giữ lại, theo luật đăng ký trước (`docs/packing_protocol.md`): đổi mặc định chỉ khi cận dưới CI của (đóng gói − $k=3$) > 0 ở **cả hai** retriever. Kết quả, đáp án vàng có trong ngữ cảnh: retriever mặc định 80 → 96/130 (+0,123 [+0,062, +0,185]), `hybrid+ce` 94 → 111/130 (+0,131 [+0,077, +0,192]). Luật đạt nên `ragkit answer` đóng gói theo mặc định (`--no-pack` trả lại 3 điều). Cái giá: ngữ cảnh dài hơn 2,1–2,4 lần (trung bình 3.526 → 8.502 và 3.229 → 6.876 token). **Đây chỉ là đo phía truy hồi**: chất lượng câu trả lời với ngữ cảnh dài hơn chưa được đo lại vì cần gọi API. Nguồn: `docs/sota-runs/packing_heldout.txt`.
- Mở rộng lên `k=5` điều (32/42 đúng nghiêm ngặt) **không** được chấp nhận. Luật đăng ký trước đòi cả hai retriever có cận dưới CI > 0: retriever mặc định đạt (+0,095 [+0,024, +0,190]), nhưng `hybrid+ce` là +0,048 [0,000, +0,119], cận dưới đúng bằng 0. Lợi ích chỉ đến từ việc thêm vài điều vàng (trần phủ 33 → 36/42) và `GEN` đắt hơn 22,9% (`docs/generation_protocol.md`, mục k = 5). Phần còn thiếu so với full context không phải vấn đề `k`: 6 câu có điều vàng nằm ngoài top-5 chunk ở mọi `k`.
- `structured` cho 585 chunk, ít hơn recursive (934), nhưng cắt theo ranh giới pháp lý chứ không theo độ dài; văn liệu cho thấy chunker theo cấu trúc giúp trên văn bản pháp lý (LegalBench-RAG, arXiv 2408.10343, và chunking có tóm tắt, arXiv 2510.06999, được trích ở `docs/sota-review.md`). Số đo cho riêng structured trên kho EU **không** nằm trong các bảng tôi đã đối chiếu, nên không khẳng định ở đây.
- Cắt 500 ký tự nói chung: xem [Câu 6](quiz.md).

**Tự kiểm tra.** Vì sao tăng `chunk_size` lên 2.000 ký tự không thay thế được parent-document? (Gợi ý: hai thứ bạn đang tối ưu là điểm chấm của BM25 theo độ dài chunk và lượng văn bản đưa vào prompt.)

---

## 4. Truy hồi từ vựng: BM25 từ công thức tới kết quả

**Ý tưởng.** BM25 chấm điểm một chunk theo các từ của câu hỏi xuất hiện trong nó, với ba điều chỉnh: từ hiếm đáng giá hơn từ phổ biến (IDF), lặp lại nhiều lần có giá trị giảm dần (tf saturation, bão hoà tần suất từ), và chunk dài bị phạt (length normalization, chuẩn hoá theo độ dài). Xếp hạng cụ thể: xem [Câu 1–3](quiz.md); phần này giải thích *vì sao mỗi thành phần tồn tại* và đo chúng.

**Toán.** Với truy vấn $q$ và chunk $d$:

$$\text{BM25}(q,d)=\sum_{t\in q}\underbrace{\ln\!\Big(1+\tfrac{N-\text{df}_t+0.5}{\text{df}_t+0.5}\Big)}_{\text{IDF}}\cdot\frac{f_{t,d}\,(k_1+1)}{f_{t,d}+k_1\big(1-b+b\,\tfrac{|d|}{\text{avgdl}}\big)}$$

- $f_{t,d}$: số lần từ $t$ xuất hiện trong $d$; $|d|$: độ dài chunk tính bằng token; avgdl: độ dài trung bình.
- Thành phần thứ hai tăng theo $f$ nhưng tiến tới trần $k_1+1$ (saturation): một từ lặp 50 lần không đáng giá hơn mười lần là bao.
- $b\in[0,1]$ quyết định mức phạt độ dài: $b=0$ không phạt, $b=1$ chuẩn hoá hoàn toàn.
- Hệ số $(k_1+1)$ ở tử là hằng số chung cho mọi từ nên không đổi thứ hạng; tôi đã xác nhận top-5 y hệt khi chia nó ra (đoạn kiểm tra riêng, không nằm trong snippet).

**Code**: `src/ragkit/bm25.py:71-77` (`idf`), `:79-86` (`_length_norms`), `:96-111` (`score_all`). Hai đoạn đầu chỉ dùng công thức, không cần repo; hai đoạn sau đo trên 934 chunk EU.

Bão hoà tần suất: hệ số $f(k_1+1)/(f+k_1)$ khi độ dài chunk bằng trung bình:

```python
K1_VALUES = [0.9, 1.5, 3.0]


def saturation(frequency, k1):
    # f * (k1 + 1) / (f + k1): tăng theo f nhưng không vượt trần k1 + 1
    return frequency * (k1 + 1) / (frequency + k1)


header = ["f".rjust(3)]
for k1 in K1_VALUES:
    header.append(("k1=" + str(k1)).rjust(8))
print(" ".join(header))

for frequency in (1, 2, 5, 10, 50):
    row = [str(frequency).rjust(3)]
    for k1 in K1_VALUES:
        row.append(f"{saturation(frequency, k1):.3f}".rjust(8))
    print(" ".join(row))

print("limit k1+1:", [k1 + 1 for k1 in K1_VALUES])
```

Kết quả:

```
  f   k1=0.9   k1=1.5   k1=3.0
  1    1.000    1.000    1.000
  2    1.310    1.429    1.600
  5    1.610    1.923    2.500
 10    1.743    2.174    3.077
 50    1.866    2.427    3.774
limit k1+1: [1.9, 2.5, 4.0]
```

Phạt độ dài: đóng góp của MỘT lần khớp ($f=1$) khi chunk dài 0,5 / 1 / 2 / 4 lần trung bình:

```python
K1 = 1.5
LENGTH_B = 0.75


def one_occurrence_score(length_ratio):
    # tf = 1; length_ratio = độ dài chunk / độ dài trung bình
    length_norm = 1 - LENGTH_B + LENGTH_B * length_ratio
    return (K1 + 1) / (1 + K1 * length_norm)


print("chunk length vs average -> score of ONE occurrence (k1=1.5, b=0.75)")
for length_ratio in (0.5, 1, 2, 4):
    print(str(length_ratio).rjust(4) + "x", f"{one_occurrence_score(length_ratio):.3f}")
```

Kết quả:

```
chunk length vs average -> score of ONE occurrence (k1=1.5, b=0.75)
 0.5x 1.290
   1x 1.000
   2x 0.690
   4x 0.426
```

IDF của repo so với công thức cổ điển, trên 934 chunk:

```python
import math

from ragkit.bm25 import BM25Index

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
bm25 = BM25Index()
bm25.add(chunks)
print("N =", len(chunks), "chunks, avgdl =", round(bm25.avgdl, 1), "tokens")


def classic_idf(df, n_chunks):
    if df == 0:
        return float("nan")  # công thức cổ điển không định nghĩa khi từ chưa xuất hiện
    return math.log((n_chunks - df + 0.5) / (df + 0.5))


print("term".ljust(14), "df".rjust(4), "ragkit-idf".rjust(11), "classic-idf".rjust(12))
for term in ("the", "shall", "of", "tso", "redispatching", "unbundling", "sodium"):
    df = bm25.df.get(term, 0)
    ragkit_idf = f"{bm25.idf(term):.3f}"
    classic = f"{classic_idf(df, len(chunks)):.3f}"
    print(term.ljust(14), str(df).rjust(4), ragkit_idf.rjust(11), classic.rjust(12))
```

Kết quả:

```
N = 934 chunks, avgdl = 59.3 tokens
term             df  ragkit-idf  classic-idf
the             892       0.047       -3.045
shall           649       0.364       -0.822
of              810       0.143       -1.873
tso             162       1.750        1.559
redispatching    31       3.391        3.356
unbundling        3       5.588        5.584
sodium            0       0.000          nan
```

Đoạn sau chạy tiếp ngay sau đoạn trên (dùng lại `bm25`): truy vấn có từ lặp.

```python
single = bm25.score_all("tso").max()
doubled = bm25.score_all("tso tso").max()

print('best score of "tso"    :', f"{single:.3f}")
print('best score of "tso tso":', f"{doubled:.3f}")
```

Kết quả:

```
best score of "tso"    : 3.638
best score of "tso tso": 7.276
```


Đọc kết quả:

- **Saturation.** Ở $f=1$ hệ số luôn bằng 1 bất kể $k_1$; ở $f=10$ là 1,743 / 2,174 / 3,077 cho $k_1$ = 0,9 / 1,5 / 3,0. $k_1$ nhỏ bão hoà nhanh: lần lặp thứ hai đã đáng giá ít hơn. Trần chính xác là $k_1+1$.
- **Length.** Cùng một lần khớp, chunk dài gấp đôi trung bình chỉ đóng góp 0,69 so với 1,00, gấp bốn lần chỉ 0,426, còn chunk ngắn một nửa được 1,29. Đây là lý do chunk ngắn, tập trung thường thắng chunk dài chỉ lướt qua từ khoá.
- **IDF.** `the` xuất hiện trong 892 trong 934 chunk: IDF cổ điển $\ln\frac{N-\text{df}+0.5}{\text{df}+0.5}$ cho **−3,045** (âm: từ phổ biến bị trừ điểm), còn công thức +1 của ragkit cho 0,047 (gần 0, không âm). Từ hiếm như `unbundling` (df = 3) hai cách gần như trùng (5,588 so với 5,584): chỉ từ phổ biến khác nhau. Từ chưa từng xuất hiện (`sodium`) cho 0 và bị bỏ qua (`bm25.py:104-105`).
- **Từ lặp trong truy vấn được đếm hai lần**: điểm của `"tso tso"` (7,276) đúng gấp đôi `"tso"` (3,638), vì vòng lặp `for term in self.analyzer(query)` ở `bm25.py:103` không loại trùng. Đúng với cách Okapi cổ điển; bạn cần biết khi truy vấn được sinh tự động (ví dụ HyDE, mở rộng truy vấn).

**Biến thể "Lucene" so với ragkit.** Repo so BM25 của mình với Pyserini (Lucene) và khớp trong phạm vi 0,007 nDCG@10 trên cả sáu bộ BEIR (README). Hai bên có **cùng công thức**; khác biệt nằm ở: bộ phân tích từ (analyzer: ragkit mặc định chỉ tách `[a-z0-9]+`, Lucene thêm 33 stop word và Porter stemmer, `src/ragkit/analysis.py:84` `lucene_english`), tham số (ragkit $k_1=1.5, b=0.75$; Anserini $k_1=0.9, b=0.4$) và cách mã hoá độ dài mất mát một byte (`analysis.py:292` `lucene_length`). Bậc thang L0–L5 của `docs/sota-runs/beir_ladder_*.txt` tách từng khác biệt. Chạy lại cho SciFact. Đoạn đầu nạp dữ liệu và định nghĩa hàm đo:

```python
from pathlib import Path

import numpy as np

from ragkit.beir import FlatBM25, load_beir, ndcg_cut, recall_at

data = load_beir("scifact", Path("data/raw/beir"), download=False)


def evaluate(searcher):
    ndcg_scores = []
    recall_scores = []
    for query_id, text in data.queries.items():
        hits = searcher.search(text, 100, exclude_id=query_id)
        ranked = [doc_id for doc_id, _ in hits]
        ndcg_scores.append(ndcg_cut(ranked, data.qrels[query_id]))
        recall_scores.append(recall_at(ranked, data.qrels[query_id]))
    return np.mean(ndcg_scores), np.mean(recall_scores)


print("scifact:", len(data.doc_ids), "documents,", len(data.queries), "queries")
```

Kết quả:

```
scifact: 300 queries
```

Đoạn sau chạy tiếp ngay sau đoạn trên (dùng lại `data` và `evaluate`): từng bậc thang L0, L3, L4, L5:

```python
from ragkit.analysis import lucene_english, lucene_length

ladder = {
    "L0 ragkit default: [a-z0-9]+ tokens, k1 1.5, b .75": dict(k1=1.5, b=0.75),
    "L3 + stop words + Porter stemmer (k1 1.5, b .75)": dict(
        k1=1.5, b=0.75, analyzer=lucene_english
    ),
    "L4 Anserini params k1 .9, b .4": dict(k1=0.9, b=0.4, analyzer=lucene_english),
    "L5 + Lucene lossy length norm": dict(
        k1=0.9, b=0.4, analyzer=lucene_english, length_fn=lucene_length
    ),
}

for name, settings in ladder.items():
    ndcg, recall = evaluate(FlatBM25(data, **settings))
    print(name.ljust(55), f"nDCG@10 {ndcg:.3f}", f"Recall@100 {recall:.3f}")
```

Kết quả:

```
L0 ragkit default: [a-z0-9]+ tokens, k1 1.5, b .75      nDCG@10 0.664 Recall@100 0.886
L3 + stop words + Porter stemmer (k1 1.5, b .75)        nDCG@10 0.688 Recall@100 0.928
L4 Anserini params k1 .9, b .4                          nDCG@10 0.678 Recall@100 0.925
L5 + Lucene lossy length norm                           nDCG@10 0.679 Recall@100 0.925
```

L5 = 0,679 trùng với Pyserini (README). **Đòn bẩy chính là Porter stemmer** (đưa các dạng từ về gốc: "regulating/regulated" → "regul"): +0,024 nDCG@10 và +0,042 Recall@100 trên SciFact (README: +0,01 tới +0,06 tuỳ bộ). Tham số Anserini ($k_1=0.9, b=0.4$) trên SciFact **thấp hơn** 0,010 so với 1,5/0,75 khi đã có stemming (0,678 so với 0,688); README ghi trên ArguAna chênh −0,089. Bài học: tham số "chuẩn" của một hệ thống chỉ chuẩn trong hệ đó.

**Khi nào hỏng / đánh đổi.** BM25 không hiểu nghĩa. Chẩn đoán lỗi truy hồi trên các bộ giữ lại (`docs/sota-runs/retrieval_miss_diagnosis.txt`): 29 trong 31 câu hụt là **khác từ vựng**; bốn cách sửa thử qua đều không được chấp nhận theo luật quyết định đăng ký trước (chi tiết trong tài liệu đó). Chuyện này nối sang phần 5.

**Tự kiểm tra.** Nếu bạn bật stemming nhưng quên bật nó ở phía câu hỏi (chỉ chỉ mục dùng analyzer mới), điều gì xảy ra với điểm? Gợi ý: nhìn `score_all` dùng `self.analyzer(query)` hai phía như thế nào.

---

## 5. Truy hồi dày (dense): embedding, cosine, và vì sao nó thắng ở nghĩa, thua ở từ hiếm

**Ý tưởng.** Một *embedding* là vector số biểu diễn nghĩa của một đoạn văn: hai đoạn gần nghĩa có vector gần nhau. Truy hồi dày mã hoá cả câu hỏi và mọi chunk, rồi lấy chunk có vector gần câu hỏi nhất. Điều BM25 không làm được: khớp *nghĩa* khi không trùng *chữ*.

**Toán.** Độ tương đồng cosine $\cos(u,v)=\dfrac{u\cdot v}{\|u\|\,\|v\|}$. Vì repo L2-chuẩn hoá mọi vector, tích vô hướng chính là cosine. Chỉ mục dày là một ma trận $M\in\mathbb{R}^{N\times d}$ và truy hồi là `M @ q` rồi lấy top-k.

**Hai embedder trong repo.**

| | `HashingEmbedder` | bge-small (`BAAI/bge-small-en-v1.5`) |
|---|---|---|
| File | `src/ragkit/embed.py:39` | `src/ragkit/neural.py:77` `SentenceEmbedder`, `:144` `bge_small` |
| Cách làm | n-gram ký tự 3–5, băm vào 512 ô, trọng số TF-IDF, L2 | Mạng transformer đã huấn luyện, 384 chiều |
| Có hiểu nghĩa? | Không: chỉ trùng chuỗi ký tự | Có, học từ dữ liệu |
| Offline hoàn toàn | Có | Cần mô hình cục bộ |

bge cần một *query instruction*: câu hỏi phải có tiền tố `'Represent this sentence for searching relevant passages: '` (`neural.py:29` `BGE_QUERY_INSTRUCTION`) còn chunk thì không. Embedding bất đối xứng: câu hỏi ngắn và đoạn trả lời dài là hai loại văn bản khác nhau.

**Code (chạy lại).** Cosine của một câu hỏi với ba đoạn tự soạn (một diễn đạt khác nghĩa-đúng, một mồi nhử trùng chữ nhưng sai nghĩa, một đoạn không liên quan). Bước 1: nạp kho và chuẩn bị hai embedder (in ra kích thước ma trận chunk):

```python
# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)
from ragkit.embed import HashingEmbedder
from ragkit.neural import bge_small

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
texts = [chunk.text for chunk in chunks]

hashing = HashingEmbedder(dim=512)
hashing.fit(texts)
bge = bge_small()

print("hashing matrix:", hashing.embed(texts).shape)
print("bge matrix    :", bge.embed(texts).shape)
```

Kết quả:

```
hashing matrix: (934, 512)
bge matrix    : (934, 384)
```

Bước 2 chạy tiếp ngay sau bước 1 (dùng lại `hashing` và `bge`): cosine của câu hỏi với ba đoạn:

```python
query = "Who must tell the network operator before going offline?"
candidates = {
    "paraphrase (same meaning)": "A generating facility owner shall notify the TSO prior to disconnecting the unit from the grid.",
    "lexical decoy (shared words)": "Network operators who tell consumers about tariffs must publish who the network operator is, before offline billing starts.",
    "unrelated": "The Agency shall publish its annual work programme on its website.",
}

query_hashing = hashing.embed([query])[0]
query_bge_instruction = bge.embed_query(query)  # có tiền tố hướng dẫn của bge
query_bge_plain = bge.embed([query])[0]  # không có tiền tố

print("passage".ljust(30), "hashing".ljust(9), "bge+instr".ljust(11), "bge plain")
for name, passage in candidates.items():
    hashing_score = query_hashing @ hashing.embed([passage])[0]
    instruction_score = query_bge_instruction @ bge.embed([passage])[0]
    plain_score = query_bge_plain @ bge.embed([passage])[0]
    print(
        name.ljust(30),
        f"{hashing_score:.3f}".ljust(9),
        f"{instruction_score:.3f}".ljust(11),
        f"{plain_score:.3f}",
    )
```

Kết quả:

```
passage                        hashing   bge+instr   bge plain
paraphrase (same meaning)      0.361     0.663       0.686
lexical decoy (shared words)   0.654     0.779       0.759
unrelated                      0.301     0.454       0.477
```

Ba điều đọc ra:

1. `HashingEmbedder` bị mồi nhử đánh lừa rõ nhất: đoạn trùng chữ (0,654) vượt xa đoạn đúng nghĩa (0,361). Nó đo trùng ký tự, không phải nghĩa.
2. **bge cũng chọn mồi nhử** (0,779 so với 0,663), nhưng khoảng cách với đoạn không liên quan lớn hơn nhiều. Nghĩa là mô hình dày không phải phép màu: nó học tương quan chủ đề, và câu mồi nhử chứa nhiều từ cùng chủ đề. Mẫu ba câu này không thay thế phép đo trên kho thật ở bên dưới.
3. Cosine của bge bị nén vào dải hẹp (0,45 tới 0,78): ngay cả đoạn không liên quan được 0,454. Con số tuyệt đối không có ý nghĩa gắn trực tiếp với "liên quan"; đây là gốc của phần 6 (điểm không so sánh được).

**Đo trên kho EU (42 câu gốc, chạy lại)**, top-10 chunk gộp về điều. Bước 1: dựng ba hệ thống (BM25, hashing, bge):

```python
from ragkit.bm25 import BM25Index

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)
from ragkit.embed import HashingEmbedder
from ragkit.neural import bge_small

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
texts = [chunk.text for chunk in chunks]

bm25 = BM25Index()
bm25.add(chunks)
hashing = HashingEmbedder(dim=512)
hashing.fit(texts)
hashing_matrix = hashing.embed(texts)
bge = bge_small()
bge_matrix = bge.embed(texts)

print("chunks:", len(chunks), "| hashing:", hashing_matrix.shape, "| bge:", bge_matrix.shape)
```

Kết quả:

```
chunks: 934 | hashing: (934, 512) | bge: (934, 384)
```

Bước 2 chạy tiếp ngay sau bước 1: hàm `rank_articles` (top-10 chunk gộp về điều) và top-3 điều của một câu hỏi để thấy cách dùng:

```python
import numpy as np


def rank_articles(system, query):
    if system == "bm25":
        scores = bm25.score_all(query)
    elif system == "hashing":
        scores = hashing_matrix @ hashing.embed([query])[0]
    else:
        scores = bge_matrix @ bge.embed_query(query)
    best_chunks = np.argsort(-scores, kind="stable")[:10]
    # top-10 chunk -> các điều khác nhau, giữ thứ tự xuất hiện đầu tiên
    return list(dict.fromkeys(chunks[i].doc_id for i in best_chunks))


query = "Who must tell the network operator before going offline?"
for system in ("bm25", "hashing", "bge-small"):
    print(system.ljust(10), rank_articles(system, query)[:3])
```

Kết quả:

```
bm25       ['reg_2019_943_art2', 'dir_2019_944_art16', 'reg_2019_943_art15']
hashing    ['reg_2019_943_art18', 'dir_2019_944_art16', 'reg_2019_943_art2']
bge-small  ['reg_2019_943_art42', 'reg_2019_943_art16', 'dir_2019_944_art32']
```

Bước 3 chạy tiếp ngay sau bước 2 (dùng lại `rank_articles`): Recall@5 và MRR trên 42 câu:

```python
# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_QA_PATH, _read_jsonl as read_jsonl
from ragkit.eval import mrr, recall_at_k
from ragkit.lexical import questions_from_records

questions = questions_from_records(read_jsonl(EU_QA_PATH))
systems = ["bm25", "hashing", "bge-small"]
recall5 = {}
reciprocal_rank = {}

for system in systems:
    rankings = [rank_articles(system, question.text) for question in questions]
    recall5[system] = [
        recall_at_k(ranking, question.relevant, 5) for ranking, question in zip(rankings, questions)
    ]
    reciprocal_rank[system] = [
        mrr(ranking, question.relevant) for ranking, question in zip(rankings, questions)
    ]

print("system".ljust(10), "R@5  ", "MRR")
for system in systems:
    print(
        system.ljust(10),
        f"{np.mean(recall5[system]):.3f}",
        f"{np.mean(reciprocal_rank[system]):.3f}",
    )
```

Kết quả (đầu ra thật):

```
system     R@5   MRR
bm25       0.857 0.676
hashing    0.619 0.528
bge-small  0.786 0.648
```

Bước 4 chạy tiếp ngay sau bước 3 (dùng lại `questions`, `systems`, `recall5`): Recall@5 theo loại câu hỏi:

```python
print("Recall@5 by question type:")
for question_type in sorted({question.qtype for question in questions}):
    positions = [i for i, question in enumerate(questions) if question.qtype == question_type]
    row = [question_type.ljust(11), "n=" + str(len(positions)).rjust(2)]
    for system in systems:
        mean_recall = np.mean([recall5[system][i] for i in positions])
        row.append(system + " " + f"{mean_recall:.3f}")
    print("  ".join(row))
```

Kết quả (đầu ra thật):

```
Recall@5 by question type:
direct       n=17  bm25 1.000  hashing 0.853  bge-small 0.941
multi-hop    n= 8  bm25 0.750  hashing 0.688  bge-small 0.750
paraphrase   n=17  bm25 0.765  hashing 0.353  bge-small 0.647
```

Khớp `docs/sota-runs/neural_eu.txt` (dense 0,786 / 0,648 trên 42 câu gốc). **Điều này trái trực giác và cần nói thẳng**: trên 42 câu gốc BM25 thắng cả bge, kể cả loại paraphrase (0,765 so với 0,647). `[INFERENCE]` về lý do: bộ 42 câu được viết khi tác giả đã biết văn bản điều luật, nên câu "diễn đạt khác" vẫn giữ nhiều thuật ngữ pháp lý riêng (TSO, redispatching) mà BM25 bắt rất tốt; repo không kiểm tra giả thuyết này trực tiếp, nhưng nó phù hợp với bộ không-từ-khoá bên dưới. Dense thắng ở nơi từ vựng **thực sự** khác:

- Bộ *không từ khoá* 49 câu (`docs/sota-runs/neural_eu.txt`, số ghi lúc chấm): Recall@5 BM25 0,347 [0,204, 0,490] so với dense 0,490 [0,367, 0,633]; hiệu ghép cặp +0,143 [−0,041, +0,306] (khoảng tin cậy chứa 0: xu hướng, chưa phải bằng chứng). Sau đó chữ câu Q46 được sửa (phần 8, mục tiền tố ngữ cảnh), nên chạy lại BM25 trên bộ đã sửa cho 0,367; các số neural chưa chạy lại.
- Tập giữ lại gộp 117 câu: BM25 0,679 → dense 0,774, ghép cặp +0,094 [+0,017, +0,171].
- Trên BEIR (bốn bộ SciFact/NFCorpus/FiQA/ArguAna), bge-small trung bình nDCG@10 **0,517** (MTEB công bố 0,516) so với BM25-Lucene **0,409**; hiệu ghép cặp +0,107 [+0,095, +0,120]. Từng bộ: SciFact 0,713 (MTEB 0,7127), NFCorpus 0,344 (0,3426), FiQA 0,403 (0,4034), ArguAna 0,606 (0,6035). Tái lập MTEB trong 0,003 là bằng chứng rằng *pipeline nhúng của repo đúng*, không phải bằng chứng rằng dense tốt hơn trên mọi kho. (README; tôi chạy lại SciFact: 0,7127.)

**Khi nào hỏng: từ hiếm.** Thử với từ viết tắt hiếm trong kho (xuất hiện trong 1 tới 3 chunk). Bước 1: tìm chúng:

```python
import re

from ragkit.bm25 import BM25Index

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
texts = [chunk.text for chunk in chunks]
bm25 = BM25Index()
bm25.add(chunks)

all_acronyms = set()
for text in texts:
    all_acronyms.update(re.findall(r"\b[A-Z]{2,5}\b", text))

# từ viết tắt hiếm: chỉ nằm trong 1 tới 3 chunk
rare = [name for name in sorted(all_acronyms) if 1 <= bm25.df.get(name.lower(), 0) <= 3]
print("rare acronyms (df 1-3 chunks):", len(rare), rare)
```

Kết quả:

```
rare acronyms (df 1-3 chunks): 16 ['AC', 'ACE', 'BRP', 'CEE', 'DC', 'FCP', 'FSM', 'LFSM', 'NEMO', 'NWE', 'RRP', 'SEE', 'SGU', 'UIOSI', 'VIII', 'XI']
```

Bước 2 chạy tiếp ngay sau bước 1 (dùng lại `texts`): nhúng cả kho bằng hai embedder:

```python
from ragkit.embed import HashingEmbedder
from ragkit.neural import bge_small

hashing = HashingEmbedder(dim=512)
hashing.fit(texts)
hashing_matrix = hashing.embed(texts)
bge = bge_small()
bge_matrix = bge.embed(texts)

print("hashing:", hashing_matrix.shape, "| bge:", bge_matrix.shape)
```

Kết quả:

```
hashing: (934, 512) | bge: (934, 384)
```

Bước 3 chạy tiếp ngay sau bước 2 (dùng lại `bm25`, `rare` và hai ma trận): truy vấn chỉ là từ viết tắt, đếm có nằm trong top-5 chunk:

```python
import numpy as np


def hashing_scores(query):
    return hashing_matrix @ hashing.embed([query])[0]


def bge_scores(query):
    return bge_matrix @ bge.embed_query(query)


def in_top5(scores, acronym):
    top5 = np.argsort(-scores)[:5]
    return any(re.search(rf"\b{acronym}\b", texts[i]) for i in top5)


scorers = {"bm25": bm25.score_all, "hashing": hashing_scores, "bge": bge_scores}
for name, scorer in scorers.items():
    found = [acronym for acronym in rare if in_top5(scorer(acronym), acronym)]
    missed = [acronym for acronym in rare if acronym not in found]
    print(name.ljust(8), "hit@5:", f"{len(found)}/{len(rare)}", "| misses:", missed)
```

Kết quả:

```
bm25     hit@5: 16/16 | misses: []
hashing  hit@5: 4/16 | misses: ['AC', 'ACE', 'CEE', 'DC', 'FCP', 'FSM', 'LFSM', 'NEMO', 'NWE', 'SGU', 'UIOSI', 'XI']
bge      hit@5: 8/16 | misses: ['AC', 'FCP', 'FSM', 'LFSM', 'RRP', 'SEE', 'VIII', 'XI']
```

(Đây là phép thử đồ chơi của riêng tôi, không nằm trong README: chọn token viết hoa 2–5 chữ có `bm.df` từ 1 tới 3, gồm cả số La Mã như `VIII`, `XI`; truy vấn bằng đúng token; đếm top-5 chunk có chứa nó.) BM25 16/16; bge 8/16: bge hụt `AC`, `FCP`, `FSM`, `LFSM`, `RRP`, `SEE`, `VIII`, `XI`. `[INFERENCE]`: các token ngắn, mơ hồ hoặc không mang nghĩa tự thân khó có biểu diễn nghĩa tốt, còn BM25 chỉ cần khớp chuỗi; repo không phân tích từng ca. Truy vấn mà nghĩa nằm trong **một ký hiệu cụ thể** (tên riêng, mã, số điều) là chỗ dense yếu. Hai thế mạnh bổ sung nhau, nên phần 6 gộp chúng.

**Một điều khác về dense:** HyDE (sinh một tài liệu giả định rồi nhúng) dạng *khuôn mẫu* làm hại: dense Recall@5 còn 0,298 (README, mục EU eval). Thử nghiệm đó không dùng LLM sinh, nên không kết luận cho HyDE thật.

**Tự kiểm tra.** Vì sao cosine của đoạn "không liên quan" với bge là 0,454 chứ không gần 0? Điều đó nói gì về việc đặt một ngưỡng cosine tuyệt đối để từ chối trả lời?

---

## 6. Fusion: RRF so với convex combination, và vì sao điểm không so sánh được

**Ý tưởng.** BM25 và dense mắc các lỗi khác nhau (phần 4–5). Hybrid gộp hai danh sách để lấy phần mạnh của mỗi bên. Vấn đề: **điểm của hai hệ thống ở hai thang đo khác nhau**, không thể cộng thẳng.

Cùng một câu hỏi, điểm top-20 của ba hệ thống (đầu ra thật):

```python
from ragkit.bm25 import BM25Index

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)
from ragkit.dense import DenseIndex
from ragkit.embed import HashingEmbedder
from ragkit.neural import bge_small

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
bm25 = BM25Index()
bm25.add(chunks)
hashing_index = DenseIndex(HashingEmbedder(dim=512))
hashing_index.add(chunks)
bge = bge_small()
bge_matrix = bge.embed([chunk.text for chunk in chunks])

print("chunks:", len(chunks), "| bge matrix:", bge_matrix.shape)
```

```
chunks: 934 | bge matrix: (934, 384)
```

Đoạn sau chạy tiếp ngay sau đoạn trên: điểm top-20 của ba hệ thống cho cùng một câu hỏi:

```python
query = "When may non-market-based redispatching of generation, energy storage and demand response be used?"
bm25_scores = [score for _, score in bm25.search(query, 20)]
hashing_scores = [score for _, score in hashing_index.search(query, 20)]
bge_scores = sorted((bge_matrix @ bge.embed_query(query)).tolist(), reverse=True)[:20]


def show(name, scores):
    print(
        name.ljust(10), [round(score, 3) for score in scores[:5]], "... 20th", round(scores[19], 3)
    )


show("BM25", bm25_scores)
show("hashing", hashing_scores)
show("bge-small", bge_scores)
```

```
BM25       [37.542, 31.522, 27.833, 23.1, 22.594] ... 20th 15.775
hashing    [0.758, 0.707, 0.694, 0.681, 0.654] ... 20th 0.618
bge-small  [0.812, 0.8, 0.776, 0.743, 0.74] ... 20th 0.667
```

BM25 không bị chặn trên (tăng theo độ dài truy vấn và IDF), còn cosine bị kẹp trong [−1, 1] và thực tế trong dải rất hẹp. Cộng 37,54 với 0,812 là vô nghĩa.

Hai cách giải trong `src/ragkit/hybrid.py` (và bản neural ở `src/ragkit/neural.py:188` `rrf_fuse`, `:205` `convex_fuse`):

**RRF (Reciprocal Rank Fusion, gộp theo thứ hạng):** bỏ điểm, chỉ dùng thứ hạng.

$$\text{RRF}(d)=\sum_{r\in\text{rankings}}\frac{1}{k+\text{rank}_r(d)},\quad k=60$$

Ưu điểm: không cần chuẩn hoá, không có tham số điều chỉnh theo dữ liệu. Nhược điểm: bỏ thông tin về *mức độ* hơn kém (hạng 1 với điểm cách xa hạng 2 vẫn chỉ hơn một bậc). Nguồn gốc: Cormack et al., SIGIR 2009 (`docs/techniques/rag.md`). Câu hỏi RRF cụ thể: [Câu 5](quiz.md).

**Convex combination:** chuẩn hoá min-max từng danh sách về [0,1] rồi lấy $\alpha\,s_{\text{bm25}}+(1-\alpha)\,s_{\text{dense}}$ (`hybrid.py:33` `_min_max_normalize`, `:48` `weighted_fusion`). Giữ được thông tin về mức độ, nhưng $\alpha$ phải chọn trên dữ liệu và min-max rất nhạy với **điểm ngoại lai**. Một bản toy dùng chính hàm của repo:

```python
from ragkit.chunking import Chunk
from ragkit.hybrid import rrf, weighted_fusion


def make_chunk(chunk_id):
    # chunk rỗng: fusion chỉ cần id để nhận biết
    return Chunk(chunk_id, chunk_id, "", 0, 0)


# BM25: x là điểm ngoại lai rất lớn
bm25_list = [
    (make_chunk("x"), 30.0),
    (make_chunk("y"), 10.2),
    (make_chunk("z"), 10.0),
    (make_chunk("w"), 9.8),
]
# dense: x đứng CUỐI
dense_list = [
    (make_chunk("z"), 0.80),
    (make_chunk("y"), 0.79),
    (make_chunk("w"), 0.70),
    (make_chunk("x"), 0.30),
]

convex = weighted_fusion(bm25_list, dense_list, 0.5)
reciprocal_rank = rrf([bm25_list, dense_list])

print("BM25 order  :", [chunk.id for chunk, _ in bm25_list])
print("dense order :", [chunk.id for chunk, _ in dense_list])
print("convex a=.5 :", [(chunk.id, round(score, 4)) for chunk, score in convex])
print("RRF k=60    :", [(chunk.id, round(score, 5)) for chunk, score in reciprocal_rank])
```

```
BM25 order  : ['x', 'y', 'z', 'w']
dense order : ['z', 'y', 'w', 'x']
convex a=.5 : [('z', 0.505), ('x', 0.5), ('y', 0.4999), ('w', 0.4)]
RRF k=60    : [('z', 0.03227), ('y', 0.03226), ('x', 0.03202), ('w', 0.0315)]
```

`x` bị dense xếp **cuối**, nhưng BM25 cho nó điểm vọt lên 30. Min-max biến điểm đó thành 1,0 ở phía BM25, nên convex coi `x` (cuối ở dense) ngang `y` (hạng 2 ở *cả hai* danh sách): 0,5000 so với 0,4999, thậm chí xếp `x` trên `y`. RRF xếp `y` trên `x` vì chỉ nhìn thứ hạng và `y` nhất quán ở cả hai bảng. Toy này cố ý cực đoan và chênh lệch chỉ 0,0001, nên nó minh hoạ *cơ chế* (một giá trị ngoại lai đủ làm min-max nghiêng cán cân), không nói gì về tần suất. Mỗi cách có tình huống thua: RRF bỏ mất độ lớn khoảng cách thật; convex thua khi có ngoại lai.

Mã chạy lại hai bộ BEIR bằng chính hàm của repo (`cache_dir` là bản sao ngoài repo của cache embedding để không ghi vào `data/raw/emb`):

```python
from pathlib import Path

import numpy as np

from ragkit.neuralbench import run_beir_neural

beir_dir = Path("data/raw/beir")
embedding_cache = Path("/tmp/ragkit_emb")  # bản sao ngoài repo, để không ghi vào data/raw/emb

for dataset in ("scifact", "arguana"):
    run = run_beir_neural(dataset, beir_dir, "hybrid", cache_dir=embedding_cache, download=False)
    print(
        dataset,
        ":",
        len(run.data.queries),
        "queries,",
        len(run.data.doc_ids),
        "docs, alpha =",
        run.alpha,
    )
    for system, result in run.results.items():
        ndcg = np.mean(result.ndcg)
        recall = np.mean(result.recall)
        print("  ", system.ljust(14), f"nDCG@10 {ndcg:.4f}", f"Recall@100 {recall:.3f}")
```

```
scifact : 300 queries, 5183 docs, alpha = 0.4
   bm25           nDCG@10 0.6776 Recall@100 0.925
   dense          nDCG@10 0.7127 Recall@100 0.942
   dense-e5       nDCG@10 0.6875 Recall@100 0.928
   hybrid         nDCG@10 0.7271 Recall@100 0.968
   hybrid-convex  nDCG@10 0.7344 Recall@100 0.967
arguana : 1406 queries, 8674 docs, alpha = None
   bm25           nDCG@10 0.4041 Recall@100 0.933
   dense          nDCG@10 0.6061 Recall@100 0.988
   dense-e5       nDCG@10 0.4198 Recall@100 0.924
   hybrid         nDCG@10 0.5348 Recall@100 0.986
```

**Số đo (chạy lại bằng `ragkit.neuralbench.run_beir_neural`, nDCG@10):**

| Bộ | BM25 | Dense bge | Hybrid RRF | Hybrid convex (α=0,4 trên dev) |
|---|---|---|---|---|
| SciFact | 0,6776 | 0,7127 | 0,7271 | 0,7344 |
| ArguAna | 0,4041 | 0,6061 | 0,5348 | không báo cáo (`run.alpha = None`) |

SciFact: hybrid thắng cả hai thành phần (và Recall@100 lên 0,968 so với 0,942 của dense). ArguAna: **hybrid (0,535) thua dense một mình (0,606)** vì BM25 yếu (0,404) kéo xuống; RRF cho hai danh sách trọng số bằng nhau dù một bên kém. Trung bình bốn bộ BEIR, hybrid RRF 0,496 thấp hơn dense 0,517 (README; trên FiQA 0,361 và ArguAna 0,535 hybrid hại). Trên kho EU (tập giữ lại gộp 117 câu): hybrid RRF Recall@5 0,774, MRR hiệu ghép cặp so với BM25 +0,059 [+0,010, +0,110], nên được "khuyến nghị" theo luật quyết định, trong khi dense riêng (+0,057 [−0,009, +0,123]) thì không: hai điểm ước lượng gần như bằng nhau, khoảng tin cậy mới là thứ quyết định (`docs/sota-runs/neural_eu.txt`).

**Khi nào hỏng / đánh đổi.** Hybrid không phải luôn có lợi: nó cần hai thành phần *cùng đủ tốt*. Nếu một thành phần yếu hơn hẳn, RRF kéo trung bình xuống (ArguAna). Convex với $\alpha$ chọn trên dev thắng hơn trên SciFact nhưng $\alpha=0,6$ trên tập EU dev 42 câu và $0,4$ trên SciFact: tham số không chuyển giao giữa các kho.

**Tự kiểm tra.** Cho BM25 và dense hai danh sách top-10 *giống hệt nhau* về thứ tự. RRF và convex cho kết quả khác nhau không? Nếu hai danh sách chỉ khác nhau một vị trí ở hạng 3 và 4, bên nào nhạy hơn?

---

## 7. Reranking: bi-encoder so với cross-encoder, độ sâu, và bộ rerank từ vựng làm hại

**Ý tưởng.** Hai kiểu mô hình chấm điểm cặp (câu hỏi, đoạn):

| | Bi-encoder (phần 5) | Cross-encoder |
|---|---|---|
| Cách chấm | Mã hoá câu hỏi và đoạn **riêng**, so cosine | Đưa **cả cặp** vào một mạng, ra một điểm |
| Tính trước được? | Có: ma trận chunk tính một lần | Không: phải chạy mạng cho mỗi cặp |
| Chính xác | Thấp hơn: nén cả đoạn vào một vector | Cao hơn: mạng nhìn từng từ câu hỏi cạnh từng từ đoạn |
| Dùng ở đâu | Tầng 1 (tìm trong cả kho) | Tầng 2 (chấm lại vài chục ứng viên) |

Vì thế phễu có tầng rerank: chi phí cross-encoder tỉ lệ với số ứng viên (depth), nên chỉ chạy trên top-$D$ của tầng 1. Cross-encoder của repo là `cross-encoder/ms-marco-MiniLM-L-6-v2` (`src/ragkit/modelsignals.py:34` `CE_MODEL`, bọc bởi `CrossEncoderScorer`); phần trộn nằm ở `src/ragkit/neural.py:212` `rerank_head`: sắp xếp lại $D$ ứng viên đầu bằng điểm CE, phần đuôi giữ nguyên thứ tự tầng 1.

**Code (chạy lại).** Với ba câu hỏi mà bge và BM25 bất đồng, xếp hạng điều vàng qua các tầng (CE chạy trên 20 ứng viên đầu của hybrid RRF). Lưu ý cách đo ở đây là: top-100 chunk gộp về điều, nên số hạng khác với giao thức "top-10 chunk" của bảng README (trong đó BM25 hụt top-5):

Bước 1: dựng BM25, bge, cross-encoder và hai hàm lấy top-100 chunk:

```python
import numpy as np

from ragkit.bm25 import BM25Index

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    _chunk_corpus as chunk_corpus,
    _load_documents as load_documents,
)
from ragkit.modelsignals import CrossEncoderScorer
from ragkit.neural import bge_small

articles = load_documents(EU_CORPUS_DIR)
chunks = chunk_corpus(articles, "recursive", 500, 50)
position_of = {chunk.id: i for i, chunk in enumerate(chunks)}
bm25 = BM25Index()
bm25.add(chunks)
bge = bge_small()
bge_matrix = bge.embed([chunk.text for chunk in chunks])
cross_encoder = CrossEncoderScorer()


def bm25_top100(query):
    # trả về (vị trí chunk, điểm), tốt nhất trước
    return [(position_of[chunk.id], score) for chunk, score in bm25.search(query, 100)]


def bge_top100(query):
    scores = bge_matrix @ bge.embed_query(query)
    best = np.argsort(-scores)[:100]
    return [(int(i), float(scores[i])) for i in best]


print("chunks:", len(chunks), "| bge matrix:", bge_matrix.shape)
```

Kết quả:

```
chunks: 934 | bge matrix: (934, 384)
```

Bước 2 chạy tiếp ngay sau bước 1: chọn ba câu hỏi và hai hàm trợ giúp (chunk → điều, hạng của điều vàng):

```python
# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_QA_PATH, _read_jsonl as read_jsonl

PICKS = (
    "May a transmission operator hold back cross-border transfer capacity",
    "By default, how far ahead of delivery may reserve capacity",
    "May a third-party firm that bundles households",
)


def article_ranking(hits):
    # chunk -> điều, giữ thứ tự xuất hiện đầu tiên
    return list(dict.fromkeys(chunks[i].doc_id for i, _ in hits))


def gold_rank(article_ids, gold):
    for position, article_id in enumerate(article_ids, start=1):
        if article_id in gold:
            return position
    return None


picked = [item for item in read_jsonl(EU_QA_PATH) if item["q"].startswith(PICKS)]
print("picked questions:", len(picked))
```

Kết quả:

```
picked questions: 3
```

Bước 3 chạy tiếp ngay sau bước 2: với từng câu hỏi, hạng của điều vàng qua các tầng BM25, bge, hybrid RRF và hybrid + cross-encoder:

```python
from ragkit.neural import rerank_head, rrf_fuse


def rerank_top20(question, fused):
    top20 = fused[:20]
    ce_scores = cross_encoder.score(question, [chunks[i].text for i, _ in top20])
    score_of = {i: score for (i, _), score in zip(top20, ce_scores)}
    return rerank_head(fused, score_of, 20)


for item in picked:
    question = item["q"]
    gold = set(item["relevant_doc_ids"])
    bm25_hits = bm25_top100(question)
    bge_hits = bge_top100(question)
    fused = rrf_fuse([bm25_hits, bge_hits])
    reranked = rerank_top20(question, fused)
    print(question[:70], "... gold =", sorted(gold))
    print(
        "   gold article rank:",
        {
            "bm25": gold_rank(article_ranking(bm25_hits), gold),
            "bge": gold_rank(article_ranking(bge_hits), gold),
            "rrf hybrid": gold_rank(article_ranking(fused), gold),
            "hybrid+ce@20": gold_rank(article_ranking(reranked), gold),
        },
    )
```

Kết quả:

```
May a transmission operator hold back cross-border transfer capacity f ... gold = ['reg_2019_943_art16']
   gold article rank: {'bm25': 10, 'bge': 1, 'rrf hybrid': 3, 'hybrid+ce@20': 1}
May a third-party firm that bundles households' flexible consumption a ... gold = ['dir_2019_944_art17']
   gold article rank: {'bm25': 1, 'bge': 10, 'rrf hybrid': 8, 'hybrid+ce@20': 8}
By default, how far ahead of delivery may reserve capacity be contract ... gold = ['reg_2019_943_art6']
   gold article rank: {'bm25': 12, 'bge': 1, 'rrf hybrid': 5, 'hybrid+ce@20': 2}
```

Bước 4 chạy tiếp ngay sau bước 3 (dùng lại `picked`, `cross_encoder`, `bge`): thời gian chấm 20 cặp của cross-encoder so với một lần mã hoá câu hỏi của bi-encoder:

```python
import time

question = picked[0]["q"]
fused = rrf_fuse([bm25_top100(question), bge_top100(question)])
top20_texts = [chunks[i].text for i, _ in fused[:20]]

start = time.perf_counter()
cross_encoder.score(question, top20_texts)
print("cross-encoder: 20 pairs in", round(time.perf_counter() - start, 3), "s")

start = time.perf_counter()
bge.embed_query(question)
print(
    "bi-encoder   : 1 query in",
    round(time.perf_counter() - start, 3),
    "s (ma trận chunk đã tính sẵn)",
)
```

Kết quả:

```
cross-encoder: 20 pairs in 0.056 s
bi-encoder   : 1 query in 0.007 s (ma trận chunk đã tính sẵn)
```

(Thời gian chạy trên CPU máy này, thay đổi giữa các lần chạy; lần chạy ở trang này cho 0,056 giây với 20 cặp CE và 0,007 giây với một lần mã hoá bi-encoder, các lần chạy trước của tôi cho CE từ 0,04 tới 0,56 giây. Chỉ dùng chúng để thấy bậc độ lớn: 20 cặp CE là vài phần mười giây trở xuống, một lượt mã hoá câu hỏi của bi-encoder là khoảng 0,01 giây.)

Câu 1 và 3: BM25 xếp điều vàng ở hạng 10 và 12, bge ở hạng 1; hybrid kéo về hạng 3 và 5, CE kéo thêm về 1 và 2. Nhưng **câu 2**: BM25 hạng 1, bge hạng 10, hybrid hạng 8, và CE **không cứu được** (vẫn hạng 8). CE chỉ sắp lại những gì tầng 1 đưa lên; nó không có cách nào "biết" điều BM25 đã thấy nếu hybrid đã chôn điều đó. Ba ví dụ này không phải thống kê, chỉ minh hoạ cơ chế.

**Số đo của dự án.**

- Tập giữ lại gộp 117 câu EU: Recall@5 BM25 0,679 → hybrid 0,774 → hybrid+ce@20 0,816; wrong-act top-1 từ 34 xuống 27 (phần 8 giải thích chỉ số); MRR hiệu ghép cặp hybrid+ce@20 so với BM25 +0,114 [+0,065, +0,166] (`docs/sota-runs/neural_eu.txt`).
- **Độ sâu** $D\in\{20,50,100\}$ (`neural.py:35` `CE_DEPTHS`), hybrid+ce, 117 câu: MRR 0,714 / 0,701 / 0,711, nDCG@10 0,741 / 0,735 / 0,743. Phẳng: sâu hơn không giúp trên kho nhỏ này. Trên BEIR kết quả phụ thuộc bộ dữ liệu: nDCG@10 hybrid+ce@20 so với @100 là SciFact 0,703 so với 0,688, ArguAna 0,453 so với 0,415 (**sâu hơn hại**: ứng viên thêm vào là loại câu hỏi dài, khó với CE huấn luyện trên MS MARCO), FiQA 0,373 so với 0,371, NFCorpus 0,362 so với 0,353 (`docs/sota-runs/neural_beir_*.txt`). Riêng bm25+ce trên FiQA thì sâu hơn *có* giúp (0,302 → 0,346): khi tầng 1 là BM25 yếu (Recall@100 0,538), phải kéo sâu mới có ứng viên.
- **Bộ rerank từ vựng làm hại.** `LexicalReranker` (`src/ragkit/rerank.py:28`: trộn độ phủ từ khoá 0,4, độ sát vị trí 0,3 và BM25 cục bộ 0,3) trên SciFact, đầu ra thật:

```python
from pathlib import Path

import numpy as np

from ragkit.analysis import lucene_english
from ragkit.beir import FlatBM25, Reranked, load_beir, ndcg_cut

# _flat_chunks là hàm nội bộ của ragkit.beir (chưa có bản công khai)
from ragkit.beir import _flat_chunks as flat_chunks
from ragkit.rerank import LexicalReranker

data = load_beir("scifact", Path("data/raw/beir"), download=False)
first_stage = FlatBM25(data, k1=0.9, b=0.4, analyzer=lucene_english)
chunks_by_id = {chunk.id: chunk for chunk in flat_chunks(data)}


def mean_ndcg(searcher):
    scores = []
    for query_id, text in data.queries.items():
        hits = searcher.search(text, 100, exclude_id=query_id)
        ranked = [doc_id for doc_id, _ in hits]
        scores.append(ndcg_cut(ranked, data.qrels[query_id]))
    return np.mean(scores)


print("first stage (BM25-lucene)".ljust(38), f"nDCG@10 {mean_ndcg(first_stage):.3f}")
```

Kết quả:

```
first stage (BM25-lucene)              nDCG@10 0.678
```

Đoạn sau chạy tiếp ngay sau đoạn trên (dùng lại `mean_ndcg`, `first_stage`, `chunks_by_id`): bốn cách trộn trọng số của `LexicalReranker`:

```python
def with_lexical_rerank(**weights):
    reranker = LexicalReranker(k1=0.9, b=0.4, analyzer=lucene_english, **weights)
    return Reranked(first_stage, chunks_by_id, reranker)


variants = {
    "coverage only": dict(weight_coverage=1, weight_proximity=0, weight_bm25=0),
    "proximity only": dict(weight_coverage=0, weight_proximity=1, weight_bm25=0),
    "pool-local BM25 only": dict(weight_coverage=0, weight_proximity=0, weight_bm25=1),
    "default mix .4/.3/.3": dict(),
}

for name, weights in variants.items():
    ndcg = mean_ndcg(with_lexical_rerank(**weights))
    print(("LexicalReranker " + name).ljust(38), f"nDCG@10 {ndcg:.3f}")
```

Kết quả:

```
LexicalReranker coverage only          nDCG@10 0.616
LexicalReranker proximity only         nDCG@10 0.092
LexicalReranker pool-local BM25 only   nDCG@10 0.661
LexicalReranker default mix .4/.3/.3   nDCG@10 0.622
```

Tín hiệu tệ nhất là *proximity* (0,092): gần như ngẫu nhiên. `rerank.py` trả về 1,0 khi chỉ khớp tối đa một từ phân biệt (`if target_distinct <= 1: return 1.0`), tức một chunk chỉ chứa một từ của câu hỏi nhận điểm sát vị trí tối đa. `[INFERENCE]`: đó có thể là nguồn gây nhiễu, repo không cô lập nguyên nhân. Trên sáu bộ BEIR, trung bình lexical rerank 0,399 so với BM25 0,503 (README; khoảng −0,09 tới −0,10). Trên EU 42 câu: Hybrid+Rerank (lexical) Recall@5 0,821 cao hơn hybrid 0,786 nhưng MRR 0,591 *thấp hơn* 0,636. Nghĩa là bộ rerank tự viết sắp lại đầu bảng theo cách xấu đi; cross-encoder huấn luyện thật thì không.

**Khi nào hỏng / đánh đổi.** Rerank là phép toán đắt tăng theo $D$ và theo độ dài chunk (`MAX_SEQ_LENGTH = 512` token, `CE_SLICE = 50` cặp mỗi lượt để giới hạn bộ nhớ). Nó không thể cứu ứng viên chưa vào top-$D$ (Recall@D là trần), và với truy vấn dài kiểu ArguAna thậm chí làm hại. Một bộ rerank chỉ đáng dùng khi bạn *đo* được nó vượt tầng 1 (lexical thì không).

**Tự kiểm tra.** Vì sao đặt $D=100$ thay cho $D=20$ làm *tăng* nDCG@10 trên FiQA khi tầng 1 là BM25, nhưng không tăng khi tầng 1 là hybrid? (Gợi ý: nhìn cột Recall@100.)

---

## 8. Đánh giá truy hồi: Recall, MRR, nDCG, bootstrap ghép cặp, và các bộ bão hoà

**Ý tưởng.** Một con số retrieval chỉ có nghĩa kèm câu hỏi "đo trên cái gì và không chắc chắn bao nhiêu". Phần này gồm: các số đo, khoảng tin cậy, và hai *cái bẫy thiết kế thí nghiệm* mà dự án đã gặp (bộ bão hoà, bộ không có tín hiệu). Recall và MRR cơ bản: xem [Câu 4](quiz.md); so sánh theo cặp: [Câu 9](quiz.md).

**Toán: dẫn xuất DCG.** Một danh sách xếp hạng tốt đặt tài liệu liên quan ở đầu. DCG (discounted cumulative gain) cộng *lợi ích* của mỗi vị trí, giảm dần theo vị trí:

$$\text{DCG@}k=\sum_{i=1}^{k}\frac{\text{gain}(rel_i)}{\log_2(i+1)},\qquad \text{nDCG@}k=\frac{\text{DCG@}k}{\text{IDCG@}k}$$

- Mẫu số $\log_2(i+1)$: hạng 1 → 1; hạng 2 → 0,631; hạng 3 → 0,5; hạng 5 → 0,387; hạng 10 → 0,289. Hạng càng sâu càng ít giá trị, nhưng *mượt*, không đột ngột như MRR (chỉ nhìn hạng đầu).
- IDCG là DCG của thứ tự **lý tưởng** (mọi tài liệu liên quan lên đầu), nên nDCG ∈ [0,1].
- Công thức *gain* có hai quy ước, và repo dùng **cả hai**: `src/ragkit/eval.py:102` `dcg_at_k` dùng $2^{rel}-1$; `src/ragkit/beir.py:168` `ndcg_cut` (khớp `trec_eval`, dùng cho BEIR) dùng *tuyến tính* $rel$. Với nhãn nhị phân (0/1) hai cách trùng nhau; với nhãn nhiều mức chúng khác nhau.

**Code (chạy lại):**

```python
import math

from ragkit.eval import dcg_at_k, mrr, ndcg_at_k, recall_at_k


def discount(rank):
    # hạng càng sâu, mỗi tài liệu liên quan càng đáng giá ít
    return 1 / math.log2(rank + 1)


ranked = [
    "n1",
    "R1",
    "n2",
    "R2",
    "n3",
    "n4",
    "n5",
    "n6",
    "R3",
    "n7",
]  # 3 tài liệu liên quan ở hạng 2, 4, 9
relevant = {"R1", "R2", "R3"}

dcg_by_hand = discount(2) + discount(4) + discount(9)
ideal_by_hand = discount(1) + discount(2) + discount(3)

print("DCG  by hand", f"{dcg_by_hand:.4f}", "| dcg_at_k", f"{dcg_at_k(ranked, relevant, 10):.4f}")
print("IDCG by hand", f"{ideal_by_hand:.4f}")
print(
    "nDCG by hand",
    f"{dcg_by_hand / ideal_by_hand:.4f}",
    "| ndcg_at_k",
    f"{ndcg_at_k(ranked, relevant, 10):.4f}",
)
print("MRR", f"{mrr(ranked, relevant):.3f}")
print(
    "Recall@5",
    f"{recall_at_k(ranked, relevant, 5):.3f}",
    "| Recall@10",
    f"{recall_at_k(ranked, relevant, 10):.3f}",
)
print("discount at ranks 1, 2, 3, 5, 10:", [round(discount(rank), 3) for rank in (1, 2, 3, 5, 10)])
```

```
DCG  by hand 1.3626 | dcg_at_k 1.3626
IDCG by hand 2.1309
nDCG by hand 0.6395 | ndcg_at_k 0.6395
MRR 0.500
Recall@5 0.667 | Recall@10 1.000
discount at ranks 1, 2, 3, 5, 10: [1.0, 0.631, 0.5, 0.387, 0.289]
```

Với nhãn nhiều mức (gain 2 và 1), hai quy ước trong repo cho hai kết quả khác nhau:

```python
from ragkit.beir import ndcg_cut
from ragkit.eval import ndcg_at_k

gains = {"A": 2, "B": 1}  # nhãn nhiều mức: A liên quan hơn B
ranked = ["B", "A"]  # xếp ngược

print("ragkit.eval.ndcg_at_k (gain 2^rel - 1):", f"{ndcg_at_k(ranked, gains, 10):.4f}")
print("beir.ndcg_cut (trec_eval, gain rel)   :", f"{ndcg_cut(ranked, gains, 10):.4f}")
```

```
ragkit.eval.ndcg_at_k (gain 2^rel - 1): 0.7967
beir.ndcg_cut (trec_eval, gain rel)   : 0.8597
```

Tay và code trùng tới 4 chữ số (DCG 1,3626; nDCG 0,6395). Với nhãn nhiều mức, hai quy ước cho 0,797 so với 0,860: **đừng so nDCG giữa hai báo cáo mà không biết quy ước gain**. Dự án vì thế dùng `ndcg_cut` (tuyến tính) cho mọi số BEIR để so được với Pyserini (`docs/beir_protocol.md`).

**Bootstrap ghép cặp.** Khoảng tin cậy 95% bằng cách lấy mẫu lại *câu hỏi* với hoàn lại 2.000 lần (`src/ragkit/eval.py:249` `bootstrap_ci`, `:275` `paired_bootstrap_ci`). *Ghép cặp* nghĩa là cùng một mẫu lại áp cho cả hai hệ thống, nên chỉ chênh lệch trên từng câu mới được tính. Chạy lại cho hybrid (hashing) so với BM25 trên 42 câu gốc:

Bước 1: chạy BM25 và hybrid trên 42 câu, lấy Recall@5 của từng câu:

```python
# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import (
    EU_CORPUS_DIR,
    EU_QA_PATH,
    _load_documents as load_documents,
    _read_jsonl as read_jsonl,
)
from ragkit.ctxprefix import bm25_retriever, build_chunks, hybrid_retriever
from ragkit.eval import recall_at_k
from ragkit.lexical import questions_from_records

articles = load_documents(EU_CORPUS_DIR)
questions = questions_from_records(read_jsonl(EU_QA_PATH))
chunks = build_chunks(articles, prefix=False)
search_bm25 = bm25_retriever(chunks)
search_hybrid = hybrid_retriever(chunks)  # BM25 + hashing, gộp bằng RRF

bm25_recalls = [
    recall_at_k(search_bm25(question.text), question.relevant, 5) for question in questions
]
hybrid_recalls = [
    recall_at_k(search_hybrid(question.text), question.relevant, 5) for question in questions
]

print("questions:", len(questions), "| chunks:", len(chunks))
```

Kết quả:

```
questions: 42 | chunks: 934
```

Bước 2 chạy tiếp ngay sau bước 1 (dùng lại `bm25_recalls` và `hybrid_recalls`): khoảng tin cậy và đếm câu thắng / thua / hoà:

```python
from ragkit.eval import bootstrap_ci, paired_bootstrap_ci

mean, low, high = bootstrap_ci(bm25_recalls)
print("BM25   R@5", f"{mean:.3f}", f"[{low:.3f}, {high:.3f}]")
mean, low, high = bootstrap_ci(hybrid_recalls)
print("hybrid R@5", f"{mean:.3f}", f"[{low:.3f}, {high:.3f}]")
diff, low, high = paired_bootstrap_ci(hybrid_recalls, bm25_recalls)
print("paired hybrid-BM25 dR@5", f"{diff:+.3f}", f"[{low:+.3f}, {high:+.3f}]")

pairs = list(zip(hybrid_recalls, bm25_recalls))
hybrid_better = sum(1 for hybrid, bm25 in pairs if hybrid > bm25)
hybrid_worse = sum(1 for hybrid, bm25 in pairs if hybrid < bm25)
ties = len(pairs) - hybrid_better - hybrid_worse
print("better / worse / tied:", hybrid_better, hybrid_worse, ties)
```

Kết quả:

```
BM25   R@5 0.857 [0.750, 0.952]
hybrid R@5 0.786 [0.667, 0.893]
paired hybrid-BM25 dR@5 -0.071 [-0.190, +0.048]
better / worse / tied: 2 5 35
```

Chênh −0,071 nhưng khoảng tin cậy chứa 0, và **35 trong 42 câu hoà**: toàn bộ "bằng chứng" nằm ở 7 câu (2 tốt hơn, 5 tệ hơn). Chỉ 7 quan sát không đủ để nói hybrid thua BM25 hay không. Đây là thước đo trung thực hơn nhiều so với "0,786 < 0,857".

**Bẫy 1: bộ bão hoà (saturation guard).** Nếu BM25 đã trúng gần hết thì không có chỗ cho cải tiến nào hiện ra. Dự án đăng ký trước hai chốt chặn (`src/ragkit/ctxprefix.py:31-32`): `SATURATION_RECALL5 = 0.85` (BM25 Recall@5 cơ sở cao hơn mức đó: bão hoà, kết luận "không có bằng chứng" vô nghĩa) và `FLOOR_RECALL5 = 0.15` (thấp hơn: quá khó). Hai hàm `is_saturated` (dòng 294) và `is_too_hard` (dòng 309).

**Bẫy 2: số đo "sai act" (wrong-act).** Với kho luật, một chunk top-1 thuộc *văn bản luật khác* (ví dụ nhầm Directive 2019/944 với Regulation 2019/943) là lỗi nguy hiểm hơn việc hụt điều đúng trong cùng văn bản. `is_wrong_act` (`ctxprefix.py:119`) trả True khi tài liệu top-1 thuộc một act mà *không điều vàng nào* thuộc về.

**Thí nghiệm ctxprefix và ba bộ câu hỏi.** Ý tưởng "contextual retrieval lite" (không dùng LLM): gắn tiền tố `<tên act> — Article N: <tiêu đề>` vào mọi chunk của một điều, để chunk cũng mang thông tin nó thuộc đâu. Chạy lại offline (`evaluate_set`, `paired_mrr`, `is_saturated`; mô hình-free). Đầu tiên, một chunk đã có tiền tố:

```python
from ragkit.chunking import recursive

# _load_documents là hàm nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_CORPUS_DIR, _load_documents as load_documents
from ragkit.ctxprefix import with_context_prefix

ARTICLE_ID = "reg_2017_2195_art21"
articles = dict(load_documents(EU_CORPUS_DIR))
article_text = articles[ARTICLE_ID]

chunks = recursive(article_text, ARTICLE_ID)
prefixed_chunks = with_context_prefix(chunks, article_text)

print("PREFIXED CHUNK:")
print(prefixed_chunks[1].text[:230], "...")
```

Kết quả:

```
PREFIXED CHUNK:
Commission Regulation (EU) 2017/2195 (electricity balancing guideline) — Article 21: European platform for the exchange of balancing energy from frequency restoration reserves with automatic activation
restoration reserves with au ...
```

Rồi ba bộ câu hỏi: chốt chặn bão hoà đăng ký trước đánh giá từng bộ:

```python
import numpy as np

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_CORPUS_DIR, EU_FRESH_QA_PATH, EU_HARD_QA_PATH, EU_NOKW_QA_PATH
from ragkit.cli import _load_documents as load_documents, _read_jsonl as read_jsonl
from ragkit.ctxprefix import FLOOR_RECALL5, SATURATION_RECALL5, evaluate_set
from ragkit.lexical import questions_from_records

articles = load_documents(EU_CORPUS_DIR)
question_sets = {
    "fresh 29": EU_FRESH_QA_PATH,
    "hard 39": EU_HARD_QA_PATH,
    "nokw 49": EU_NOKW_QA_PATH,
}


def guard_label(recall5):
    # chốt chặn đăng ký trước: bộ quá dễ hoặc quá khó thì kết luận vô nghĩa
    if recall5 > SATURATION_RECALL5:
        return "SATURATED"
    if recall5 < FLOOR_RECALL5:
        return "TOO HARD"
    return "valid"


results = {}
for label, path in question_sets.items():
    questions = questions_from_records(read_jsonl(path))
    results[label] = evaluate_set(articles, questions, label)
    base = results[label].results[("bm25", "base")]
    recall5 = float(np.mean(base.scores["r5"]))
    print(
        label.ljust(9),
        "n =",
        len(questions),
        "| BM25 base R@5",
        f"{recall5:.3f}",
        guard_label(recall5),
    )
```

Kết quả:

```
fresh 29  n = 29 | BM25 base R@5 0.948 SATURATED
hard 39   n = 39 | BM25 base R@5 0.897 SATURATED
nokw 49   n = 49 | BM25 base R@5 0.367 valid
```

Đoạn sau chạy tiếp ngay sau đoạn trên (dùng lại `results`): số câu wrong-act và khác biệt MRR ghép cặp (prefix − base):

```python
from ragkit.ctxprefix import paired_mrr

for label, result in results.items():
    base = result.results[("bm25", "base")]
    prefixed = result.results[("bm25", "prefix")]
    mean, low, high = paired_mrr(result, "bm25")
    print(label)
    print(
        "   wrong-act: base",
        sum(base.wrong_act),
        "prefix",
        sum(prefixed.wrong_act),
        "of",
        len(base.wrong_act),
    )
    print("   paired dMRR", f"{mean:+.3f}", f"[{low:+.3f}, {high:+.3f}]")
```

Kết quả:

```
fresh 29
   wrong-act: base 3 prefix 2 of 29
   paired dMRR +0.032 [-0.017, +0.095]
hard 39
   wrong-act: base 2 prefix 3 of 39
   paired dMRR -0.009 [-0.039, +0.012]
nokw 49
   wrong-act: base 29 prefix 32 of 49
   paired dMRR -0.022 [-0.057, +0.005]
```

Ba bộ đã chạy lại trên code hiện tại. Hai bộ đầu và các số wrong-act trùng README; hai số của bộ không-từ-khoá lệch nhẹ (BM25 cơ sở 0,367 thay vì 0,347, CI dưới −0,057 thay vì −0,056) vì chữ câu Q46 được sửa sau lần chấm duy nhất (README và `docs/ctxprefix_nokw_protocol.md` giữ số đã ghi, đo trên chữ cũ; chạy lại là post-hoc). Bộ 49 câu lúc chấm do agent soạn hoàn toàn (`draft-agent`); sau đó chủ repo duyệt Q01 và Q03, còn 47 câu kia do một agent **cùng họ mô hình** duyệt thay, nên **không phải duyệt bởi người**: 47 ok, 2 sửa (Q29: câu đáp; Q46: chữ câu hỏi), 0 loại. Luật của repo chỉ chạy lại khi sửa hoặc loại từ 5 mục trở lên, nên kết quả đã ghi vẫn là kết quả chính thức. Đọc:

| Bộ | BM25 Recall@5 cơ sở | Chốt chặn | dMRR (prefix − base) | Kết luận |
|---|---|---|---|---|
| fresh 29 | 0,948 | bão hoà | +0,032 [−0,017, +0,095] | Không phân biệt được |
| hard 39 | 0,897 | bão hoà | −0,009 [−0,039, +0,012] | Không phân biệt được |
| không-từ-khoá 49 | 0,367 (đã ghi: 0,347) | hợp lệ | −0,022 [−0,057, +0,005] (đã ghi: [−0,056, +0,005]) | Hợp lệ nhưng không có lợi |

- Hai bộ đầu: **null không có nghĩa là "không có tác dụng"**. Khoảng tin cậy chứa 0 trên bộ bão hoà là *không thông tin*: dù tiền tố có lợi nhiều, 0,948 → trần 1,0 không chừa chỗ để thấy. (Chốt chặn `fresh` chỉ được áp *hồi tố*: giao thức fresh gốc không có nó.)
- Bộ thứ ba được thiết kế để có chỗ cải thiện (câu hỏi chia sẻ tối đa 1 từ khoá phân biệt với điều vàng, `src/ragkit/nokw.py:33-34`), và đây mới là phép thử hợp lệ: nó đo −0,022 [−0,056, +0,005] (số đã ghi; chạy lại −0,057), wrong-act BM25 tăng 29 → 32 trên 49. Hybrid: +0,010 [−0,056, +0,069] (số đã ghi, chưa chạy lại). Cả hai chứa 0, nên tiền tố **không được chấp nhận**, nhưng đây là "không có bằng chứng ủng hộ", không phải "chứng minh có hại" (CI hẹp chạm 0,005).
- `[INFERENCE]`: một cơ chế khả dĩ cho dấu âm là tiền tố lặp tên act trong mọi chunk của act đó, làm các từ chung đó (tên văn bản, "Commission Regulation") góp điểm cho chunk nào cũng được, không giúp phân biệt điều. Repo không cô lập cơ chế này.

**Khi nào hỏng / đánh đổi.** Các bộ câu hỏi nhỏ (29–117) cho CI rộng; dự án đối phó bằng cách *ghi trước* luật quyết định (`decide`, `src/ragkit/ctxprefix.py:183`: chấp nhận khi cận dưới CI của dMRR trên bộ tươi > 0 và bộ tổng hợp không giảm quá 0,02) rồi tuân theo kết quả kể cả khi một ý tưởng hay bị bác. Tác dụng phụ: ý tưởng đúng nhưng bộ thử nhỏ vẫn có thể bị bác.

**Tự kiểm tra.** Trên một bộ có 20 câu hỏi, mỗi câu của hai hệ thống A, B hoà ở 17 câu và A thắng 3 câu. Bạn có thể nói A "tốt hơn" không, và bạn cần thêm gì?

---

## 9. Sinh câu trả lời và trích dẫn: prompt, judge, và vấn đề độ mịn

**Ý tưởng.** Sau truy hồi, LLM đọc các đoạn và viết câu trả lời *chỉ từ chúng*, kèm danh sách điều đã dùng. Hai yêu cầu đối kháng nhau: (a) trả lời đủ từ ngữ cảnh, (b) không dùng kiến thức ngoài. Prompt của dự án (`src/ragkit/generation.py:27` `GEN_INSTRUCTIONS`, in lại):

```
You answer questions about EU electricity law using ONLY the context passages provided. Each passage is headed by the id of the article it comes from, in square brackets.

Reply with one JSON object and nothing else:
{"answer": "<answer>", "citations": ["<article id>", ...], "context_supports": true | false}

Rules:
- "answer": your best answer to the question as asked, in at most 120 words, using only the passages. Do not use outside knowledge. If the passages do not contain what is needed, say what they do state and that they do not answer the question.
- "citations": the ids of the articles whose passages you used. Use only ids that appear in the context.
- "context_supports": true only if the passages contain what is needed to answer the question definitively, false otherwise (also false if you could only guess, or if the passages merely concern the same topic).
```

Thiết kế đáng chú ý: JSON ép định dạng dễ phân tích (`parse_json_object`, `src/ragkit/generation.py:138`); ngữ cảnh gắn nhãn `[article id]` (`context_block`, dòng 128) để mô hình chỉ có thể trích id nó nhìn thấy; trường `context_supports` là tín hiệu tự báo cáo, dùng cho cổng `self` ở phần 10.

**Đánh giá trích dẫn.** Dự án dùng một LLM thứ hai làm *judge* (`CITE`, `LLMAnswerer.judge_citation`, `generation.py:266`): đưa câu hỏi, câu trả lời, và **toàn văn một điều được trích**, hỏi "điều này có hỗ trợ câu trả lời không", đáp `yes`/`partial`/`no`. Phân tích kiểm toán trích dẫn của chế độ full-context (FC), chia theo số điều mỗi câu trả lời trích dẫn, nằm ở mục 6 của báo cáo `ragkit generation --context article`. Lệnh này chỉ đọc cache, không gọi API; dưới đây là mục 6 (dòng 66 tới 79 của đầu ra):

```bash
cd ~/Desktop/tue/coding/ragkit && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --offline ragkit generation --context article | sed -n '66,79p'
```

Kết quả (đầu ra thật):

```
**6. FC citation audit (cache only)**

FC answers to the 42 answerable questions cite a gold article in 42.

| verdict | cited id is a gold article | cited id is not a gold article |
|---|---|---|
| yes | 37 | 3 |
| partial | 13 | 23 |
| no | 0 | 3 |
| invalid | 0 | 0 |

Answers citing one article(s): 17 of 17 citations `yes` (1.00).

Answers citing several article(s): 23 of 62 citations `yes` (0.37).
```

Khớp `docs/sota-runs/generation_article_default.txt` mục 6. Đây là phát hiện quan trọng nhất của phần này:

- Mục tiêu đăng ký trước A4 (citation `yes` ≥ 0,85 với GEN, ≥ 0,90 với FC) **thất bại**: FC chỉ 0,506 trên câu trả lời được (40 `yes` trên 79 trích dẫn theo bảng trên; 0,59 trên cả 87).
- Nguyên nhân (README): judge chấm **từng điều được trích với toàn bộ câu trả lời**. Câu trả lời cần hai hoặc ba điều (đa điều) sẽ có mỗi điều chỉ hỗ trợ *một phần*, nên `partial` (36/62), không phải `yes`. Câu chỉ trích một điều thì 17/17 `yes`. Tức 0,51 không đo "FC trích dẫn kém" mà đo *độ mịn không khớp* giữa một câu trả lời nhiều nguồn và một judge chấm từng nguồn.
- Có thể so: chunk RAG `yes` 0,424, điều nguyên văn 0,661, FC 0,506 (trên cùng 42 câu trả lời được, `docs/sota-runs/generation_article_default.txt` mục 3). Điều nguyên văn tốt hơn chunk phần lớn vì câu trả lời chunk hay nói "ngữ cảnh bị cụt" (phần 3).
- Kiểm toán 79 trích dẫn của FC: 37 `yes` là điều vàng; **23 `partial` là điều không-vàng** (mô hình trích thêm điều liên quan nhưng không cần thiết); 13 `partial` ở điều vàng.

**Khi nào hỏng / đánh đổi.** Judge cùng họ mô hình với người trả lời, không có kiểm tra bằng người (README). Muốn một số trích dẫn có ý nghĩa, cần judge mức *khẳng định* hoặc *tập các điều được trích* thay vì từng điều (ý tưởng này tương ứng với cách ALCE, arXiv 2305.14627, đo citation recall và precision; xem "Đọc tiếp"). Repo chưa làm bản đó, đây là một bài tập mở rộng hợp lý.

**Tự kiểm tra.** Một câu trả lời đúng dựa trên hai điều, mỗi điều một nửa ý. Judge "mỗi điều → toàn câu" cho hai `partial`. Bạn sẽ thiết kế judge nào để cho `yes` đúng chỗ này, và nó có thể bị lợi dụng thế nào (ví dụ trích thật nhiều điều)?

---

## 10. Abstention: AUROC không phải chất lượng quyết định

**Ý tưởng.** *Abstain* (từ chối trả lời) là kỹ năng nói "tôi không biết" khi bằng chứng không đủ. Hệ thống cần một **tín hiệu** (điểm số, càng cao càng "đáng trả lời") và một **ngưỡng**. Hai việc này tách biệt, và nhầm chúng là lỗi phổ biến.

**Toán.** AUROC (diện tích dưới đường ROC) của tín hiệu $s$ là xác suất một câu *có thể trả lời* có điểm cao hơn một câu *không thể trả lời* chọn ngẫu nhiên (hoà tính ½):

$$\text{AUROC}=P\big(s(a)>s(u)\big)+\tfrac12P\big(s(a)=s(u)\big)$$

Nó đo **thứ tự** qua mọi ngưỡng cùng lúc. *Balanced accuracy* (độ chính xác cân bằng) = (tỉ lệ trả lời được trong câu có đáp án + tỉ lệ từ chối trong câu không có đáp án)/2, đo **một ngưỡng cụ thể**.

Chuẩn bị dữ liệu dùng chung cho phần này, hai bước. Bước 1: điểm tín hiệu từ `collect_signals` (mô hình cục bộ, không ghi cache điểm vì `cache_path=None`):

```python
from ragkit.abstention import collect_signals

# các hàm _ dưới đây là nội bộ của ragkit.cli (chưa có bản công khai)
from ragkit.cli import EU_CORPUS_DIR, EU_QA_PATH, EU_UNANSWERABLE_PATH
from ragkit.cli import _load_documents as load_documents, _read_jsonl as read_jsonl
from ragkit.modelsignals import load_model_scorers

articles = load_documents(EU_CORPUS_DIR)
answerable_records = read_jsonl(EU_QA_PATH)
unanswerable_questions = [record["q"] for record in read_jsonl(EU_UNANSWERABLE_PATH)]

# mô hình cục bộ, cache_path=None: không ghi cache điểm
scorers = load_model_scorers(None, "cpu")
table = collect_signals(articles, answerable_records, unanswerable_questions, scorers=scorers)

is_answerable = table.answerable  # mảng bool: True = câu có đáp án
reader = table.scores["qa_answerable"]
print("questions:", table.n_answerable, "answerable +", table.n_unanswerable, "unanswerable")
```

Kết quả:

```
questions: 42 answerable + 45 unanswerable
```

Bước 2 chạy tiếp ngay sau bước 1 (dùng lại `answerable_records` và `unanswerable_questions`): `confidence` / `sufficient` của lời gọi `SUFF` đã ghi trong cache (bản ghi đầu tiên của mỗi câu hỏi):

```python
import json
import re

import numpy as np


def question_of(record):
    # câu hỏi nằm giữa "QUESTION:" và "CONTEXT:" trong prompt
    match = re.match(r"QUESTION: (.*?)\n\nCONTEXT:", record["request"]["user"], re.S)
    return match.group(1).strip()


def parse_reply(reply):
    # lấy khối JSON từ dấu { đầu tới dấu } cuối
    return json.loads(reply[reply.find("{") : reply.rfind("}") + 1])


first_suff_call = {}
with open("data/llm_cache/generation.jsonl") as file:
    for line in file:
        record = json.loads(line)
        if record["kind"] == "SUFF":
            first_suff_call.setdefault(
                question_of(record), record
            )  # giữ bản ghi đầu tiên của mỗi câu hỏi

all_questions = [record["q"] for record in answerable_records] + unanswerable_questions
replies = [parse_reply(first_suff_call[question.strip()]["reply"]) for question in all_questions]
confidence = np.array([reply["confidence"] for reply in replies], dtype=float)
verdict = np.array([bool(reply["sufficient"]) for reply in replies])
print("SUFF replies:", len(replies))
```

Kết quả:

```
SUFF replies: 87
```

Các khối `python` còn lại của phần này chạy nối tiếp hai bước trên, trong cùng một phiên `python -`: dán chung tất cả vào một heredoc.

**Code (chạy lại): AUROC là đếm cặp.** Trên 42 câu có đáp án × 45 câu không có đáp án = 1.890 cặp, đếm số cặp thắng / hoà / thua:

```python
from ragkit.abstention import auroc


def count_pairs(scores):
    answerable_scores = scores[is_answerable][:, None]
    unanswerable_scores = scores[~is_answerable][None, :]
    wins = int((answerable_scores > unanswerable_scores).sum())
    ties = int((answerable_scores == unanswerable_scores).sum())
    return wins, ties, answerable_scores.size * unanswerable_scores.size


signals = {"SUFF.confidence": confidence, "reader qa_answerable": reader}
for name, scores in signals.items():
    wins, ties, total = count_pairs(scores)
    print(name, ":", wins, "wins,", ties, "ties,", total - wins - ties, "losses of", total, "pairs")
    print(
        "   (wins + ties/2) / total =",
        f"{(wins + ties / 2) / total:.3f}",
        "| ragkit.auroc =",
        f"{auroc(scores, is_answerable):.3f}",
    )
```

Kết quả:

```
SUFF.confidence : 1796 wins, 62 ties, 32 losses of 1890 pairs
   (wins + ties/2) / total = 0.967 | ragkit.auroc = 0.967
reader qa_answerable : 1622 wins, 0 ties, 268 losses of 1890 pairs
   (wins + ties/2) / total = 0.858 | ragkit.auroc = 0.858
```

(`auroc` ở `src/ragkit/abstention.py:200`: đoạn trên đếm cặp trực tiếp và trùng với hàm của repo.)

**Các tín hiệu, từ rẻ tới đắt.** Chạy lại `collect_signals` (`abstention.py:140`) + mô hình cục bộ trên 42 + 45 câu, ngưỡng chọn bằng 5-fold CV (`cross_validated_accept`, dòng 317):

```python
from ragkit.abstention import accept_counts, cross_validated_accept
from ragkit.genbench import balanced_accuracy

for name in ("query_support", "dense_top", "ce_top", "qa_answerable"):
    scores = table.scores[name]
    accepted = cross_validated_accept(scores, is_answerable, k=5, seed=0).accepted
    answered, n_answerable, abstained, n_unanswerable = accept_counts(accepted, is_answerable)
    area = auroc(scores, is_answerable)
    balanced = balanced_accuracy(accepted, is_answerable)
    print(
        name.ljust(14),
        f"AUROC {area:.3f}",
        "| answered",
        f"{answered}/{n_answerable}".ljust(6),
        "abstained",
        f"{abstained}/{n_unanswerable}".ljust(6),
        f"balanced acc {balanced:.3f}",
    )
```

Kết quả:

```
query_support  AUROC 0.587 | answered 10/42  abstained 42/45  balanced acc 0.586
dense_top      AUROC 0.679 | answered 18/42  abstained 38/45  balanced acc 0.637
ce_top         AUROC 0.724 | answered 25/42  abstained 31/45  balanced acc 0.642
qa_answerable  AUROC 0.858 | answered 37/42  abstained 32/45  balanced acc 0.796
```

- `query_support` (`src/ragkit/pipeline.py:86`: tỉ lệ từ khoá của câu hỏi có trong chunk) là cổng gốc của repo với `DEFAULT_MIN_SUPPORT = 0.5` (dòng 35). Nó nặng về từ vựng nên chết như BM25 trước paraphrase: ở ngưỡng 0,5 nó từ chối 22/42 câu có đáp án và 15/17 câu paraphrase; ngưỡng hiệu chỉnh theo bách phân vị thứ 5 trên câu có đáp án là 0,25 (README, mục abstention).
- `qa_answerable` là điểm "không có đáp án" của reader SQuAD 2.0 (`deepset/roberta-base-squad2`, `modelsignals.py`): mô hình huấn luyện *đúng cho nhiệm vụ này* (SQuAD 2.0, arXiv 1806.03822) nên AUROC 0,858 [0,772, 0,928] vượt xa các tín hiệu truy hồi. Đối chứng ngữ cảnh bị tráo (mismatched-context control) cho 0,752: **phần lớn tín hiệu mô hình đến từ riêng câu hỏi**, không phải từ khớp với ngữ cảnh (README).
- Các tín hiệu này khớp README từng số: 0,587, 0,679, 0,724, 0,858.

**Cổng sufficient-context.** Thay vì reader, hỏi LLM trực tiếp "ngữ cảnh này đã đủ để trả lời chưa" (`SUFF_INSTRUCTIONS`, `LLMAnswerer.sufficiency`, `generation.py:222`; ý tưởng từ "Sufficient Context", arXiv 2411.06037). Nó trả `sufficient` (bool) và `confidence` (0–100).

- **Xếp hạng:** `SUFF.confidence` AUROC **0,967** [0,933, 0,990], cao hơn reader 0,858 [0,772, 0,928] (hai khoảng không chồng nhau) và đạt giả thuyết A1 đã đăng ký.
- **Quyết định:** cổng `suff` dùng `sufficient` nhị phân: trả lời 18/42 câu có đáp án và 0/45 câu không có đáp án, balanced accuracy 0,714, hiệu ghép cặp so với reader **−0,082** [−0,186, +0,031]. Luật quyết định: cận dưới không > 0 ⇒ **không chấp nhận**, mặc định là `--gate none` (`docs/generation_protocol.md`).

Cùng một tín hiệu, mà quyết định *tệ hơn* reader dù xếp hạng *tốt hơn*. Vì sao:

1. **Nhị phân không phải ngưỡng tối ưu.** `sufficient` là phán xét của mô hình ở một điểm vận hành cố định, rất thận trọng trên chunk 500 ký tự (phần 3: chunk cụt): 24/42 câu có đáp án bị từ chối nhầm, 6 trong số đó do truy hồi hụt thật. Cổng này cho đúng số đếm của ngưỡng `confidence ≥ 50` (xem dòng kiểm tra trong khối kết quả bên dưới).
2. **AUROC bỏ qua việc chọn ngưỡng.** Muốn quyết định thì phải chọn ngưỡng, và ngưỡng đó phải chuyển giao sang dữ liệu mới. `confidence` rời rạc và dồn cụm: câu không có đáp án gần hết nằm ở 1–4 (9 câu bằng 1, 19 câu bằng 2, 12 câu bằng 3, 3 câu bằng 4), câu có đáp án trải rộng từ 3 tới ít nhất 85.
3. **Mẫu nhỏ.** 87 câu cho khoảng tin cậy rộng: chênh lệch balanced accuracy 0,08 chưa chắc phân biệt được với nhiễu.

Phép kiểm tra **hậu nghiệm của riêng tôi** (không nằm trong README và không đăng ký trước, nên chỉ để minh hoạ): chọn ngưỡng trên chính `confidence` bằng 5-fold CV như đã làm với reader. Các khối này chạy nối tiếp các khối ở trên. Bước 1: bốn cổng, số câu trả lời và từ chối của từng cổng:

```python
from ragkit.abstention import nested_cv_logistic

reader_and_confidence = np.column_stack([reader, confidence])
gates = {
    "reader (CV threshold)": cross_validated_accept(reader, is_answerable, k=5, seed=0).accepted,
    "suff (binary verdict)": verdict,
    "stack (nested CV)": nested_cv_logistic(
        reader_and_confidence, is_answerable, k=5, seed=0
    ).accepted,
    "conf-only (CV) [post-hoc]": cross_validated_accept(
        confidence, is_answerable, k=5, seed=0
    ).accepted,
}

for name, accepted in gates.items():
    answered, n_answerable, abstained, n_unanswerable = accept_counts(accepted, is_answerable)
    balanced = balanced_accuracy(accepted, is_answerable)
    print(
        name.ljust(26),
        "answered",
        f"{answered}/{n_answerable}".ljust(6),
        "abstained",
        f"{abstained}/{n_unanswerable}".ljust(6),
        f"bal.acc {balanced:.3f}",
    )
```

Kết quả:

```
reader (CV threshold)      answered 37/42  abstained 32/45  bal.acc 0.796
suff (binary verdict)      answered 18/42  abstained 45/45  bal.acc 0.714
stack (nested CV)          answered 36/42  abstained 39/45  bal.acc 0.862
conf-only (CV) [post-hoc]  answered 36/42  abstained 40/45  bal.acc 0.873
```

Bước 2 chạy tiếp ngay sau bước 1 (dùng lại `gates`): chênh lệch balanced accuracy so với reader kèm khoảng tin cậy ghép cặp, ngưỡng của từng fold, và kiểm tra cổng nhị phân có trùng ngưỡng `confidence ≥ 50` không:

```python
from ragkit.genbench import paired_balacc_ci

for name, accepted in gates.items():
    if name.startswith("reader"):
        continue
    diff, low, high = paired_balacc_ci(accepted, gates["reader (CV threshold)"], is_answerable)
    print(name.ljust(26), "minus reader:", f"{diff:+.3f}", f"[{low:+.3f}, {high:+.3f}]")

fold_thresholds = cross_validated_accept(confidence, is_answerable, k=5, seed=0).thresholds
print("fold thresholds, confidence:", [round(float(threshold), 2) for threshold in fold_thresholds])
print("binary verdict == (confidence >= 50):", bool(((confidence >= 50) == verdict).all()))
```

Kết quả:

```
suff (binary verdict)      minus reader: -0.082 [-0.186, +0.031]
stack (nested CV)          minus reader: +0.066 [-0.025, +0.150]
conf-only (CV) [post-hoc]  minus reader: +0.077 [-0.015, +0.162]
fold thresholds, confidence: [3.5, 3.5, 3.5, 5.0, 3.5]
binary verdict == (confidence >= 50): True
```

- `stack` (hồi quy logistic trên `qa_answerable` và `SUFF.confidence`, nested CV; `abstention.py:432` `nested_cv_logistic`) 0,862, +0,066 [−0,025, +0,150]: trùng README.
- Chỉ dùng ngưỡng CV trên `confidence` cho 0,873, +0,077 [−0,015, +0,162]: **vượt cổng nhị phân rất nhiều** (0,714) và nhỉnh hơn reader, nhưng cận dưới vẫn âm, nên với 87 câu **không đủ bằng chứng** để nói nó thắng reader. Lưu ý ngưỡng CV chọn được là 3,5 trên thang 0–100 (4 trong 5 fold; một fold chọn 5,0), tức nằm ngay sát cụm 1–4 của câu không có đáp án: ổn định giữa các fold nhưng chỉ cách ranh giới vài câu, nên mong manh khi chuyển sang dữ liệu mới.
- Bài học đúng cho từng vế: (a) AUROC 0,967 là một tín hiệu tốt thật; (b) *cách dùng* nó (cổng nhị phân) làm mất phần lớn lợi ích; (c) với 87 câu, ngay cả cách dùng đúng cũng chưa chứng minh được; (d) full context (`fullctx`) cho AUROC 1,000 và 0/45 và 0/42 vì mô hình thấy toàn kho: **không cổng nào chữa được thiếu bằng chứng do truy hồi**.
- Chi phí: 177 lời gọi `SUFF` hết khoảng 1,16 USD theo giá niêm yết giả định (đầu ra `ragkit generation`).

**Khi nào hỏng / đánh đổi.** Từ chối nhầm câu có đáp án và trả lời nhầm câu không có đáp án là hai lỗi có giá khác nhau (luật pháp: trả lời sai nguy hiểm hơn). Balanced accuracy coi chúng ngang nhau; trong dùng thực, ngưỡng nên chọn theo chi phí. Chuyển giao sang kho khác (miền khác, tỉ lệ câu không đáp án khác) cũng làm ngưỡng lệch: văn liệu về chuyển miền: "Selective Question Answering under Domain Shift", arXiv 2006.09462, được trích ở repo.

**Tự kiểm tra.** Hai tín hiệu có cùng AUROC 0,90. Tín hiệu A tách hai lớp tại mọi ngưỡng; tín hiệu B chỉ tách tốt ở một ngưỡng hẹp. Trong triển khai, chọn ngưỡng trên dữ liệu cũ rồi áp dụng sang dữ liệu mới, cái nào dễ gãy hơn, và bạn kiểm tra điều đó bằng gì?

---

## 11. ragkit đứng ở đâu so với SOTA, và vì sao

**Ý tưởng.** SOTA (state of the art, mức tốt nhất đã công bố) chỉ có nghĩa khi so cùng *giao thức, cùng kích cỡ mô hình, cùng dữ liệu*. Phần này tách ba câu hỏi: ragkit đạt mức của hệ nó mô phỏng chưa; nó ở đâu trong cùng hạng cỡ; và cái gì trong kết quả của nó thuộc về *thiết kế thí nghiệm* chứ không phải thuật toán.

**1. Tái lập: đúng.** Các số này do repo đo và đối chiếu với nguồn gốc (README, `docs/sota-review.md`):

| Hệ thống | Kết quả đo | Tham chiếu | Chênh |
|---|---|---|---|
| BM25-Lucene (ragkit) trên 6 bộ BEIR | trung bình 0,503 | Pyserini 0,503 | trong 0,007 mỗi bộ |
| bge-small dense trên 4 bộ BEIR | 0,517 | MTEB công bố 0,516 | trong 0,003 mỗi bộ |

Đây là bằng chứng về *tính đúng của cài đặt*, không phải về tính hiện đại.

**2. Hạng cỡ: bge-small không nổi trội.** Trong nhóm mô hình mở ≤ 1 GB, tốt nhất trên SciFact / NFCorpus / FiQA / ArguAna là 0,786 / 0,390 / 0,539 / 0,746 (`docs/sota-review.md` §2c, nguồn bảng MTEB); bge-small (127 MB) đạt 0,713 / 0,344 / 0,403 / 0,606 nên **không đứng đầu bộ nào**. Repo cũng đo BGE-base (trung bình bốn bộ 0,539) và e5-small (0,452). Bảng đó còn nhắc rằng một số mô hình đầu bảng (Conan-embedding-v2) có ArguAna, FiQA... trong dữ liệu huấn luyện nên không phải mốc zero-shot (`docs/sota-review.md` §2c); và rằng mốc "tốt nhất" thay đổi theo tháng.

**3. Văn bản pháp lý: LegalBench-RAG-mini, Recall@8, toàn bộ.**

| Hệ thống | Recall@8 (%) | Nguồn |
|---|---|---|
| ragkit BM25, `naive500` | 9,89 | đo trong repo |
| ragkit BM25 khớp Lucene | 13,37 | đo trong repo |
| bge dense (`naive500`) | 18,51 | đo trong repo |
| tốt nhất của repo: e5, `recursive500` | 20,40 | đo trong repo |
| baseline dense của bài báo (text-embedding-3-large) | 31,86 (tính lại; 34,51 như in) | LegalBench-RAG, arXiv 2408.10343 |
| StrucChunk + Hybrid (BGE-M3) | **48,18** | arXiv 2610.26313v1, preprint chưa phản biện, mô tả chunker mâu thuẫn |
| PAKTON | 56,66 | **không so sánh được**: truy hồi trong tài liệu nguồn đã biết (oracle-document) |

Lưu ý khi so các dòng trên: thước đo của LegalBench-RAG cộng số ký tự trùng, nên chunk to tự nhiên được điểm recall cao hơn. Phase P đo trên 620 truy vấn test: từ `naive500` lên `naive1000`, Recall@8 tăng +10,93 (BM25) và +14,26 (e5) khi giữ cùng k, nhưng chỉ còn +2,93 [+0,99, +4,95] và +2,88 [+0,43, +5,51] khi giữ cùng tổng số ký tự lấy về. Tức là khoảng 73–80% mức tăng nhờ chunk to là do lấy về nhiều ký tự hơn. Vì vậy so các dòng có kích thước chunk khác nhau cần nhớ phần chênh do ngân sách ký tự.

Khoảng cách tới 48,18 là lớn (20,40 so với 48,18) và có nguồn gốc rõ trong repo: embedder nhỏ hơn (bge-small, e5-small), không dùng chunker theo cấu trúc trên bộ này, không dùng mô hình BGE-M3 đa vector, không tinh chỉnh theo miền. Trong đó, theo văn liệu, chunker cấu trúc là yếu tố chủ đạo, nhưng *repo không có phép thử tách riêng* hiệu ứng này trên LegalBench, nên tôi để nó ở mức giả thuyết chứ không phải kết luận của dự án.

**Giới hạn cũ và cách sửa: tiền tố truy vấn (Phase O).** Mọi truy vấn của bộ mini có dạng `Consider <mô tả tài liệu>; <câu hỏi>`, và 776/776 đều như vậy. Giả thuyết: tiền tố chung đó kéo truy hồi về sai tài liệu. Đăng ký trước, chỉ phía truy hồi (không gọi API), tách truy vấn theo nguồn (156 dev, 620 test, chấm một lần). Nhánh A tìm chỉ bằng câu hỏi sau dấu `;`; nhánh B **dùng metadata tài liệu**: xếp 72 tài liệu bằng cách so tiền tố với tên file và 2.000 ký tự đầu. Recall@8 trên 620 truy vấn, chênh ghép cặp so với baseline cùng ô: nhánh A **tệ hơn** ở cả bốn ô (BM25 + `naive500`: −6,03 [−8,11, −3,90]; dense-e5 + `recursive500`: −8,06 [−10,94, −5,00]), nên bỏ tiền tố không được nhận; nhánh B cải thiện ở cả bốn ô (BM25 +34,29 [+31,10, +37,48]; dense +33,68 [+30,17, +37,24]). Nghĩa là tiền tố chính là tín hiệu tài liệu duy nhất mà retriever có. Nhánh B được báo là **không so sánh được** với các hàng công bố vì chính câu hỏi đã nói tên tài liệu; các hàng đã công bố (20,40 tốt nhất của repo, 48,18 tốt nhất so sánh được) không đổi. Giới hạn: một benchmark với một mẫu câu hỏi, chia theo truy vấn nên dev và test dùng chung 72 tài liệu. Nguồn: `docs/legalsplit_protocol.md`, `docs/sota-runs/legalsplit_score.txt`.

**4. Phần nào thuộc về thiết kế thí nghiệm.**

- Trên kho EU, retrieval *không phải* nút cổ chai: Recall@5 0,857 với BM25, chỉ 6/42 đáp án vắng mặt; nút cổ chai là *đơn vị ngữ cảnh đưa cho LLM* (12/42 → 28/42, phần 3). Một đội đuổi theo embedder lớn hơn trên kho 94 tài liệu sẽ tối ưu nhầm chỗ.
- Mọi số về câu trả lời đúng/trích dẫn là *LLM-judged*, 42 câu có đáp án + 45 không đáp án, cùng họ mô hình, không kiểm tra bằng người; bộ câu hỏi do AI hỗ trợ tạo. Với cỡ mẫu đó, hầu hết CI đều rộng (phần 8).
- Quy trình đăng ký trước + luật quyết định theo CI là *điểm mạnh nhất* của dự án so với một repo "thử rồi báo số tốt nhất": nhiều ý tưởng hợp lý (mở rộng đồng nghĩa, ctxprefix, cổng sufficiency, `k=5`) bị bác vì chưa đủ bằng chứng.

**Khi nào kết luận của trang này không còn đúng.** Khi kho vượt cửa sổ context (phần 1), khi câu hỏi của người dùng thật khác phân phối của bộ 42/49/117 (đã thấy: lợi thế của BM25 trên bộ gốc biến mất ở bộ không-từ-khoá), hoặc khi judge LLM đổi. Mốc "tốt nhất hiện tại" cũng trôi theo tháng (`docs/sota-review.md` ghi rõ).

**Tự kiểm tra.** Nếu bạn thay bge-small bằng một embedder lớn hơn đạt nDCG@10 BEIR cao hơn 0,05 và đo lại trên kho EU, bạn kỳ vọng số nào trong phần 3 và 10 thay đổi nhiều nhất, và số nào gần như không đổi?

---

## Đọc tiếp

Các nguồn dưới đây đều đã được trích trong `docs/sota-review.md` hoặc `docs/techniques/rag.md`.

1. **BEIR** (Thakur et al., arXiv 2104.08663): phần thiết kế benchmark và bảng kết quả BM25 so với các mô hình dày zero-shot; đọc để hiểu vì sao trung bình bốn bộ trong repo là một giao thức, không phải một con số duy nhất.
2. **Reciprocal Rank Fusion** (Cormack, Clarke, Büttcher, SIGIR 2009): phần định nghĩa RRF và lập luận chọn $k=60$ (`plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf`); đọc cùng phần 6.
3. **Bruch et al., arXiv 2210.11934** (phân tích hàm fusion cho hybrid retrieval): phần so sánh RRF và convex combination về độ nhạy với tham số và chuẩn hoá; đọc để thấy vì sao ArguAna trong repo lại đảo chiều.
4. **Sufficient Context** (arXiv 2411.06037): phần định nghĩa "ngữ cảnh đủ" và autorater, cùng dùng làm tín hiệu từ chối; đọc cùng phần 10 để so với `SUFF_INSTRUCTIONS`.
5. **ALCE** (Gao et al., arXiv 2305.14627): phần đo citation recall và precision cho câu trả lời có trích nguồn; đọc để thiết kế lại judge `CITE` ở phần 9.

## Bài tập mở rộng

Mỗi bài thực hiện trong repo của bạn (`cd ~/Desktop/tue/coding/ragkit`). Tôi đã chạy lệnh test của cả ba bài trên các file test hiện có, chưa thêm test mới: `test_ragkit_retrieval.py` 4 passed, `test_ragkit_generation.py` 25 passed, `test_ragkit_abstention.py` 30 passed.

1. **Fusion bị ngoại lai đánh lừa (phần 6).** Trong `tests/test_ragkit_retrieval.py` thêm một test dùng chính toy của phần 6: khẳng định `weighted_fusion(bm25_list, dense_list, 0.5)` xếp `x` trên `y` còn `rrf([bm25_list, dense_list])` xếp `y` trên `x`. Chạy: `uv run pytest tests/test_ragkit_retrieval.py -q`. Mở rộng: tìm giá trị ngoại lai nhỏ nhất của `x` mà thứ hạng đảo.
2. **Parent-document bị ngân sách cắt (phần 3).** Trong `tests/test_ragkit_generation.py` viết test cho `parent_articles` (`src/ragkit/parent.py:31`) với `budget_tokens` nhỏ hơn điều đầu tiên và khẳng định điều đầu vẫn được giữ nhưng bị cắt ở `budget_tokens * CHARS_PER_TOKEN` ký tự. Chạy: `uv run pytest tests/test_ragkit_generation.py -q`.
3. **Ngưỡng rời rạc và hoà (phần 10).** Trong `tests/test_ragkit_abstention.py` viết test với tín hiệu có nhiều giá trị hoà (ví dụ chỉ 3 giá trị) cho `auroc` (hoà tính ½) và `best_threshold` (`src/ragkit/abstention.py:200`, `:294`), khẳng định AUROC bằng tỉ lệ cặp thắng + một nửa tỉ lệ cặp hoà. Chạy: `uv run pytest tests/test_ragkit_abstention.py -q`.
