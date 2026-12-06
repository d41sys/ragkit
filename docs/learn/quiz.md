# Quiz: ragkit

Cách làm mỗi câu:

1. Đọc code, **dự đoán output** và viết câu trả lời ra giấy. Không chạy trước.
2. Chạy lệnh `Chạy thử` để kiểm tra.
3. Mở `answers.md` để đọc giải thích. Chỉ mở **sau khi** đã tự trả lời.

Mọi lệnh đều chạy offline, 0 USD. Copy nguyên khối lệnh vào Terminal.

Chấm điểm: mỗi câu 1 điểm. 13–16 điểm: hiểu chắc. 9–12: hiểu phần lớn, đọc lại các câu sai. Dưới 9: làm lại lộ trình tuần 1–3.

---

## Phần A: ragkit (RAG)

### Câu 1. BM25 xếp hạng thế nào?

```python
from ragkit.bm25 import BM25Index
from ragkit.chunking import Chunk


def make_chunk(chunk_id, text):
    # doc_id = id, vị trí 0..len: chỉ cần để tạo Chunk hợp lệ
    return Chunk(chunk_id, chunk_id, text, 0, len(text))


chunks = [
    make_chunk("A", "battery export cap is 5 kW"),
    make_chunk("B", "battery battery battery battery"),
    make_chunk("C", "grid export limit and export rules"),
]
index = BM25Index()
index.add(chunks)

for chunk, score in index.search("export cap"):
    print(chunk.id, round(score, 3))
```

Dự đoán:
- (a) Kết quả có bao nhiêu chunk? Chunk nào **không** xuất hiện, vì sao?
- (b) A hay C đứng đầu? C có chữ "export" hai lần, vậy sao không thắng?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/ragkit && uv run --offline python - <<'EOF'
from ragkit.bm25 import BM25Index
from ragkit.chunking import Chunk


def make_chunk(chunk_id, text):
    # doc_id = id, vị trí 0..len: chỉ cần để tạo Chunk hợp lệ
    return Chunk(chunk_id, chunk_id, text, 0, len(text))


chunks = [
    make_chunk("A", "battery export cap is 5 kW"),
    make_chunk("B", "battery battery battery battery"),
    make_chunk("C", "grid export limit and export rules"),
]
index = BM25Index()
index.add(chunks)

for chunk, score in index.search("export cap"):
    print(chunk.id, round(score, 3))
EOF
```

---

### Câu 2. Chunk dài có bị phạt không?

```python
from ragkit.bm25 import BM25Index
from ragkit.chunking import Chunk


def make_chunk(chunk_id, text):
    # doc_id = id, vị trí 0..len: chỉ cần để tạo Chunk hợp lệ
    return Chunk(chunk_id, chunk_id, text, 0, len(text))


long_text = "export cap " + "filler " * 40
chunks = [
    make_chunk("A", "export cap"),
    make_chunk("B", long_text),
]
index = BM25Index()
index.add(chunks)

for chunk, score in index.search("export cap"):
    print(chunk.id, round(score, 3))
```

Dự đoán: A và B chứa đúng cùng hai từ của câu hỏi. Điểm của chúng **bằng nhau**, hay khác nhau? Nếu khác thì ai cao hơn, và tham số nào trong `BM25Index` gây ra điều đó?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/ragkit && uv run --offline python - <<'EOF'
from ragkit.bm25 import BM25Index
from ragkit.chunking import Chunk


def make_chunk(chunk_id, text):
    # doc_id = id, vị trí 0..len: chỉ cần để tạo Chunk hợp lệ
    return Chunk(chunk_id, chunk_id, text, 0, len(text))


long_text = "export cap " + "filler " * 40
chunks = [
    make_chunk("A", "export cap"),
    make_chunk("B", long_text),
]
index = BM25Index()
index.add(chunks)

for chunk, score in index.search("export cap"):
    print(chunk.id, round(score, 3))
EOF
```

---

### Câu 3. Câu hỏi diễn đạt khác thì sao?

```python
from ragkit.bm25 import BM25Index
from ragkit.chunking import Chunk


def make_chunk(chunk_id, text):
    # doc_id = id, vị trí 0..len: chỉ cần để tạo Chunk hợp lệ
    return Chunk(chunk_id, chunk_id, text, 0, len(text))


law_text = "Power generating facilities shall notify the TSO prior to decommissioning"
index = BM25Index()
index.add([make_chunk("A", law_text)])

question = "Who must tell the network operator before going offline?"
for chunk, score in index.search(question):
    print(chunk.id, round(score, 3))
```

Câu hỏi và đoạn luật có **cùng nghĩa**.

Dự đoán:
- (a) BM25 trả về điểm 0 hay lớn hơn 0?
- (b) Nếu lớn hơn 0, từ nào đã khớp? Đó có phải là "khớp thật" không?
- (c) Loại retriever nào sẽ xử lý câu này tốt hơn, và vì sao?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/ragkit && uv run --offline python - <<'EOF'
from ragkit.bm25 import BM25Index
from ragkit.chunking import Chunk


def make_chunk(chunk_id, text):
    # doc_id = id, vị trí 0..len: chỉ cần để tạo Chunk hợp lệ
    return Chunk(chunk_id, chunk_id, text, 0, len(text))


law_text = "Power generating facilities shall notify the TSO prior to decommissioning"
index = BM25Index()
index.add([make_chunk("A", law_text)])

question = "Who must tell the network operator before going offline?"
for chunk, score in index.search(question):
    print(chunk.id, round(score, 3))
EOF
```

---

### Câu 4. MRR và Recall@k

```python
from ragkit.eval import mrr, recall_at_k

ranking = ["a", "b", "c"]
print(round(mrr(ranking, {"c"}), 3))
print(recall_at_k(ranking, {"c", "d"}, 2))
print(recall_at_k(ranking, {"c", "d"}, 3))
```

Dự đoán cả 3 số **bằng tay** trước khi chạy.

Chạy thử:
```bash
cd ~/Desktop/tue/coding/ragkit && uv run --offline python - <<'EOF'
from ragkit.eval import mrr, recall_at_k

ranking = ["a", "b", "c"]
print(round(mrr(ranking, {"c"}), 3))
print(recall_at_k(ranking, {"c", "d"}, 2))
print(recall_at_k(ranking, {"c", "d"}, 3))
EOF
```

---

### Câu 5. Gộp hai bảng xếp hạng bằng RRF

```python
from ragkit.chunking import Chunk
from ragkit.hybrid import rrf


def make_chunk(chunk_id):
    # RRF chỉ cần id, nên text để rỗng
    return Chunk(chunk_id, chunk_id, "", 0, 0)


x = make_chunk("x")
y = make_chunk("y")
z = make_chunk("z")
bm25_ranking = [(x, 9), (y, 5), (z, 1)]
dense_ranking = [(z, 0.9), (y, 0.8), (x, 0.1)]

for chunk, score in rrf([bm25_ranking, dense_ranking]):
    print(chunk.id, round(score, 5))
```

`y` đứng hạng 2 ở **cả hai** bảng, còn `x` và `z` mỗi đứa hạng 1 một lần và hạng 3 một lần.

Dự đoán:
- (a) `y` đứng thứ mấy sau khi gộp?
- (b) Vì sao RRF bỏ qua điểm số (9, 0.9...) và chỉ dùng thứ hạng?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/ragkit && uv run --offline python - <<'EOF'
from ragkit.chunking import Chunk
from ragkit.hybrid import rrf


def make_chunk(chunk_id):
    # RRF chỉ cần id, nên text để rỗng
    return Chunk(chunk_id, chunk_id, "", 0, 0)


x = make_chunk("x")
y = make_chunk("y")
z = make_chunk("z")
bm25_ranking = [(x, 9), (y, 5), (z, 1)]
dense_ranking = [(z, 0.9), (y, 0.8), (x, 0.1)]

for chunk, score in rrf([bm25_ranking, dense_ranking]):
    print(chunk.id, round(score, 5))
EOF
```

---

### Câu 6. Không có code: chunk 500 ký tự

Ở Phase K, RAG với chunk 500 ký tự chỉ trả lời đúng 12/42 câu. Đưa cả điều luật vào ngữ cảnh thì đạt 28/42. Retriever **không đổi**.

Câu hỏi: retriever đã tìm đúng điều luật ở phần lớn các câu. Vậy vì sao model vẫn trả lời sai? Gợi ý: đọc lại câu "the passages cut off after point (a)".

---

