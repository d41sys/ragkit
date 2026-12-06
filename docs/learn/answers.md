# Đáp án quiz: ragkit

Chỉ đọc file này **sau khi** đã tự trả lời. Mọi output dưới đây đã được chạy thật trên code hiện tại (2026-11-06, sau Phase N và O).

---

## Phần A: ragkit

### Câu 1
Output:
```
A 1.374
C 0.645
```

- **(a)** Có 2 chunk. B không xuất hiện vì không chứa "export" hay "cap". BM25 chỉ cho điểm khi có từ trùng; điểm 0 thì bị loại (`top_k_indices` chỉ lấy điểm > 0).
- **(b)** A thắng vì ba lý do:
  1. **IDF:** "cap" chỉ có trong 1/3 chunk nên là từ hiếm, được nhiều điểm. "export" có trong 2/3 chunk nên ít điểm hơn. C không có "cap".
  2. **Bão hoà tần suất (k1):** "export" xuất hiện 2 lần trong C, nhưng lần thứ hai cộng thêm rất ít. Công thức là `f·(k1+1)/(f + k1·norm)`, tiến dần tới giới hạn chứ không tăng tuyến tính.
  3. A khớp **cả hai** từ của câu hỏi.

Code: `score_all` trong `~/Desktop/tue/coding/ragkit/src/ragkit/bm25.py`.

### Câu 2
Output:
```
A 0.617
B 0.259
```

Khác nhau, A cao hơn. Tham số `b=0.75` chuẩn hoá theo độ dài: `norm = 1 - b + b·(độ dài / độ dài trung bình)`. B dài hơn nhiều nên `norm` lớn, mẫu số lớn, điểm nhỏ. Ý tưởng: một từ xuất hiện trong đoạn ngắn thì đoạn đó "tập trung" vào chủ đề hơn.

Liên hệ dự án: đây là một lý do chunk to (cả điều luật) có thể bị BM25 xếp thấp hơn chunk nhỏ, dù chứa đủ nội dung.

### Câu 3
Output: điểm **0.288**, lớn hơn 0.

- **(b)** Từ duy nhất khớp là **"the"**. Đây không phải khớp thật: "the" không mang nghĩa. Câu hỏi và đoạn luật cùng nghĩa ("tell" = "notify", "network operator" = "TSO", "going offline" = "decommissioning"), nhưng không có từ nội dung nào trùng.
- **(c)** **Dense retriever** (embedding như bge-small) xử lý tốt hơn, vì nó biến câu thành vector theo nghĩa, nên các câu cùng nghĩa có vector gần nhau.

Liên hệ dự án: đây đúng là lỗi "lệch từ vựng" gây ra 4/6 câu tìm trượt ở Phase M, và là lý do bge-small nâng BEIR từ 0.409 lên 0.517.

### Câu 4
Output: `0.333`, `0.0`, `0.5`

- **MRR:** kết quả đúng đầu tiên ("c") ở vị trí 3, nên MRR = 1/3.
- **Recall@2:** top 2 là {a, b}, không chứa c hay d, nên 0/2 = 0.0.
- **Recall@3:** top 3 chứa c nhưng không chứa d, nên 1/2 = 0.5.

Lưu ý: recall chia cho **số tài liệu đúng** (2), không chia cho k.

### Câu 5
Output:
```
x 0.03227
z 0.03227
y 0.03226
```

- **(a)** `y` đứng **cuối**, dù hạng 2 ở cả hai bảng. Tính:
  - x: 1/61 + 1/63 = 0.032266
  - y: 1/62 + 1/62 = 0.032258

  Vì hàm 1/(60+r) cong, một lần hạng 1 cộng một lần hạng 3 được nhiều điểm hơn hai lần hạng 2. Chênh lệch rất nhỏ, nhưng có thật.
- **(b)** Điểm BM25 (9, 5, 1) và điểm dense (0.9, 0.8) **khác thang đo**, cộng thẳng vào nhau là vô nghĩa. RRF chỉ dùng thứ hạng nên không cần chuẩn hoá. Khi có dữ liệu để tune, có thể dùng convex combination thay thế.

Code: `rrf` trong `~/Desktop/tue/coding/ragkit/src/ragkit/hybrid.py`.

### Câu 6
Chunk 500 ký tự **cắt ngang điều luật**. Retriever tìm đúng chunk, nhưng chunk đó chỉ chứa một phần, ví dụ điểm (a) mà thiếu (b), (c), (d). Model thấy thiếu nên trả lời "không xác định được" hoặc chỉ trả lời một phần, và bị judge chấm sai.

Cách sửa là **parent-document retrieval**: tìm bằng chunk nhỏ cho chính xác, rồi đưa **toàn văn điều luật** cho model.

Bài học: kết quả tệ bất thường thì **đọc các ca sai** trước khi kết luận "RAG kém".

---

