# Duyệt 49 câu hỏi EU keyword-free

Bộ câu hỏi `ragkit/src/ragkit/data/qa_eu_nokw.jsonl` do agent viết và một model cùng họ duyệt (`status: draft-agent`). Chưa có người nào kiểm tra. Mọi con số RAG trên bộ này phụ thuộc vào việc các câu hỏi đúng. Bạn là người duyệt đầu tiên.

Thời gian: khoảng 1,5 giờ, tức 2 phút mỗi câu. Chia thành 5 lượt, mỗi lượt 10 câu.

## Cách làm

1. Mở `eu-nokw-sheet.md`. Mỗi câu là một thẻ: câu hỏi, điều luật đúng, đáp án, ghi chú của người soạn, đoạn luật được trích, toàn văn điều luật đúng và toàn văn các điều luật "mồi" (decoys). Các khối dài được thu gọn; bấm để mở.
2. Mở `eu-nokw-verdicts.csv` bằng Numbers hoặc Excel. Với mỗi câu, điền 3 cột `yes` / `no` / `unsure`:
   - `answerable_from_cited_text`: chỉ đọc đoạn trích, bạn có trả lời được câu hỏi không?
   - `answer_correct`: đáp án có đúng và đủ theo đoạn trích không? Chú ý những ý mà đáp án nêu nhưng đoạn trích không có.
   - `decoys_do_not_answer`: các điều luật mồi có **không** trả lời được câu hỏi không? Nếu nghi ngờ, mở file trong `ragkit/src/ragkit/data/corpus_eu/`.
3. Cột `verdict`: `ok` (giữ nguyên), `fix` (sửa đáp án hoặc câu hỏi; ghi cách sửa vào `note`), hoặc `drop` (bỏ câu).
4. Lưu CSV và báo "review xong". Phần ghi trạng thái `human-reviewed` vào ragkit và chạy lại các con số bị ảnh hưởng sẽ được làm sau, không tốn API.

## Luật quyết định (đặt trước khi duyệt)

- Bỏ các câu `drop`. Sửa các câu `fix` theo `note`.
- Nếu hơn 10% số câu (từ 5 câu trở lên) là `drop` hoặc `fix`, kết quả ctxprefix-nokw trong ragkit được chạy lại trên bộ đã sửa và ghi cả hai con số.
- Không đổi câu nào chỉ vì retriever trả lời sai câu đó.

Muốn tạo lại sheet từ dữ liệu ragkit (chỉ đọc), chạy `python3 build_sheet.py` trong thư mục này. Lệnh này không ghi đè CSV đã có, nên kết quả bạn đã điền được giữ nguyên.
