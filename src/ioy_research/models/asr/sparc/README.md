# SPARC-ASR

**Selective Phonetic and Acoustic Rescoring for Code-Switching**

SPARC sửa các thuật ngữ tiếng Anh mà Whisper nhận sai trong câu tiếng Việt hoặc tiếng Nhật trước khi dịch. Thiết kế dùng lại đặc trưng âm thanh của Whisper và không cần chạy thêm LLM khi họp.

## Kiến trúc streaming

```mermaid
flowchart TD
    A["Audio"] --> B["Whisper ASR"]
    B --> C["1. Error Detection"]
    C -->|Có cụm nghi ngờ| D["2. Candidate Generation"]
    G["Từ điển phát âm và N-best"] --> D
    D --> E["3. Acoustic Verification"]
    B -->|Đặc trưng encoder| E
    E --> F["4. Lightweight Rescorer"]
    C -->|Giữ nguyên| H["Chốt transcript"]
    F -->|Sửa hoặc giữ nguyên| H
    H --> I["Dịch máy"]
```

Hiển thị phụ đề tạm ngay. Chỉ sửa phần chưa chốt. Nếu hết thời gian chờ, giữ bản gốc và bỏ qua kết quả đến muộn.

## Phương pháp từng module

### 1. Error Detection — Logistic Regression

Gom token thành cụm. Ước lượng xác suất lỗi từ độ tin cậy, entropy, chênh lệch xác suất giữa hai token dẫn đầu, mức bất đồng giữa các lần giải mã và độ gần âm với thuật ngữ.

Dùng ngưỡng đơn giản trước khi có dữ liệu gán nhãn để huấn luyện. Chuyển cụm nghi ngờ cùng mốc thời gian sang bước 2.

### 2. Candidate Generation — Weighted Levenshtein + N-best

Chuyển cụm nghi ngờ và các cách đọc Việt, Nhật, Anh trong từ điển về cùng bộ ký hiệu âm vị. Khi tính khoảng cách, giảm chi phí thay thế cho các cặp âm thường bị nhầm.

Lấy 5 ứng viên gần nhất, hợp nhất với các phương án Whisper đã sinh (N-best) nếu có, loại trùng và **luôn giữ cụm gốc**.

### 3. Acoustic Verification — Whisper Encoder + Subsequence DTW

- **Trước cuộc họp**, thu hoặc tổng hợp nhiều cách đọc mỗi thuật ngữ. Dùng Whisper Encoder để lưu đặc trưng từng khung âm thanh.
- **Khi họp**, lấy đặc trưng encoder quanh cụm nghi ngờ. Dùng Subsequence DTW với khoảng cách cosine để so khớp từng mẫu dù tốc độ nói khác nhau.

Chuẩn hóa chi phí theo độ dài đường căn chỉnh. Chi phí càng thấp, mẫu càng khớp. Đánh dấu riêng ứng viên thiếu mẫu.

### 4. Lightweight Rescorer — Linear Ranker

Chấm từng ứng viên bằng `S(h) = w · x(h)`. Kết hợp độ giống âm vị, độ khớp audio, điểm ngữ cảnh KenLM, mức ủng hộ trong N-best và cờ nhận biết bản gốc. Khởi đầu với trọng số thủ công, sau đó học trọng số để giảm tỷ lệ lỗi từ kỳ vọng (MWER).

Chỉ sửa khi ứng viên vượt bản gốc đủ xa và có điểm kiểm âm đạt ngưỡng. Hiệu chỉnh cả hai ngưỡng trên tập phát triển có cả câu đơn ngữ.

## Ví dụ

| Bước | Kết quả minh họa |
| --- | --- |
| Whisper | Anh deploy lên **sơ vơ** giúp em. |
| Phát hiện | Khoanh cụm “sơ vơ”. |
| Sinh ứng viên | sơ vơ, server, surfer, servo |
| Kiểm âm | Mẫu “server” khớp nhất với đoạn nói. |
| Xếp hạng | Ngữ cảnh và audio đủ mạnh để chọn “server”. |
| Chốt | Anh deploy lên **server** giúp em. |

**Cần kiểm chứng** — Bản thử nghiệm giả định có thể đọc logits, mốc thời gian và đặc trưng encoder của Whisper. Hãy so sánh khi bật và tắt DTW trên giọng họp thật, theo dõi tỷ lệ nhận đúng thuật ngữ, tỷ lệ sửa hỏng và độ trễ tăng thêm ở p95.
