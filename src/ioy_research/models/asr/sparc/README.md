# SPARC-ASR

**Selective Phonetic and Acoustic Rescoring for Code-Switching**

SPARC-ASR sửa thuật ngữ tiếng Anh bị nhận sai trong lời nói tiếng Việt hoặc tiếng Nhật trước khi dịch. Mỗi kênh mic chạy **một ASR** theo ngôn ngữ người nói đã chọn. Hai nhánh dùng chung quy trình sửa lỗi, với từ điển phát âm và ngưỡng quyết định riêng.

## Hai phiên bản

| | SPARC-VI · Việt → Nhật | SPARC-JA · Nhật → Việt |
|---|---|---|
| ASR | [Gipformer v3 · UnternAI](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026) | [Haas-ja-v1.5 · Third Intelligence](https://huggingface.co/third-intelligence/Haas-ja-v1.5) |
| Giải mã | RNN-T qua sherpa-onnx, `modified_beam_search` | FastConformer + TDT qua [Haas-ASR](https://github.com/third-intelligence/Haas-ASR) |
| Phụ đề tạm | Ứng dụng giải mã lại cửa sổ audio chồng lấn | `LiveSession(method="draft", mode="verbatim")` |
| Thuật ngữ | Thử hotwords theo chủ đề cuộc họp | Đăng ký tên chuẩn cùng cách đọc Kana qua `Vocabulary` |
| So khớp cách đọc | Âm vị tiếng Việt và biến thể phát âm tiếng Anh | Chuỗi mora sau khi chuẩn hóa về Kana |

**Lưu ý về streaming.** Ví dụ chính thức của Gipformer dùng `OfflineRecognizer` cho đoạn ngắn. Với SPARC-VI, dùng VAD để phát hiện khoảng lặng, giải mã lại phần cuối chưa chốt và loại chữ trùng ở biên cửa sổ. Với SPARC-JA, dùng `draft` để còn sửa được phụ đề. Chế độ `stream` của Haas chốt chữ ngay khi phát ra.

## Luồng xử lý

```mermaid
flowchart TD
    A["Audio mono 16 kHz"] --> B{"Ngôn ngữ người nói"}
    B -->|VI| V["Gipformer v3"]
    B -->|JA| J["Haas-ja-v1.5"]
    V --> D{"1. Có cụm nghi ngờ?"}
    J --> D
    D -->|Khôxng| K["Giữ nguyên"]
    D -->|Có| G["2. Tìm ứng viên"]
    T["Từ điển dự án"] --> G
    G --> E["3. Kiểm tra âm thanh"]
    E --> R{"4. Đủ bằng chứng để sửa?"}
    R -->|Không| K
    R -->|Có| S["Thay cụm từ"]
    K --> F["Chốt phụ đề và gửi sang dịch máy"]
    S --> F
```

Hiển thị bản tạm ngay khi có kết quả. SPARC chỉ sửa phần chưa chốt. Nếu hết thời gian chờ, giữ bản ASR gốc và bỏ qua kết quả sửa đến muộn.

## Bốn module dùng chung

### 1. Error Detection · Phát hiện cụm nghi ngờ

So sánh các bản tạm liên tiếp và tìm cụm gần âm với thuật ngữ dự án. Nếu có điểm token, bổ sung độ tin cậy và chênh lệch giữa hai token dẫn đầu. Bắt đầu bằng ngưỡng đơn giản, sau đó huấn luyện **Logistic Regression** riêng cho VI và JA trên các cụm đã gán nhãn đúng/sai.

### 2. Candidate Generation · Sinh ứng viên

Dùng **Weighted Levenshtein** trên cách đọc của từng nhánh. Giảm chi phí thay thế cho các cặp âm hay nhầm. Lấy 5 ứng viên gần nhất, gộp với N-best nếu bộ giải mã trả về, loại trùng và luôn giữ cụm gốc. Số đường tìm kiếm trong beam không đảm bảo API trả đủ N-best.

### 3. Acoustic Verification · Kiểm tra âm thanh

Thu hoặc tổng hợp nhiều cách đọc mỗi thuật ngữ. Mã hóa mẫu bằng **chính encoder của từng nhánh** và lưu riêng hai kho đặc trưng. Khi họp, dùng **Subsequence DTW** với khoảng cách cosine để tìm mẫu khớp nhất trong đoạn nói. Chia chi phí cho độ dài đường căn chỉnh.

Đây là bước thử nghiệm. Cần lấy được đặc trưng theo từng khung thời gian từ encoder. Nếu chỉ có mốc thời gian của cả cụm, tìm trong cả cụm. Nếu thiếu đặc trưng hoặc mẫu đối chiếu, giữ bản gốc cho trường hợp cần kiểm âm.

### 4. Lightweight Rescorer · Chọn sửa hoặc giữ

Dùng **Linear Ranker** với điểm `S(h) = w · x(h)`. Kết hợp độ gần âm, điểm DTW, điểm ngữ cảnh KenLM theo ngôn ngữ và cờ nhận biết bản gốc. Chỉ thay khi ứng viên đạt ngưỡng kiểm âm và vượt điểm bản gốc đủ xa. Hiệu chỉnh hai ngưỡng trên cả câu có và không có từ chêm.

## Ví dụ minh họa

| Nhánh | Phụ đề tạm | Kết quả mong muốn | Loại xử lý |
|---|---|---|---|
| VI | Anh kiểm tra **sơ vơ** giúp em. | Anh kiểm tra **server** giúp em. | Sửa lỗi nhận dạng nếu âm thanh và ngữ cảnh cùng ủng hộ |
| JA | **ドッカー**を更新してください。 | **Docker**を更新してください。 | Chuẩn hóa cách viết theo từ điển. Cách viết Kana vẫn hợp lệ |

## Kiểm thử trước khi triển khai

Trong từng nhánh, dùng cùng bản ghi để so sánh ASR gốc, ASR có từ điển và ASR có từ điển kèm SPARC. Bật/tắt DTW để đo phần cải thiện riêng. Theo dõi tỷ lệ nhận đúng thuật ngữ, tỷ lệ sửa hỏng và độ trễ p95 từ cuối thuật ngữ đến khi phụ đề ổn định.
