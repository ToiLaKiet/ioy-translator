# EDA dữ liệu Nhật–Việt

Đợt này dùng hai bộ đánh giá trong kế hoạch của repo. FLEURS cung cấp audio và bản chép cho ASR/ST. FLORES-200 cung cấp văn bản song song cho MT. JaViCorpus và VNJPTranslate là nguồn tùy chọn cho huấn luyện hoặc thích nghi. Bộ ghi âm cuộc họp IoY còn ở giai đoạn thu thập.

| Nguồn | Phiên bản và phạm vi | Vị trí |
| --- | --- | --- |
| FLEURS | Revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, `ja_jp` và `vi_vn`, đủ train/validation/test | `data/raw/fleurs/` |
| FLORES-200 | Archive do Meta phát hành, phân tích `jpn_Jpan` và `vie_Latn` trong dev/devtest | `data/raw/flores200/flores200_dataset/` |

Nguồn phát hành [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data) và [Meta FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200).

## Độ phủ và đối chiếu câu

| Split FLEURS | Clip JA | ID câu JA | Clip VI | ID câu VI | ID song song đã xác minh |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 2.292 | 1.332 | 2.994 | 1.482 | 1.308 |
| validation | 266 | 135 | 361 | 149 | 134 |
| test | 650 | 321 | 857 | 347 | 318 |
| Tổng | 3.208 | 1.788 | 4.212 | 1.978 | 1.760 |

Mỗi ID câu FLEURS có thể có nhiều bản thu. Hai bản chép JA và VI của một ID chung được tra độc lập trong FLORES-200 sau khi chuẩn hóa Unicode NFKC, gộp chữ hoa/thường và giữ ký tự chữ/số. ID được xác minh nếu mỗi bản chép khớp duy nhất và cả hai trỏ đến cùng một dòng song song. Phép kiểm tra bao phủ toàn bộ 1.760 ID chung. Split test còn 3 ID chỉ có audio JA và 29 ID chỉ có audio VI.

FLORES-200 có 997 cặp trong dev và 1.012 cặp trong devtest. Cả hai split có 0 cặp rỗng và 0 cặp lặp nội bộ sau chuẩn hóa. Trung vị độ dài câu trong devtest là 50 ký tự chữ/số ở tiếng Nhật và 100 ở tiếng Việt. Đây là số ký tự Unicode được giữ sau chuẩn hóa.

Không có ID FLEURS giao nhau giữa train, validation và test trong hai ngôn ngữ. Tuy nhiên, xét các câu khớp duy nhất theo ít nhất một ngôn ngữ, **510 câu FLEURS train xuất hiện trong FLORES-200 devtest**. Các câu này cần được loại khỏi dữ liệu huấn luyện nếu dùng toàn bộ FLORES-200 devtest để đánh giá MT. FLEURS test và validation lần lượt có 350 và 150 câu khớp với FLORES-200 devtest, tính cả các ID chỉ có audio ở một ngôn ngữ. Hai benchmark chia sẻ nội dung đánh giá.

## Chất lượng audio

Đã đọc thành công toàn bộ 7.420 clip FLEURS, tổng khoảng 24 giờ. Tất cả clip là mono 16 kHz và số frame đọc được khớp với trường `num_samples`. Không có bản chép rỗng sau chuẩn hóa.

| Ngôn ngữ | Audio toàn bộ | Trung vị clip test | P95 clip test |
| --- | ---: | ---: | ---: |
| Nhật | 10,725 giờ | 12,54 giây | 19,41 giây |
| Việt | 13,274 giờ | 11,64 giây | 21,36 giây |

Bản Parquet không có trường ID người nói. Kiểm tra giao giữa các split trong báo cáo được thực hiện ở cấp câu.

## Chạy lại

```bash
bash scripts/download_datasets.sh
uv run --locked --group eda python scripts/eda_datasets.py
```

Script tải tự giải nén archive FLORES-200. Kết quả chi tiết nằm tại `results/dataset-eda/summary.json` và `results/dataset-eda/distributions.png`. Audio và kết quả sinh ra nằm trong các thư mục Git bỏ qua.
