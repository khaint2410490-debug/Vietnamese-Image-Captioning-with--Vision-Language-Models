# Pipeline chính của dự án

Tài liệu này mô tả luồng dữ liệu từ ảnh/caption nguồn đến huấn luyện và đánh
giá ba hướng captioning. Các bước đánh giá được chạy riêng, không tự động nằm
trong `python main.py`.

## Sơ đồ đầu-cuối

```mermaid
flowchart TD
    A["data/raw/captions.csv<br/>image, caption"] --> B["Đối chiếu tên ảnh"]
    I["data/raw/Images/<br/>ảnh sạch"] --> B
    B --> C["split.py<br/>chia theo ảnh, seed 42"]
    C --> D["data/processed/train.csv"]
    C --> E["data/processed/validation.csv"]
    C --> F["data/processed/test.csv"]

    D --> G["Tokenizer<br/>tạo vocabulary từ caption train"]
    G --> H["data/vocabulary/tokenizer.json"]
    D --> J["Baseline captioner<br/>ResNet-18 + Attention/LSTM"]
    E --> J
    I --> J
    H --> J
    J --> J1["caption_weights.pt"]

    A --> K["Sinh AWGN<br/>sigma = NOISE_LEVEL"]
    I --> K
    K --> L["NoisyImages_sigma{level}/"]
    K --> M["noisy_image_map_noise_{level}.csv"]

    D --> N["Train DnCNN<br/>ảnh nhiễu → residual"]
    E --> N
    I --> N
    L --> N
    N --> N1["dncnn_weights_noise_{level}.pt"]

    D --> O["Train captioner trực tiếp<br/>ảnh nhiễu → caption"]
    E --> O
    L --> O
    H --> O
    O --> O1["end2end_caption_weights_sigma{level}.pt"]

    F --> P["evaluation/benchmark.v7.py"]
    J1 --> P
    N1 --> P
    O1 --> P
    I --> P
    L --> P
    P --> Q["BLEU, loss/perplexity,<br/>latency, PSNR/SSIM, CSV"]
```

## Các giai đoạn

### 1. Chuẩn bị dữ liệu

1. Đặt CSV có header `image,caption` tại `data/raw/captions.csv` và ảnh sạch
   tương ứng trong `data/raw/Images/`.
2. Chạy `split.py` để nhóm caption theo ảnh, bỏ ảnh không tồn tại và tạo
   `train.csv`, `validation.csv`, `test.csv`. Chia theo ảnh ngăn một ảnh xuất
   hiện đồng thời ở train và test.
3. Tạo vocabulary từ caption trong train; dùng cùng
   `data/vocabulary/tokenizer.json` cho huấn luyện và giải mã caption.

### 2. Baseline ảnh sạch

Ảnh sạch và caption trong train/validation đi vào captioner ResNet-18 +
Attention/LSTM. Kết quả là `caption_weights.pt`, dùng làm baseline và làm
captioner ở Phương án 1 sau khi DnCNN khử nhiễu.

### 3. Sinh dữ liệu nhiễu

Sinh ảnh AWGN từ ảnh sạch theo `NOISE_LEVEL` và seed cấu hình. Ảnh được lưu
trong `data/processed/NoisyImages_sigma{level}/`; bảng theo dõi ảnh và sigma
được lưu riêng tại `noisy_image_map_noise_{level}.csv`.

### 4. Hai nhánh noisy-captioning

- **Phương án 1:** DnCNN học residual từ cặp ảnh sạch/nhiễu train, được chọn
  theo validation; khi inference, ảnh noisy đi qua DnCNN rồi qua baseline
  captioner.
- **Phương án 2:** captioner mới học trực tiếp từ ảnh noisy và caption tương
  ứng. Encoder dùng CNN pretrained ImageNet, nhưng decoder/model captioner
  không nạp checkpoint baseline.

### 5. Benchmark cuối

`evaluation/benchmark.v7.py` là phiên bản benchmark cuối. Chạy từ thư mục gốc:

```powershell
python evaluation\benchmark.v7.py --sigmas 15 25 50
```

Có thể chọn test CSV và thư mục đầu ra:

```powershell
python evaluation\benchmark.v7.py --test_csv data/processed/test.csv --sigmas 15 25 50 --output_dir data/processed/eval_results
```

Benchmark chạy captioner baseline trực tiếp trên ảnh nhiễu, so với DnCNN +
baseline và captioner end-to-end; xuất
`per_image_results.csv`, `summary_metrics.csv` cùng biểu đồ BLEU, latency,
PSNR/SSIM trong `data/processed/eval_results/` (mặc định). Để so sánh đủ ba
hướng, cần baseline checkpoint và checkpoint DnCNN/end-to-end phù hợp với từng
mức sigma. Benchmark không tự chạy trong `main.py`.

## `python main.py` hiện thực sự chạy gì?

Theo lời gọi trong `main()` của `main.py`, thứ tự hiện tại là:

1. Đặt seed và chọn CUDA nếu có, nếu không dùng CPU.
2. Gọi `train_noisy_approaches(device)`.
3. Sinh ảnh nhiễu cho `NOISE_LEVEL = 50`.
4. Huấn luyện DnCNN bằng `train.csv` và `validation.csv` hiện có.
5. Huấn luyện captioner trực tiếp trên ảnh nhiễu bằng các split đó và
   `tokenizer.json` hiện có.

`train_baseline()` có trong file nhưng hiện không được gọi bởi `main()`. Vì
vậy, entrypoint hiện tại **không tự tạo split, vocabulary hoặc baseline
checkpoint**. Trước khi chạy, cần đảm bảo đã có:

- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/vocabulary/tokenizer.json`

Muốn train baseline từ đầu, cần gọi riêng `train_baseline()` hoặc điều chỉnh
entrypoint. Dòng thông báo cuối `main.py` nói hoàn thành baseline dù lời gọi
hiện tại không train baseline; cần hiểu đây là thông báo chưa khớp với luồng
thực thi thực tế.

## Cấu hình đầu ra hiện tại

Với `NOISE_LEVEL = 50`, các artifact noisy dự kiến:

- `data/processed/NoisyImages_sigma50/`
- `data/processed/noisy_image_map_noise_50.csv`
- `data/processed/dncnn_weights_noise_50.pt`
- `data/processed/end2end_caption_weights_sigma50.pt`

Các thông số như epoch, batch size, learning rate và seed được cấu hình ở đầu
`main.py`. Xem `architecture.md` để biết chi tiết cấu hình và kết quả đã lưu.
