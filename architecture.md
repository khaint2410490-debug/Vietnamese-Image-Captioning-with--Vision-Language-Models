# Kiến trúc và thực nghiệm dự án

## 1. Mục tiêu

Dự án khảo sát khả năng sinh caption tiếng Việt khi ảnh đầu vào bị nhiễu
Gaussian. Ba nhánh cần phân biệt:

1. **Baseline ảnh sạch:** ảnh sạch → captioner.
2. **Phương án 1 – khử nhiễu trước:** ảnh nhiễu → DnCNN → captioner baseline.
3. **Phương án 2 – caption trực tiếp:** ảnh nhiễu → captioner được huấn luyện
   trực tiếp trên ảnh nhiễu.

DnCNN chỉ khôi phục ảnh, không sinh caption. Caption ở Phương án 1 do captioner
baseline tạo ra.

## 2. Sơ đồ tổng thể

```mermaid
flowchart TD
    A["data/raw/captions.csv + Images/"] --> B["split.py"]
    B --> C["train.csv"]
    B --> D["validation.csv"]
    B --> E["test.csv"]
    C --> F["Tokenizer / vocabulary"]
    F --> G["Baseline captioner: ResNet-18 + Attention/LSTM"]
    G --> H["caption_weights.pt"]

    A --> I["noise_generator.py: AWGN sigma"]
    I --> J["NoisyImages_sigma{level}/"]
    I --> K["noisy_image_map_noise_{level}.csv"]

    C --> L["train_dncnn.py"]
    D --> L
    J --> L
    L --> M["dncnn_weights_noise_{level}.pt"]

    C --> N["train_end2end.py"]
    D --> N
    F --> N
    J --> N
    N --> O["end2end_caption_weights_sigma{level}.pt"]

    H --> P["evaluation / benchmark"]
    M --> P
    O --> P
    E --> P
    P --> Q["BLEU, latency, PSNR/SSIM, CSV"]
```

### Thứ tự chạy

`main.py` hiện gọi `train_baseline()` trước, sau đó chạy
`train_noisy_approaches()`:

1. Chia dữ liệu và tạo vocabulary; huấn luyện captioner baseline trên ảnh sạch.
2. Sinh ảnh nhiễu theo `NOISE_LEVEL`, lưu ảnh và map riêng theo mức.
3. Huấn luyện DnCNN trên cặp ảnh sạch/nhiễu.
4. Huấn luyện captioner mới trực tiếp trên ảnh nhiễu. Captioner này dùng CNN
   pretrained ImageNet nhưng không nạp checkpoint captioner baseline.

Các tiện ích chấm điểm tập test và benchmark ở `evaluation/` chạy riêng, không
tự động được gọi từ `main.py`.

## 3. Phân tích dữ liệu và lựa chọn phương pháp

### 3.1. Dữ liệu nguồn

- `data/raw/captions.csv` chứa các cột `image,caption`.
- `data/raw/Images/` chứa ảnh được tham chiếu bởi cột `image`.
- Mỗi ảnh có thể có nhiều caption. Vì vậy, đơn vị chia dữ liệu phải là **ảnh**,
  không phải từng dòng caption; nếu chia theo caption, một ảnh có thể lọt vào
  cả train lẫn test.
- `split.py` nhóm caption theo tên ảnh, loại ảnh không tồn tại và chia theo
  tỷ lệ 80% train, 10% validation, 10% test với seed 42.

### 3.2. Thống kê dữ liệu đang có

Các con số dưới đây được đếm từ những CSV hiện có trong workspace:

| Tập | Số ảnh duy nhất | Số dòng caption |
| --- | ---: | ---: |
| Nguồn `captions.csv` | 8.091 | 40.454 |
| Train | 6.473 | 32.364 |
| Validation | 809 | 4.045 |
| Test | 809 | 4.045 |

Tổng số ảnh của ba split bằng số ảnh nguồn; caption của cùng ảnh được giữ
trong cùng một split.

### 3.3. Tiền xử lý caption và ảnh

- Caption được chuẩn hóa Unicode NFC, chuyển chữ thường, gộp khoảng trắng,
  tách từ/dấu câu, rồi thêm `<start>` và `<end>`.
- Vocabulary được tạo từ caption train và lưu tại
  `data/vocabulary/tokenizer.json`. Cùng vocabulary phải được dùng khi nạp
  checkpoint vì token ID gắn với embedding của model.
- Ảnh captioning được resize về 224×224 và chuẩn hóa theo ImageNet.
- Dataset DnCNN nạp cặp ảnh sạch/nhiễu, chuyển RGB về tensor `[0,1]`, rồi tạo
  target residual `noisy - clean`.

### 3.4. Sinh nhiễu

`preprocessing/noise_generator.py` cộng nhiễu AWGN:

```text
noisy = clip(clean + Normal(0, sigma^2), 0, 255)
```

Ảnh được lưu JPEG; seed mặc định của workflow là 42. Sigma cố định tạo ảnh và
map riêng theo mức, ví dụ:

- `data/processed/NoisyImages_sigma25/`
- `data/processed/noisy_image_map_noise_25.csv`

Tương tự với mức 15 và 50. Map ghi tên ảnh, đường dẫn sạch/nhiễu, sigma và chế
độ nhiễu; nó là metadata, không phải đầu vào được trainer dùng để tái tạo ảnh.

### 3.5. Chọn mô hình theo nhiệm vụ

| Nhiệm vụ | Phương pháp | Lý do / đầu ra |
| --- | --- | --- |
| Caption ảnh sạch | ResNet-18 + projection + Attention/LSTM | Baseline để đo chất lượng caption khi ảnh không nhiễu; checkpoint `caption_weights.pt`. |
| Khử nhiễu | DnCNN residual learning | Học dự đoán `noisy - clean`; ảnh khôi phục bằng `noisy - predicted_noise`. Không nhận caption làm target. |
| Caption ảnh đã khử nhiễu | DnCNN rồi captioner baseline | Giữ riêng hai nhiệm vụ khôi phục ảnh và sinh ngôn ngữ; captioner nhận ảnh DnCNN đã khôi phục. |
| Caption trực tiếp ảnh nhiễu | Captioner mới với CNN ImageNet pretrained | Học ánh xạ từ ảnh nhiễu sang caption mà không có bước DnCNN. |
| Chọn checkpoint captioner | Validation loss và early stopping | Giữ checkpoint có validation loss tốt nhất, không dựa trên test. |
| Chọn checkpoint DnCNN | Validation PSNR | Lưu checkpoint đạt PSNR validation cao nhất; đồng thời theo dõi loss và SSIM. |

## 4. Thiết lập thực nghiệm trong source hiện tại

Các giá trị dưới đây được đọc từ `main.py`; đây là **cấu hình hiện tại trong
source**, không khẳng định mọi checkpoint hiện có đều được tạo bằng chính xác
cấu hình này.

### Baseline ảnh sạch

| Tham số | Giá trị |
| --- | ---: |
| Backbone | ResNet-18 pretrained ImageNet |
| Feature dimension | 256 |
| Word embedding dimension | 256 |
| Epoch tối đa | 10 |
| Batch size | 8 |
| Learning rate decoder/head | 1e-4 |
| Learning rate backbone | 1e-5 |
| Fine-tune backbone | Bắt đầu sau epoch 3, mở 2 stage cuối |
| Early stopping patience | 3 |
| Độ dài caption tối đa | 20 token |

### Phương án 1 – DnCNN + baseline captioner

| Tham số | Giá trị |
| --- | ---: |
| Mức nhiễu hiện chọn | `NOISE_LEVEL = 50` |
| Số layer DnCNN | 17 với sigma cố định |
| Epoch tối đa | 15 |
| Batch size | 8 |
| Learning rate | 1e-3 |
| Patch train | 64×64 |
| Early stopping patience | 5 |
| Optimizer / scheduler | AdamW; ReduceLROnPlateau |
| Checkpoint đầu ra | `dncnn_weights_noise_50.pt` |

DnCNN được train với các ảnh duy nhất (`unique_images=True`), thay vì một sample
cho từng caption. Validation PSNR/SSIM được tính trên ảnh khử nhiễu; benchmark
cũng tính PSNR/SSIM so với ảnh sạch.

### Phương án 2 – captioner train trực tiếp trên ảnh nhiễu

| Tham số | Giá trị |
| --- | ---: |
| CNN encoder | ResNet-18 pretrained ImageNet |
| Decoder | Attention + LSTM, khởi tạo mới |
| Epoch tối đa | 10 |
| Batch size | 8 |
| Learning rate decoder | 1e-4 |
| Learning rate encoder | 1e-5 |
| Fine-tune | Mở 2 stage cuối |
| Early stopping patience | 3 |
| Độ dài caption tối đa | 20 token |
| Checkpoint theo cấu hình hiện tại | `end2end_caption_weights_sigma50.pt` |

Đây là mô hình captioning riêng; không khởi tạo từ `caption_weights.pt`.

### Seed và thiết bị

- Seed Python và PyTorch được đặt bằng `RANDOM_SEED = 42`; noise generator
  cũng nhận seed này.
- `main.py` chọn CUDA nếu `torch.cuda.is_available()`, nếu không dùng CPU.
- `TRAINING_LIMIT = None` nghĩa là dùng toàn bộ dữ liệu.

## 5. Đánh giá và chỉ số

### Caption

`evaluation/evaluation.py` sinh caption trên test và tính:

- BLEU-1..4 cấp corpus, dùng các caption tham chiếu của mỗi ảnh.
- BLEU theo từng ảnh.
- Teacher-forcing loss và perplexity.

`evaluation/benchmark.v2.py` so baseline, DnCNN + baseline và captioner noisy;
ngoài BLEU, nó ghi thời gian suy luận theo pipeline và PSNR/SSIM cho ảnh đầu
ra của DnCNN.

### Ảnh khử nhiễu

`evaluation/denoise_metrics.py` tính PSNR và SSIM cho ảnh validation của DnCNN.
Đây là chỉ số chất lượng ảnh, không phải chỉ số chất lượng caption.

### Điều kiện để so sánh công bằng

- Dùng cùng `test.csv`, cùng các ảnh và cùng mức nhiễu cho các nhánh.
- Dùng đúng baseline checkpoint và vocabulary tương ứng.
- Đặt `NOISE_LEVEL` trong benchmark khớp với mức checkpoint/ảnh nhiễu.
- Không chọn checkpoint hoặc điều chỉnh tham số dựa trên test.
- Ghi lại seed, cấu hình, checkpoint và kết quả cho mỗi lần chạy.

Hiện cấu hình `main.py` đặt sigma 50, trong khi hằng `NOISE_LEVEL` ở đầu
`evaluation/benchmark.v2.py` đang là `"25"`; cần đồng bộ trước khi benchmark
muốn so sánh sigma 50.

## 6. Kết quả và trạng thái tính đến lần lập tài liệu

### 6.1. Kết quả DnCNN được lưu trong checkpoint

Các checkpoint hiện có chứa `noise_level`, `val_loss`, `val_psnr` và `val_ssim`.
Đây là metric validation ghi trong checkpoint, không phải kết quả caption trên
test.

| Sigma | Validation loss | Validation PSNR (dB) | Validation SSIM | Checkpoint |
| ---: | ---: | ---: | ---: | --- |
| 15 | 36.4006 | 33.2299 | 0.8867 | `dncnn_weights_noise_15.pt` |
| 25 | 63.8557 | 30.7600 | 0.8652 | `dncnn_weights_noise_25.pt` |
| 50 | 139.2128 | 27.5742 | 0.8055 | `dncnn_weights_noise_50.pt` |

Các số này chỉ mô tả checkpoint hiện có và tập validation tương ứng. Chúng
không tự chứng minh kết quả caption tốt hơn; cũng cần lưu ý sigma khác nhau
không phải điều kiện ảnh giống nhau để so model trực tiếp.

### 6.2. Artifact caption và noise map

Workspace hiện có:

- Baseline: `caption_weights.pt`.
- DnCNN: checkpoint cho sigma 15, 25 và 50.
- Captioner trực tiếp ảnh nhiễu: checkpoint cho sigma 15, 25 và 50.
- Noise map cho sigma 15, 25 và 50; mỗi map có 8.091 dòng ảnh, toàn bộ dòng
  ghi chế độ fixed và sigma đúng với tên map.
- Thư mục ảnh nhiễu tương ứng ba mức sigma.

Việc checkpoint tồn tại xác nhận đã có artifact cho từng mức; bản thân file
checkpoint không lưu đủ log train end-to-end để biết epoch tốt nhất, thời gian
train hay metric caption validation.

### 6.3. CSV đánh giá caption còn trong workspace

`data/processed/evaluation.csv` có 809 dòng và các cột BLEU-1..4. Trung bình
điểm **theo từng ảnh** của file này là:

| BLEU | Trung bình theo ảnh |
| --- | ---: |
| BLEU-1 | 0.6154 |
| BLEU-2 | 0.4564 |
| BLEU-3 | 0.3413 |
| BLEU-4 | 0.2340 |

**Không gán các điểm này cho một mức nhiễu hoặc checkpoint cụ thể:** CSV không
ghi tên model/checkpoint/noise level, và thời điểm file cũ hơn checkpoint
baseline hiện có. Đây cũng là trung bình BLEU từng ảnh, không phải BLEU corpus
được tính trong benchmark.

### 6.4. Benchmark và lịch sử phát triển

- Hiện chưa có `benchmark_comparison.csv` trong `data/processed/`; vì thế chưa
  có bảng kết quả benchmark lưu được để khẳng định nhánh nào thắng.
- Trong các lần làm việc trước, smoke test inference baseline và DnCNN đã chạy
  được khi checkpoint end-to-end chưa có; sau đó workspace đã có checkpoint
  end-to-end theo sigma 15/25/50.
- Các thay đổi đã hoàn tất trong quá trình phát triển gồm: sửa benchmark dùng
  inference/checkpoint thật, sửa xử lý `data_range` PSNR/SSIM, bỏ CLI riêng
  khỏi một số tiện ích, tích hợp huấn luyện các nhánh vào `main.py`, chuẩn hóa
  tên checkpoint theo sigma và tách map noise theo sigma.
- Bộ test tự động từng chạy đạt 16 tests trong giai đoạn phát triển nhưng đã
  được xóa khỏi workspace theo yêu cầu. Vì vậy repository hiện không còn các
  regression test đó.

## 7. Hạn chế và bước tiếp theo

1. Chạy benchmark v2 trên cùng test set cho cả ba nhánh ở từng sigma; lưu kết
   quả và cấu hình để tạo phép so sánh có thể kiểm chứng.
2. Nâng cấp benchmark để tính BLEU corpus riêng cho từng nhánh và lưu metadata
   gồm checkpoint, noise level, seed, split, thiết bị và thời gian.
3. Lưu history train/validation của captioner theo checkpoint; hiện history
   Phương án 2 được trả về nhưng `main.py` không lưu ra file.
4. Xác nhận `evaluation.csv` hiện tại được tạo bởi checkpoint nào; nếu không
   truy được nguồn, tạo lại từ model đã chọn và ghi metadata.
5. Đồng bộ `NOISE_LEVEL` của benchmark với mức model cần đánh giá.
6. Nếu muốn khẳng định độ bền với nhiễu ngoài mức train, tạo test riêng ở các
   mức chưa dùng trong train và không dùng tập đó để chọn checkpoint.
