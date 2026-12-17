# Nhật ký các lần huấn luyện model

Tài liệu này dùng để đối chiếu **một lần train cụ thể** với bộ tham số đã dùng,
file log, checkpoint và kết quả đánh giá tương ứng. Mỗi lần thay đổi tham số
hoặc noise level, thêm một run mới; không coi cấu hình trong source hiện tại là
bằng chứng cho cấu hình của các lần train trước.

## Run gần nhất được ghi nhận

### Noisy models sigma 15 — 2026-12-01; baseline dùng kèm — 2026-11-30

Baseline được train riêng ngày 2026-11-30; DnCNN và end-to-end sigma 15 được
train ngày 2026-12-01. Các tham số dưới đây ghi cấu hình của các run được ghi
nhận theo source lúc này. CSV history không lưu đủ hyperparameter metadata;
khi chạy mới hãy ghi lại giá trị thực tế ngay tại thời điểm train.

| Model | Noise level | Epoch tối đa | Batch size | Learning rate | Patience | Tham số khác |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Baseline | Ảnh sạch | 10 | 8 | Head `1e-4`; encoder `1e-5` | 3 | ResNet-18; mở 2 stage cuối sau epoch 3; caption tối đa 20 token |
| DnCNN | 15 | 15 | 8 | `1e-3` | 5 | 17 layers; patch 64×64; AdamW |
| End-to-end | 15 | 10 | 8 | Decoder `1e-4`; encoder `1e-5` | 3 | Mở 2 stage cuối từ đầu; caption tối đa 20 token |

Seed: `42`. Dữ liệu train/validation: `data/processed/train.csv` và
`data/processed/validation.csv`. Giới hạn mẫu: không giới hạn.

### Artifact của các run

| Loại | Baseline run 2026-11-30 | DnCNN sigma 15 | End-to-end sigma 15 |
| --- | --- | --- | --- |
| History CSV | `data/processed/training_history-v1/baseline_20261130_223010_701699.csv` | `data/processed/training_history-v1/dncnn_sigma15_20261201_153702_424891.csv` | `data/processed/training_history-v1/end2end_sigma15_20261201_175414_918957.csv` |
| Checkpoint hiện lưu | `data/processed/model_weight/caption_weights.pt` | `data/processed/model_weight/dncnn_weights_noise_15.pt` | `data/processed/model_weight/end2end_caption_weights_sigma15.pt` |
| Kết quả train tốt nhất | Epoch 8; val loss `2.2604` | Epoch 13; val loss `33.4240`, PSNR `33.5708 dB`, SSIM `0.8929` | Epoch 8; val loss `2.2898` |

Validation scores ở bảng trên được đọc từ history CSV; chúng không phải kết quả
test. DnCNN train bằng patch 64×64 nhưng validation trên ảnh đầy đủ, nên không
so trực tiếp độ lớn train loss với val loss.

Checkpoint hiện có nằm trong `data/processed/model_weight/`. Tuy nhiên,
`project_paths.py` hiện đặt đường dẫn checkpoint mặc định trực tiếp trong
`data/processed/`; trước run mới hãy xác nhận output path thực tế của trainer
để ghi đúng vị trí vào nhật ký.

Các log đã ghi ở `data/processed/training_history-v1/`. `logsave.py` hiện mặc
định lưu các lần chạy mới vào `data/processed/training_history/`; ghi đúng
thư mục thực tế vào từng run bên dưới.

## Kết quả đánh giá test

Report hiện có được lưu tại `data/processed/eval_results-v1/`:

- `summary_metrics.csv`: metric tổng hợp.
- `per_image_results.csv`: kết quả từng ảnh.
- `bleu_comparison.png`, `latency_comparison.png`,
  `dncnn_restoration_quality.png`, `quality_vs_sigma_curves.png`: biểu đồ.

BLEU-4 là trung bình theo ảnh, không phải corpus BLEU. PSNR/SSIM chỉ áp dụng
cho DnCNN.

| Sigma | Pipeline | BLEU-4 | PSNR | SSIM |
| ---: | --- | ---: | ---: | ---: |
| 15 | Baseline | 0.1933 | — | — |
| 15 | DnCNN + baseline | 0.1924 | 24.9728 dB | 0.6232 |
| 15 | End-to-end | 0.1975 | — | — |
| 25 | Baseline | 0.1719 | — | — |
| 25 | DnCNN + baseline | 0.1595 | 21.8570 dB | 0.5041 |
| 25 | End-to-end | 0.1822 | — | — |
| 50 | Baseline | 0.1144 | — | — |
| 50 | DnCNN + baseline | 0.1157 | 17.1342 dB | 0.3193 |
| 50 | End-to-end | 0.1450 | — | — |

Report có baseline sigma 0 và 75, nhưng không có DnCNN/end-to-end cho hai mức
đó. Thời điểm file report là 2026-12-01 18:48; xác nhận checkpoint của lần
benchmark bằng timestamp/hash trước khi gán kết quả cho một run train cụ thể.

## Các run trước

Các CSV và checkpoint sau đang có trong workspace. Hyperparameter của những
run này không được ghi trong history CSV, vì vậy chỉ ghi lại sigma, đường dẫn
và metric đã quan sát; không suy đoán rằng chúng dùng cùng cấu hình với run mới.

| Model/run | History CSV | Checkpoint | Kết quả validation tốt nhất |
| --- | --- | --- | --- |
| DnCNN sigma 25 | `data/processed/training_history-v1/dncnn_sigma25_20261201_131756_423080.csv` | `data/processed/model_weight/dncnn_weights_noise_25.pt` | Epoch 13; loss `66.5706`; PSNR `30.5723 dB`; SSIM `0.8593` |
| End-to-end sigma 25 | `data/processed/training_history-v1/end2end_sigma25_20261201_145755_518080.csv` | `data/processed/model_weight/end2end_caption_weights_sigma25.pt` | Epoch 8; val loss `2.2981` |
| DnCNN sigma 50 | `data/processed/training_history-v1/dncnn_sigma50_20261130_231157_038291.csv` | `data/processed/model_weight/dncnn_weights_noise_50.pt` | Epoch 15; loss `131.0428`; PSNR `27.7209 dB`; SSIM `0.7822` |
| End-to-end sigma 50 | `data/processed/training_history-v1/end2end_sigma50_20261201_015507_025619.csv` | `data/processed/model_weight/end2end_caption_weights_sigma50.pt` | Epoch 8; val loss `2.3297` |

## Ghi run tiếp theo

Sao chép phần này cho mỗi lần train. Ghi đúng giá trị đã truyền vào trainer,
không chỉ ghi giá trị mặc định hoặc giá trị hiện còn trong source.

### Run dự kiến sau điều chỉnh tham số — chưa có kết quả

Thử nghiệm sigma 15, chỉ thay learning rate decoder/head để đánh giá tác động;
giữ nguyên các tham số còn lại so với run trước.

| Model | Noise level | Epoch tối đa | Batch size | Learning rate | Patience | Tham số khác |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Baseline | Ảnh sạch | 10 | 8 | Head `5e-5`; encoder `1e-5` | 3 | Mở 2 stage cuối sau epoch 3 |
| DnCNN | 15 | 15 | 8 | `5e-4` | 5 | 17 layers; patch 64×64 |
| End-to-end | 15 | 10 | 8 | Decoder `5e-5`; encoder `1e-5` | 3 | Mở 2 stage cuối từ đầu |

Đây là cấu hình để chạy thử, chưa phải kết quả đã đo. Sau khi train và benchmark,
thêm log/checkpoint/output directory thực tế và metric vào một run record mới;
không thay thế các kết quả lịch sử ở trên.

### Run ID / ngày giờ:

- Thay đổi so với run trước:
- Noise level:
- Seed:
- Train / validation split:

| Model | Epoch tối đa | Batch size | Learning rate(s) | Patience | Cấu hình riêng |
| --- | ---: | ---: | --- | ---: | --- |
| Baseline |  |  |  |  |  |
| DnCNN |  |  |  |  |  |
| End-to-end |  |  |  |  |  |

| Artifact | Đường dẫn |
| --- | --- |
| Baseline checkpoint |  |
| DnCNN checkpoint |  |
| End-to-end checkpoint |  |
| Training history CSV |  |
| Benchmark output directory |  |
| `summary_metrics.csv` |  |
| `per_image_results.csv` |  |

| Model | Best epoch | Best validation loss | Validation PSNR/SSIM | Test BLEU-1..4 |
| --- | ---: | ---: | --- | --- |
| Baseline |  |  |  |  |
| DnCNN + baseline |  |  |  |  |
| End-to-end |  |  |  |  |

## Lần train thứ 2 — learning rate đã điều chỉnh

**Đây là một bộ tham số/run mới, được bổ sung riêng; không thay thế hoặc chỉnh
lại bất kỳ tham số, log hay kết quả nào của lần train thứ nhất ở phía trên.**
Baseline được train một lần và dùng chung khi benchmark ở sigma 15/25/50.
DnCNN và end-to-end được train riêng cho từng sigma.

### Cặp tham số lần 2

Các learning rate head/decoder và DnCNN được giảm so với lần 1; các tham số
khác giữ theo cấu hình lúc chạy.

| Model | Noise level | Epoch tối đa | Batch size | Learning rate | Patience | Tham số khác |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Baseline | Ảnh sạch | 10 | 8 | Head `5e-5`; encoder `1e-5` | 3 | ResNet-18; mở 2 stage cuối sau epoch 3; caption tối đa 20 token |
| DnCNN | 15 / 25 / 50 | 15 | 8 | `5e-4` | 5 | 17 layers; patch 64×64; AdamW |
| End-to-end | 15 / 25 / 50 | 10 | 8 | Decoder `5e-5`; encoder `1e-5` | 3 | Mở 2 stage cuối từ đầu; caption tối đa 20 token |

### Lý do chọn cấu hình lần 2

Đây là các giả thuyết để kiểm tra bằng run mới, không phải kết luận rằng giảm
learning rate chắc chắn sẽ cải thiện model:

- **Baseline:** ở v1, train loss tiếp tục giảm nhưng validation loss đạt thấp
  nhất `2.2604` tại epoch 8 rồi tăng nhẹ ở epoch 9–10 (`2.2699`, `2.2772`).
  Giảm head LR từ `1e-4` xuống `5e-5` nhằm thử cập nhật decoder thận trọng hơn
  và xem có giảm khoảng cách train/validation hay không; encoder LR giữ nguyên.
- **End-to-end:** ở v1, validation loss tốt nhất quanh epoch 8 rồi tăng ở các
  epoch tiếp theo trong các mức sigma đã ghi. Giảm decoder LR từ `1e-4` xuống
  `5e-5`, giữ encoder LR `1e-5`, để thử giảm dao động/overfitting khi decoder
  học trên ảnh nhiễu.
- **DnCNN:** validation loss và PSNR của v1 dao động đáng kể. Giảm LR từ
  `1e-3` xuống `5e-4` để thử bước cập nhật nhỏ hơn; mục tiêu là kiểm tra độ ổn
  định của validation PSNR, không mặc định validation loss sẽ giảm đều.

Seed `42`; không giới hạn số mẫu. Dùng `train.csv` và `validation.csv`.
Baseline run ngày 2026-12-01; các run sigma 15 hoàn tất ngày 2026-12-01,
sigma 25 và 50 hoàn tất ngày 2026-12-02.

### Log, checkpoint và validation của lần 2

Các artifact của run này nằm trong các thư mục versioned `training_history-v2/`
và `model_weight-v2/`; giữ chúng riêng để đối chiếu với lần train thứ nhất.
Metric validation lấy từ history CSV; checkpoint DnCNN được chọn theo PSNR
validation cao nhất, captioner theo validation loss thấp nhất.

| Model / sigma | History CSV | Checkpoint | Epoch tốt nhất | Validation loss | Validation PSNR | Validation SSIM |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Baseline | `data/processed/training_history-v2/baseline_20261201_204918_497258.csv` | `data/processed/model_weight-v2/caption_weights.pt` | 10 | 2.3588 | — | — |
| DnCNN / 15 | `data/processed/training_history-v2/dncnn_sigma15_20261201_212914_450356.csv` | `data/processed/model_weight-v2/dncnn_weights_noise_15.pt` | 12 | 35.2788 | 33.3664 dB | 0.8927 |
| End-to-end / 15 | `data/processed/training_history-v2/end2end_sigma15_20261201_232727_917950.csv` | `data/processed/model_weight-v2/end2end_caption_weights_sigma15.pt` | 10 | 2.3751 | — | — |
| DnCNN / 25 | `data/processed/training_history-v2/dncnn_sigma25_20261202_102135_913076.csv` | `data/processed/model_weight-v2/dncnn_weights_noise_25.pt` | 14 | 73.4514 | 30.1718 dB | 0.8436 |
| End-to-end / 25 | `data/processed/training_history-v2/end2end_sigma25_20261202_121900_490786.csv` | `data/processed/model_weight-v2/end2end_caption_weights_sigma25.pt` | 9 | 2.3823 | — | — |
| DnCNN / 50 | `data/processed/training_history-v2/dncnn_sigma50_20261202_125635_078177.csv` | `data/processed/model_weight-v2/dncnn_weights_noise_50.pt` | 13 | 128.8243 | 27.8160 dB | 0.7854 |
| End-to-end / 50 | `data/processed/training_history-v2/end2end_sigma50_20261202_144048_381162.csv` | `data/processed/model_weight-v2/end2end_caption_weights_sigma50.pt` | 9 | 2.4096 | — | — |

### Benchmark của lần 2

Benchmark v7 lưu tại `data/processed/eval_results-v2/`:
`summary_metrics.csv`, `per_image_results.csv`,
`bleu_comparison.png`, `latency_comparison.png`,
`dncnn_restoration_quality.png` và `quality_vs_sigma_curves.png`.
Summary CSV được tạo ngày 2026-12-02 16:39. BLEU dưới đây là trung bình theo
ảnh; PSNR/SSIM chỉ áp dụng cho DnCNN.

| Sigma | Pipeline | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | PSNR | SSIM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 | Baseline | 0.5755 | 0.4066 | 0.2960 | 0.2028 | — | — |
| 15 | DnCNN + baseline | 0.5735 | 0.4074 | 0.2974 | 0.2054 | 24.9515 dB | 0.6245 |
| 15 | End-to-end | 0.5785 | 0.4136 | 0.2994 | 0.2028 | — | — |
| 25 | Baseline | 0.5540 | 0.3782 | 0.2681 | 0.1767 | — | — |
| 25 | DnCNN + baseline | 0.5549 | 0.3760 | 0.2678 | 0.1783 | 21.5189 dB | 0.4893 |
| 25 | End-to-end | 0.5885 | 0.4165 | 0.3014 | 0.2078 | — | — |
| 50 | Baseline | 0.4838 | 0.2894 | 0.1878 | 0.1194 | — | — |
| 50 | DnCNN + baseline | 0.4892 | 0.2940 | 0.1924 | 0.1208 | 16.7852 dB | 0.3034 |
| 50 | End-to-end | 0.5448 | 0.3610 | 0.2469 | 0.1623 | — | — |

Baseline sigma 0 và 75 cũng có trong benchmark để tham chiếu, nhưng không có
checkpoint DnCNN/end-to-end tương ứng nên không phải so sánh đủ ba pipeline.

## Lần train thứ 3 — cấu hình đề xuất, chưa chạy

**Mục này ghi thêm cấu hình dự kiến cho lần 3; không thay thế hoặc chỉnh sửa
tham số, log hay kết quả của lần 1 và lần 2.** `main.py` hiện đặt
`NOISE_LEVEL = 50`, nên nếu giữ nguyên giá trị này thì DnCNN và end-to-end của
lần chạy từ source sẽ train ở sigma 50. Baseline là ảnh sạch.

### Cặp tham số dự kiến

| Model | Noise level | Epoch tối đa | Batch size | Learning rate | Patience | Tham số khác |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Baseline | Ảnh sạch | 15 | 8 | Head `5e-5`; encoder `1e-5` | 3 | ResNet-18; mở 2 stage cuối sau epoch 3; caption tối đa 20 token |
| DnCNN | 50 theo `NOISE_LEVEL` | 15 | 8 | `2.5e-4` (LR khởi đầu) | 5 | 17 layers; patch 64×64; AdamW; ReduceLROnPlateau |
| End-to-end | 50 theo `NOISE_LEVEL` | 15 | 8 | Decoder `5e-5`; encoder `1e-5` | 3 | Mở 2 stage cuối từ đầu; caption tối đa 20 token |

Seed `42`; không giới hạn số mẫu. Dùng `train.csv` và `validation.csv`.
Các tham số không nêu thay đổi được giữ như lần 2.

### Lý do chọn cấu hình lần 3

- **Baseline:** ở lần 2, validation loss còn giảm đến epoch 10 (`2.3588`), là
  epoch cuối. Giữ LR head `5e-5` và tăng giới hạn lên 15 epoch để xem loss có
  tiếp tục cải thiện hay không; patience 3 vẫn dừng sớm nếu validation ngừng tốt.
- **End-to-end:** validation loss lần 2 còn giảm đến epoch 10 ở sigma 15, và
  đạt thấp nhất quanh epoch 9–10 ở sigma 25/50. Giữ decoder LR `5e-5`, tăng
  giới hạn lên 15 epoch, để early stopping xác định điểm dừng.
- **DnCNN:** PSNR tốt nhất của lần 2 xuất hiện ở epoch 12 (sigma 15), 14
  (sigma 25) và 13 (sigma 50). LR `5e-4` lần 2 và `1e-3` lần 1 cho kết quả
  gần nhau, không có mức nào thắng đồng đều. Thử `2.5e-4` làm điểm thứ ba trong
  chuỗi giảm một nửa `1e-3 → 5e-4 → 2.5e-4`; giữ nguyên epoch/patience để so
  LR khởi đầu công bằng hơn. Scheduler vẫn có thể giảm LR trong quá trình train.

So sánh các run bằng validation loss của captioner và validation PSNR/SSIM của
DnCNN. Không dùng benchmark test để chọn tham số. Sau khi hoàn tất, thêm log,
checkpoint và benchmark thực tế vào mục run 3; hiện chưa có kết quả nào được
ghi cho cấu hình dự kiến này.
