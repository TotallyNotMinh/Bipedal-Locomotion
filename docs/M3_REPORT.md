# Báo cáo kết quả M3: actor ghép thẳng lịch sử (`K = 5`)

Ngày chạy: 31/12/2026 – 01/01/2027. Nhánh: `feature/obs-frame-stacking`. Kế hoạch chung: [PLAN.md](PLAN.md).

## 1. Tóm tắt

- **Đất phẳng (S1 → S3):** M3 đạt **8/8** test ở cuối S3 (S3 block 7), gồm đứng, đi các hướng, vừa đi vừa quay và chạy 2.0 m/s.
- **Terrain 0.25 (`102.4M` step fine-tune):** nâng số test đạt từ **9/35 (zero-shot) lên 19/35 (+10 test)**.
  - Trên 3 địa hình mượt (`flat`, `gentle_slopes`, `rolling_hills`), M3 đạt **18/18** test đứng/đi/quay với tỉ lệ sống 99–100%.
  - `run2p0` giảm khi fine-tune trên mixed terrain (flat `100% → 48%`, gentle `63%`, rolling `19%`).
- **Chưa giải quyết được:** `rough_terrain` đạt **0/7** (4% đứng, 0% di chuyển); `steep_slopes_obstacles` đạt **1/7** (`96%` đứng đạt, 0–9% di chuyển).

## 2. Model

Ghép thẳng observation hiện tại (`106`) với 5 cặp `(observation, action)` gần nhất (`5 × 135 = 675`), thành đầu vào `781` chiều cho MLP `512 → 256 → 128` (không qua encoder).

| | Số tham số (xấp xỉ) | Đầu vào |
|---|---|---|
| Actor M3 | ~572k | `o_t` (106) + 5 bước `(o, a)` (675) = 781 |
| Critic (giống nhau ở cả 4 model) | ~280k | 224 giá trị đặc quyền, không có lịch sử |

## 3. Thiết lập (Kaggle `2 × T4`)

| | Flat (S1 → S2 → S3) | Fine-tune terrain (`d = 0.25`) |
|---|---|---|
| Số env | 8.192 (`--devices 2`) | 20.480 (`--devices 2`) |
| Số step | 31 block × 49.152.000 = 1.523.712.000 | 102.400.000 (61.44M + resume 40.96M) |
| Lên stage | `--promote fixed` (8 / 16 / 7 block, 5 block `S2_loose`) | từ `S3_block07/train/checkpoints/000049152000` |
| Stage config | `periodic_v3_S1..S3.json` | `periodic_v3_S3.json` |
| Seed / γ / minibatch | `42 + block` / `0.97` / `32` | `1949594168` (`+1` khi resume) / `0.97` / `32` |
| Tốc độ trên 2 × T4 | ~76 phút / block (gồm eval) | ~5.220 step/s (~5.5 giờ cho 102.4M) |

Notebook chạy:
- Flat + khởi đầu terrain: [Kaggle_Obs_Frame_Stacking_2GPU.ipynb](../notebooks/Kaggle_Obs_Frame_Stacking_2GPU.ipynb)
- Resume phần còn lại (`61.44M → 102.4M`) + eval: [Kaggle_M3_Resume_Terrain_2GPU.ipynb](../notebooks/Kaggle_M3_Resume_Terrain_2GPU.ipynb)

## 4. Kết quả Terrain (`d = 0.25`)

Đánh giá 100 trial × 20 s mỗi ô (`survival % / err1s m/s`, ✅ = đạt gate).

### 4.1. Zero-shot (từ `S3_block07/train/checkpoints/000049152000`)

| Terrain | stand | walk 0.5 | walk 1.0 | back 0.4 | side 0.3 | turn | run 2.0 | Passed |
|---|---|---|---|---|---|---|---|---|
| flat | ✅ 100% / 0.02 | ✅ 100% / 0.03 | ✅ 100% / 0.07 | ✅ 100% / 0.04 | ✅ 100% / 0.04 | ✅ 100% / 0.02 | ✅ 100% / 0.21 | 7/7 |
| gentle_slopes | ❌ 49% / 0.54 | ❌ 100% / 0.13 | ✅ 100% / 0.12 | ❌ 89% / 0.23 | ❌ 100% / 0.16 | ❌ 92% / 0.27 | ❌ 61% / 0.34 | 1/7 |
| rolling_hills | ❌ 48% / 0.59 | ❌ 86% / 0.29 | ✅ 99% / 0.13 | ❌ 70% / 0.39 | ❌ 64% / 0.61 | ❌ 76% / 0.34 | ❌ 62% / 0.28 | 1/7 |
| rough_terrain | ❌ 0% / 1.40 | ❌ 0% / 1.41 | ❌ 0% / 1.42 | ❌ 0% / 1.42 | ❌ 0% / 1.41 | ❌ 0% / 1.41 | ❌ 0% / 1.46 | 0/7 |
| steep_slopes_obstacles | ❌ 0% / 1.22 | ❌ 7% / 1.14 | ❌ 0% / 1.38 | ❌ 0% / 1.34 | ❌ 1% / 1.15 | ❌ 0% / 1.25 | ❌ 0% / 1.48 | 0/7 |

**Tổng zero-shot:** **9/35** đạt — tỉ lệ sống trung bình **51.5%**, sai số trung bình **0.678 m/s**.

### 4.2. Sau fine-tune (`102.4M` step tích lũy)

| Terrain | stand | walk 0.5 | walk 1.0 | back 0.4 | side 0.3 | turn | run 2.0 | Passed |
|---|---|---|---|---|---|---|---|---|
| flat | ✅ 100% / 0.02 | ✅ 100% / 0.03 | ✅ 100% / 0.07 | ✅ 100% / 0.06 | ✅ 100% / 0.06 | ✅ 100% / 0.03 | ❌ 48% / 0.28 | 6/7 |
| gentle_slopes | ✅ 100% / 0.02 | ✅ 100% / 0.04 | ✅ 100% / 0.08 | ✅ 100% / 0.04 | ✅ 100% / 0.06 | ✅ 100% / 0.03 | ❌ 63% / 0.27 | 6/7 |
| rolling_hills | ✅ 100% / 0.03 | ✅ 100% / 0.04 | ✅ 100% / 0.07 | ✅ 100% / 0.07 | ✅ 100% / 0.07 | ✅ 99% / 0.04 | ❌ 19% / 0.35 | 6/7 |
| rough_terrain | ❌ 4% / 1.17 | ❌ 0% / 1.23 | ❌ 0% / 1.30 | ❌ 0% / 1.33 | ❌ 0% / 1.35 | ❌ 0% / 1.22 | ❌ 0% / 1.37 | 0/7 |
| steep_slopes_obstacles | ✅ 96% / 0.06 | ❌ 1% / 1.29 | ❌ 0% / 1.41 | ❌ 0% / 1.07 | ❌ 9% / 0.60 | ❌ 1% / 0.92 | ❌ 0% / 1.48 | 1/7 |

**Tổng fine-tuned:** **19/35** đạt — tỉ lệ sống trung bình **58.3%**, sai số trung bình **0.502 m/s**.

## 5. Nhận xét chính

- **Cải thiện rõ trên địa hình mượt:** `gentle_slopes` (`1/7 → 6/7`) và `rolling_hills` (`1/7 → 6/7`) đều đạt 99–100% sống và sai số `0.02–0.08 m/s` cho toàn bộ các lệnh đứng/đi/lùi/ngang/quay.
- **Suy giảm `run2p0` trên `flat` (`100% → 48%`):** `flat + run` chỉ chiếm ~7% rollout trong `mixed` terrain, trong khi chạy 2.0 m/s trên các làn dốc/gồ ghề liên tục ngã và kéo gait chạy của policy mù lệch khỏi cân bằng trên đất phẳng (cộng thêm một lần reset optimizer khi resume ở mốc 61.44M).
- **Giới hạn chung ở `rough_terrain` (0/7) và `steep_slopes_obstacles` (1/7):** độ nhấc chân thực tế (`apex = 3.5–7.0 cm`) thấp hơn rãnh/vật cản ở `d = 0.25` (8–11 cm), kết hợp với luật kết thúc ngay khi ống chân chạm vật cản.
