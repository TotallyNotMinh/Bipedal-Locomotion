# Chạy project trên Modal (GPU L40S)

[Modal](https://modal.com/docs) là dịch vụ GPU serverless: không cần SSH hay xin quota, mỗi lệnh chạy
trong một container có GPU. `scripts/modal_app.py` đóng gói môi trường (Python 3.12, các thư viện đã
pin, model G1) và chạy một lệnh bất kỳ của repo trên **1× L40S, 8 CPU, 64 GB RAM**. Thư mục `runs/`
được lưu trên Modal Volume `g1-runs` nên checkpoint không mất khi container tắt.

## Chi phí (tham khảo, theo [modal.com/pricing](https://modal.com/pricing) ngày 2026-12-18)

| Tài nguyên | Giá/giờ |
|---|---|
| L40S | ~1.99 USD |
| 8 CPU cores | ~0.38 USD |
| 64 GB RAM | ~0.51 USD |
| **Tổng** | **~2.9 USD/giờ** |

Toàn bộ kế hoạch (khoảng 25–35 giờ GPU) tốn khoảng 70–100 USD. Gói Starter miễn phí 30 USD mỗi tháng.
Cần thêm thẻ thanh toán thì mới dùng được GPU. Hãy đặt giới hạn chi tiêu (spend limit) trong
Settings → Usage.

## Giới hạn cần biết

- **Mỗi lần chạy tối đa 24 giờ.** Curriculum (7–13 giờ) và study (12–14 giờ) đều nằm trong giới hạn
  này. Nếu bị cắt giữa chừng thì chạy lại đúng lệnh cũ: các supervisor đọc `state.json` và chạy tiếp.
- **Dừng job:** `modal app stop <app-id>`. File `STOP` không dùng được ở đây, vì container đang chạy
  không thấy file mới đưa lên Volume. Dừng kiểu này sẽ mất phần đang dở của block hiện tại. Lần chạy
  sau sẽ bắt đầu lại từ block đã lưu gần nhất.
- Code được tải lên **từ máy bạn mỗi lần chạy**. Sửa code ở local là lần chạy sau dùng bản mới ngay.

## 1. Cài đặt (một lần, trên laptop)

```bash
cd Bipedal-Locomotion && git checkout feature/temporal-study
pip install modal          # hoặc: ~/.venvs/g1/bin/pip install modal
modal setup                # mở trình duyệt để đăng nhập
modal volume create g1-runs --version=2
```

Lần chạy đầu tiên, Modal sẽ build image. Bước này mất khoảng 5–10 phút. Các lần sau dùng lại image
đã build.

## 2. Smoke test (bắt buộc, khoảng 10–15 phút)

```bash
modal run scripts/modal_app.py --cmd "python -m pytest -q tests/test_temporal_study.py tests/test_g1_v3_env.py tests/test_periodic_v3_reward.py"

modal run scripts/modal_app.py --cmd "python scripts/train_kaggle.py --smoke --require-gpu \
  --v3-stage configs/stages/periodic_v3_T_robust.json --history-steps 5 --privileged-critic \
  --output-dir runs/smoke && grep actor_observation_dim runs/smoke/m1_config.json"
```

Smoke test phải in `nvidia-smi` với `NVIDIA L40S`, và ra `"actor_observation_dim": 571`. Nếu bước
nào lỗi, sửa xong rồi mới chạy các job dài.

## 3. Train base S1→S3

```bash
modal run --detach scripts/modal_app.py --cmd "python -u scripts/run_v3_curriculum.py \
  --run-dir runs/curriculum --start-stage S1 --gamma 0.97 --seed 42 --max-blocks 30 --patience 8 --stop-after S3"
```

`--detach` giúp job tiếp tục chạy khi bạn tắt terminal hoặc laptop. Theo dõi tiến độ:

```bash
modal app list                                        # lấy app-id
modal app logs <app-id>                               # log trực tiếp
modal volume get g1-runs curriculum/curriculum.log - # xem log từng test
modal volume get g1-runs curriculum/state.json -     # trường passed_checkpoint khi S3 pass
```

Đường dẫn trên Volume **không có** tiền tố `runs/`, vì Volume được mount chính tại `runs/`.

Ghi lại thời gian block đầu tiên để ước lượng tổng thời gian.

## 4. Study và phân tích

```bash
modal run --detach scripts/modal_app.py --cmd "python -u scripts/run_temporal_study.py \
  --run-dir runs/study --base-checkpoint <passed_checkpoint từ state.json>"

modal run scripts/modal_app.py --cmd "python scripts/analyze_temporal_study.py --run-dir runs/study"
```

Dùng nguyên giá trị `passed_checkpoint` trong `state.json`. Giá trị này có thể là đường dẫn tuyệt
đối trong container (`/root/repo/runs/...`) hoặc đường dẫn tương đối `runs/...`. Cả hai đều chạy
được, vì lệnh được chạy từ `/root/repo`.

## 5. Tải kết quả về laptop

```bash
modal volume get g1-runs study ./runs/study
modal volume get g1-runs curriculum ./runs/curriculum
```

Sau đó chạy video so sánh (`render_compare_video.py`) và demo bàn phím (`teleop_v3.py`) trên laptop.

## Đổi GPU

Đặt biến môi trường `G1_MODAL_GPU` trước lệnh `modal run`, ví dụ `G1_MODAL_GPU=A100-80GB modal run ...`.
Các lựa chọn: `L40S` (mặc định), `A100-40GB`, `A100-80GB`, `H100`. Xem
[modal.com/docs/guide/gpu](https://modal.com/docs/guide/gpu).
