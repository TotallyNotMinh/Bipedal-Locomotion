# Hướng dẫn setup AWS L40S (`g6e.2xlarge`)

Máy: 1× NVIDIA L40S 48 GB, 8 vCPU, 64 GB RAM. Mỗi lần train dùng một GPU. 64 GB RAM đủ cho
bước compile JAX (bước này từng bị OOM trên laptop). Tổng thời gian cho cả study ước tính
khoảng 1–1.5 ngày GPU. Hãy kiểm tra lại con số này bằng thời gian của block đầu tiên.

Xem thêm: [TEMPORAL_STUDY.md](TEMPORAL_STUDY.md) và [PLAN.md](PLAN.md).

---

## 1. Chuẩn bị tài khoản AWS (làm sớm, có thể mất 1–2 ngày)

1. Vào **Service Quotas → Amazon EC2**, chọn region **us-east-1** hoặc **us-west-2**.
2. Tìm **"Running On-Demand G and VT instances"** và xin tăng lên **≥ 8**. Đơn vị là vCPU,
   không phải số máy.
3. Đợi email duyệt. Chưa có quota thì không launch được instance.
4. Vào **Billing → Budgets** và đặt cảnh báo chi phí, ví dụ 150 USD.

## 2. Launch instance

EC2 → **Launch instance**:

| Mục | Chọn |
|---|---|
| Name | `g1-l40s` |
| AMI | **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)** (đã có driver NVIDIA) |
| Instance type | **`g6e.2xlarge`** |
| Key pair | Tạo mới, tải file `.pem` về |
| Network | Security group chỉ mở **SSH (22)** từ **My IP** |
| Storage | **150 GB gp3** |

Giá on-demand khoảng 2 USD/giờ. Đây là con số ước chừng, cần kiểm tra lại trên trang giá AWS.
**Stop máy khi không chạy.** Stop thì ổ đĩa vẫn được giữ. Terminate thì mất toàn bộ dữ liệu.
Mỗi lần Start lại, public IP sẽ đổi, trừ khi gắn Elastic IP.

## 3. SSH vào máy

```bash
chmod 400 ~/Downloads/g1-key.pem
ssh -i ~/Downloads/g1-key.pem ubuntu@<PUBLIC_IP>
```

## 4. Cài công cụ hệ thống

```bash
sudo apt update && sudo apt install -y git tmux ffmpeg libegl1 libgl1 htop
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv tự tải Python 3.12
source ~/.bashrc
nvidia-smi                                          # phải thấy "NVIDIA L40S", khoảng 46–48 GB
```

## 5. Lấy code

```bash
git clone https://github.com/TotallyNotMinh/Bipedal-Locomotion.git
cd Bipedal-Locomotion
git checkout feature/temporal-study
```

Nếu repo là private, dùng GitHub **Personal Access Token** thay cho mật khẩu.

## 6. Tạo môi trường Python

```bash
M1_VENV=$HOME/.venvs/g1 bash setup_m1_kaggle.sh
```

Script này tạo venv Python 3.12, cài đúng các phiên bản đã pin (JAX CUDA 12, Brax, MuJoCo/MJX,
Playground) và tải model G1. Cuối cùng nó in `jax.devices()`. Kết quả phải có `CudaDevice(id=0)`.

Thêm các biến môi trường vào `~/.bashrc`:

```bash
cat >> ~/.bashrc <<'EOF'
export PYTHON=$HOME/.venvs/g1/bin/python
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
EOF
source ~/.bashrc
```

## 7. Kiểm tra trước khi chạy dài (bắt buộc)

```bash
# 1. Unit tests
$PYTHON -m pytest -q tests/test_temporal_study.py tests/test_g1_v3_env.py tests/test_periodic_v3_reward.py

# 2. Benchmark GPU (dữ liệu giả, chỉ để xác nhận JAX chạy trên GPU)
$PYTHON scripts/benchmark_gpu.py --batch-size 8192

# 3. Smoke test: 2 lượt cập nhật PPO thật, có history K=5 và friction/push
$PYTHON scripts/train_kaggle.py --smoke --require-gpu \
  --v3-stage configs/stages/periodic_v3_T_robust.json \
  --history-steps 5 --privileged-critic --output-dir runs/smoke
grep actor_observation_dim runs/smoke/m1_config.json   # phải ra 571
```

Smoke test mất khoảng 10 phút, phần lớn là thời gian compile. Nếu bước nào lỗi, sửa xong rồi
mới chạy các job dài.

## 8. Train lại base S1→S3 trong tmux

```bash
tmux new -s train
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/curriculum --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8 --stop-after S3
# Thoát tmux mà job vẫn chạy: Ctrl+B rồi D
# Vào lại tmux:               tmux attach -t train
```

Theo dõi:

```bash
tail -f runs/curriculum/curriculum.log
watch -n 5 nvidia-smi
```

Ghi lại thời gian của block đầu tiên (49M bước cộng gate test) để ước lượng tổng thời gian.
Supervisor tự dừng khi S3 pass. Checkpoint S3 nằm ở trường `passed_checkpoint` trong
`runs/curriculum/state.json`.

## 9. Chạy study và phân tích

```bash
tmux new -s study
$PYTHON -u scripts/run_temporal_study.py --run-dir runs/study \
  --base-checkpoint <passed_checkpoint từ runs/curriculum/state.json>
# khi chạy xong:
$PYTHON scripts/analyze_temporal_study.py --run-dir runs/study
```

- **Tạm dừng:** `touch runs/study/STOP`.
- **Chạy tiếp:** xóa file `STOP` rồi chạy lại đúng lệnh cũ. Tiến độ được lưu trong
  `runs/study/state.json`.

## 10. Lấy kết quả về laptop

Chạy trên laptop:

```bash
rsync -avz -e "ssh -i ~/Downloads/g1-key.pem" \
  ubuntu@<PUBLIC_IP>:~/Bipedal-Locomotion/runs/ ./runs/
```

Video so sánh (`render_compare_video.py`) và demo bàn phím (`teleop_v3.py`) chạy được trên laptop
với các checkpoint vừa tải về.

## Phương án dự phòng

Nếu không xin được quota G hoặc region hết L40S, dùng **`g5.2xlarge`** (A10G 24 GB). Máy này chậm
hơn khoảng 2–3 lần, nên giảm số seed của study xuống còn 2.

## Thực tế đã chạy (12/2026)

Hai lỗi gặp khi tạo máy: quota chỉ có ở us-east-1, và g6e (L40S) báo *Insufficient capacity*. Vì
vậy đã dùng **`g5.2xlarge`** (A10G 24 GB, 8 vCPU, 30 GB RAM), cùng AMI *Deep Learning OSS Nvidia
Driver AMI GPU PyTorch (Ubuntu 26.04)*. Ổ 200 GB, thêm swap 48 GB (`/swapfile`).

- **Tốc độ:** khoảng 23k bước/s.
    - 1 block (49M bước) mất khoảng 42–45 phút.
    - 1 gate test mất khoảng 5 phút.
    - 1 job của study (2 block cộng 19 bài đánh giá) mất khoảng 3 giờ.
- **Script chạy trên server**, nằm trong `scripts/aws/`, chép ra thư mục gốc repo trên server rồi
  chạy trong tmux:

| Script | tmux session | Việc |
|---|---|---|
| `run_curriculum.sh` | `train` | S1→S3, dừng khi S3 pass |
| `run_study.sh` | `study` | Study 3 seed từ checkpoint S3 |
| `after_study.sh` | `after_study` | Chờ `study` xong, đánh giá lại base, rồi chạy `run_study_5seeds.sh` (thêm seed 3–4) |

```bash
cp scripts/aws/run_study.sh . && tmux new -d -s study ./run_study.sh
tmux ls                       # các job đang chạy
tmux attach -t study          # xem trực tiếp, thoát bằng Ctrl+B rồi D
```

Log nằm ở `runs/<run>/curriculum.log` và `logs/*_console.log`.

### Báo tiến độ qua Telegram

`scripts/notify_telegram.py` chỉ dùng thư viện chuẩn của Python, không cần cài thêm gì. Nó:
- chuyển tiếp từng dòng mới của `runs/curriculum/curriculum.log` và `runs/study/curriculum.log`;
- trả lời lệnh `/status`;
- gửi heartbeat 3 giờ một lần;
- báo khi không còn tmux session nào.

Ý nghĩa biểu tượng:

| Biểu tượng | Ý nghĩa |
|---|---|
| ✅ | Một bài test đạt |
| ❌ | Một bài test chưa đạt. Bình thường trong lúc stage đang train |
| 🎉 | Stage pass, hoặc study xong |
| ⚠️ | Lỗi thật: crash hoặc supervisor dừng |

Cài đặt:

```bash
# 1. Tạo bot với @BotFather, nhắn bot một tin, lấy chat id từ
#    https://api.telegram.org/bot<TOKEN>/getUpdates
printf 'TG_TOKEN=<token>\nTG_CHAT_ID=<chat id>\n' > ~/.tg_notify.env && chmod 600 ~/.tg_notify.env
python3 scripts/notify_telegram.py --test            # gửi thử một tin
# 2. Chạy nền như một service, tự khởi động lại:
sudo cp scripts/aws/tg-notify.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now tg-notify
```

**Không commit token.** Token chỉ nằm trong `~/.tg_notify.env` trên server. Nếu lộ, gửi `/revoke`
cho @BotFather.

### Sự cố thường gặp

- **SSH `Permission denied (publickey)`:** sai file `.pem`, vì instance được tạo với key pair khác.
  Dùng thêm `-o IdentitiesOnly=yes`. File key phải có quyền `chmod 400`.
- **SSH `Connection timed out`:**
    - Thường do IP nhà đổi, trong khi Security Group chỉ cho phép "My IP". Vào EC2 → Security →
      Inbound rules → SSH → Source = My IP.
    - Nếu instance đã bị stop thì Public IP cũng đổi theo.
    - Job vẫn chạy bình thường trong lúc này. Dùng `/status` trên Telegram để kiểm tra.
- **`git pull` báo lỗi "untracked files would be overwritten":** đó là các file đã `scp` lên tay.
  So sánh với bản trong repo, rồi xóa hoặc dời file đó đi trước khi pull.
- **Tránh đổi code trong lúc study đang chạy.** Mỗi block khởi động lại Python và đọc code mới.
  Chỉ pull những bản sửa không làm đổi quá trình train.
- **Nhớ tắt instance khi xong việc**, vì g5.2xlarge tốn khoảng $1.2/giờ. Trước khi tắt, chạy
  rsync để lấy `runs/` về máy.
