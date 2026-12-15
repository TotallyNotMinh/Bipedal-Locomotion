# Huấn luyện M1 trên Kaggle — PLAN-v2

`train_kaggle.py` chỉ huấn luyện **M1**. Terrain curriculum, M2–M4 và các bài test nhiễu động không nằm trong bản baseline này. `benchmark_gpu.py` là benchmark tổng hợp cũ, không đo PPO.

## Chạy notebook

1. Upload `Bipedal-Locomotion-M1.zip` lên **Kaggle Dataset** (để Private nếu không muốn công khai). Import `Kaggle_M1.ipynb` vào notebook, rồi thêm dataset bằng **Add Input**. Nếu bạn đã clone repo trong Kaggle, có thể dùng các lệnh bên dưới thay cho import.
2. Bật **GPU** và **Internet**. Mặc định chỉ dùng **một** GPU kể cả khi Kaggle cấp hai; VRAM của hai thiết bị không cộng thành một. Setup tạo Python 3.12 riêng ở `/tmp/m1-venv`, cài lock và tải asset G1 đúng commit. Không chạy `setup_kaggle.sh` cũ.
3. Chạy setup → smoke → pilot. Chỉ mở rộng budget khi đã đo thực tế. Lưu notebook outputs trong `/kaggle/working/` và dùng Save Version / tải checkpoint để giữ kết quả giữa các phiên.

```bash
# Tại root repo (sao chép repo vào /kaggle/working nếu cần).
bash setup_m1_kaggle.sh
P=/tmp/m1-venv/bin/python
export JAX_COMPILATION_CACHE_DIR=/tmp/m1-jax-cache JAX_PLATFORMS=cuda
$P -u scripts/train_kaggle.py --require-gpu --smoke \
  --output-dir /kaggle/working/m1_smoke
$P -u scripts/train_kaggle.py --require-gpu --num-envs 512 --seed 42 \
  --steps 1024000 --output-dir /kaggle/working/m1_pilot_seed42
$P -u scripts/train_kaggle.py --require-gpu --eval-only \
  --restore /kaggle/working/m1_pilot_seed42/checkpoints/000001024000 \
  --output-dir /kaggle/working/m1_gate_a_seed42
```

`--smoke` chỉ kiểm tra rollout, gradient update, checkpoint, load và inference; không sinh ra dáng đi ổn định. Pilot 1.024.000 quyết định cũng **không phải** ngưỡng hội tụ. Xem `metrics.jsonl`: `training/sps` tính cả rollout lẫn optimizer; lần đầu gồm biên dịch, dùng các khoảng sau để ước lượng throughput ổn định. Đo VRAM trên đúng Kaggle GPU với `nvidia-smi` trong suốt pilot. Nếu OOM, giảm `--num-envs` xuống 256 và benchmark lại. Chỉ thử `--devices 2` sau khi một GPU chạy được và đo lại thông lượng. Ngân sách phải chia hết cho `num_envs × 20 × số checkpoint` để Brax không làm tròn âm thầm.

`--restore` trong chế độ train là **warm start**: nạp actor, critic và normalization; optimizer, RNG và bộ đếm bước bắt đầu lại. Dùng thư mục output mới. Không gộp warm start vào chiến dịch nghiên cứu như một resume chính xác. Không nạp checkpoint không đáng tin.

## Cấu hình baseline

- **Vật lý:** asset G1 **29 actuator** của Playground, mặt phẳng; 2 ms bước vật lý, 20 ms quyết định, action repeat 1. Cả hai cặp tiếp xúc chân–sàn có hai hệ số ma sát trượt đặt bằng **1.0** trong model đã compile. Không push/domain randomization/terrain curriculum trong M1 này. Số actuator thật khác mô tả placeholder 23 của repo; không được trộn checkpoints giữa hai cấu hình.
- **Quan sát:** 103 chiều: vận tốc thẳng và góc thân, gravity, lệnh vận tốc, vị trí/ vận tốc khớp, **hành động vừa thực hiện**, pha bước. Không cửa sổ lịch sử, không đưa tham số ma sát hoặc trạng thái đặc quyền vào actor/critic. Hai MLP 256×256. Timeout observation là dữ liệu nội bộ của PPO để bootstrap, không phải đầu vào policy.
- **Điều khiển:** mục tiêu bộ điều khiển vị trí là `q_default + 0.5 × action`; tác động thực dùng giới hạn của asset. PPO học theo phân phối lệnh vận tốc joystick upstream; Gate A luôn cố định `[0.5, 0, 0]`.
- **Reward:** giữ nguyên công thức của task flat-ground pinned: tracking vận tốc thẳng `+1.0` và yaw `+0.75`, pha bước `+1.0`, thời gian chân trên không `+2.0`; phạt lệch thân `−2.0`, trượt chân `−0.25`, lệch pose/giới hạn khớp, va chạm và termination `−100`, rồi nhân tổng với `dt=0.02`. Torque, action-rate, dof-acc và năng lượng có trọng số 0 trong bản reference (xem đủ hệ số trong `m1_config.json`).
- **Episode:** fall, self-contact theo upstream, hoặc trạng thái không hữu hạn là terminal; hết 1.000 quyết định là truncation. PPO cộng `γV(o_final)` chỉ vào timeout trước reset và cắt trace GAE tại biên. Không bootstrap từ quan sát đầu episode mới.
- **Gate A:** 100 trial độc lập với seed đánh giá cố định; pass nếu ≥90 trial đủ 20 giây **và** mean planar tracking error <0,25 m/s. Mọi trial được tính đủ 1.000 bước, lỗi giới hạn 1,5 m/s và từ bước ngã trở đi gán 1,5 m/s. `gate_a.json` lưu cả từng trial và SHA‑256 của checkpoint. Kết quả trên pilot là development, không phải test held-out của chiến dịch M1–M4.

Chỉ freeze budget, reward, PPO và seed sau pilot; dùng cùng cấu hình đã freeze cho từng seed. Benchmark Kaggle, hội tụ, Gate A của model đã train và các gate nhiễu động vẫn cần chạy thật.

## M1 trên cả 5 địa hình của repo

Dùng `Kaggle_M1_Mixed.ipynb` với dataset `Bipedal-Locomotion-M1-Mixed.zip`, hoặc thêm `--terrain mixed` vào CLI. `--terrain flat` vẫn là baseline Gate A nguyên bản. Mixed dùng một policy M1, cùng observation/action như bản flat, không đưa terrain ID/heightmap vào policy. Năm loại từ `configs/terrain.yaml` được nạp vào cùng một MuJoCo heightfield: mỗi lần reset chọn đều một loại, bias có thể xuất hiện ở số bước vì mỗi loại có độ dài episode khác nhau. Giữ toàn bộ trục X và dùng dải trung tâm tối đa 48 m theo Y của từng địa hình để tạo các làn riêng. Reward nhịp bước đo độ cao chân **so với mặt đất tại chân**, không so với cao độ thế giới.

```bash
$P -u scripts/train_kaggle.py --require-gpu --terrain mixed --difficulty 0.25 --smoke \
  --output-dir /kaggle/working/m1_mixed_smoke
$P -u scripts/train_kaggle.py --require-gpu --terrain mixed --difficulty 0.25 --num-envs 64 \
  --steps 1024000 --seed 42 --output-dir /kaggle/working/m1_mixed_pilot_seed42
CKPT=/kaggle/working/m1_mixed_pilot_seed42/checkpoints/000001024000
$P -u scripts/train_kaggle.py --require-gpu --terrain mixed --difficulty 0.25 --eval-only \
  --restore "$CKPT" --output-dir /kaggle/working/m1_mixed_eval
```

Mixed eval xuất `terrain_00.json` đến `terrain_04.json`: 100 lượt × 20 giây mỗi loại ở lệnh mặc định. Đây **không** phải Gate A hay held-out terrain. Để test đi xuống dốc nhẹ với YAML mặc định (dốc lên theo +X), thêm `--eval-category gentle_slopes --eval-world --eval-command -0.3 0 0` và đổi output dir. Dùng `0.3 0 0` để test chiều lên; bỏ `--eval-world` để test bước ngang tương đối với hướng thân (`0 ±0.3 0`). Khu `steep_slopes_obstacles` tôn trọng quy tắc chỉ lệnh đi lên dốc của repo, không dùng để đánh giá đi xuống bậc. Các bậc/chướng ngại được biểu diễn bằng heightfield của repo.

Độ khó cố định trong mỗi lần train. Nếu đã có checkpoint flat đi ổn, có thể warm start mixed với `--restore`; sau pilot, có thể chọn stage train mới với độ khó cao hơn và checkpoint của stage trước. Không có tự động tăng độ khó hay resume optimizer. Terrain mixed không bật bài kiểm tra đổi ma sát hoặc push của PLAN-v2. Với 64 env, mặc định 10 checkpoint, budget phải chia hết cho 12.800; giảm env nếu thiếu VRAM và tính lại bội số. Dành riêng thời gian đo compile và throughput trên Kaggle trước khi train dài.

## Reward dáng đi và nhấc chân thích ứng — opt-in

Thêm `--reward-profile humanlike` vào lệnh train/smoke flat hoặc mixed để dùng shaping trong `src/envs/humanlike_reward.py`. Mặc định train mới vẫn dùng reference. Phải upload bản source mới có module này; dataset/notebook cũ không tự cập nhật từ file local.

Profile mới giữ observation 103/action 29, tracking/posture/termination gốc; thêm nhịp bước, clearance theo tốc độ và terrain phía trước, phối hợp tay/chân, giảm trượt và giật action, đồng thời tắt các bonus nhấc chân khi zero-command. Peak clearance khởi điểm 6 cm khi đi, 12 cm ở lệnh 1,8 m/s, tăng theo terrain rise và chặn 22 cm; các số này là hyperparameter, không phải khả năng đã học.

Khi `--restore` và giữ `m1_config.json` cùng cấu trúc run, profile được kế thừa. Eval từ chối profile khác metadata; nếu chỉ copy checkpoint rời, phải chỉ rõ profile đúng. `--restore --reward-profile humanlike` trong train cho phép fine-tune checkpoint reference sang reward mới; vẫn là warm start chứ không resume optimizer.

```bash
# Dùng $P và các biến môi trường đã setup ở trên; chọn output mới/rỗng.
$P -u scripts/train_kaggle.py --smoke --require-gpu --reward-profile humanlike \
  --output-dir /kaggle/working/humanlike_flat_smoke
$P -u scripts/train_kaggle.py --smoke --require-gpu --reward-profile humanlike \
  --terrain mixed --difficulty 0.25 --output-dir /kaggle/working/humanlike_mixed_smoke
```

Đây là heuristic, không phải mocap imitation. Sampler mặc định chưa có curriculum chạy/tốc độ mới. Smoke chứng minh update/save/load/inference hoạt động, không chứng minh dáng đi giống người hoặc đã leo terrain. Xem `TRAINING-PLAN-VI.md`, mục 2.4, để biết weights, giới hạn và gate tiếp theo.
