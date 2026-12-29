# Plan: so sánh 4 model G1, flat S1–S3 → terrain 0.25

Đây là plan duy nhất của project. Cấu hình lấy theo [CONFIG_AND_PIPELINE.md](CONFIG_AND_PIPELINE.md)
và [REWARD_AND_CURRICULUM.md](REWARD_AND_CURRICULUM.md), chỉ khác hai điểm: dừng ở S3 và
terrain difficulty 0.25.

## 1. Mục tiêu

Unitree G1 (29 khớp, MuJoCo/MJX, Brax PPO) đi và chạy theo lệnh vận tốc bằng reward `periodic_v3`.
Câu hỏi: trên địa hình, cho actor xem lịch sử observation–action có giúp hơn so với chỉ làm mạng to hơn không?

Phạm vi: flat S1 (đứng, đi thẳng), S2 (đa hướng, quay), S3 (chạy), rồi fine-tune và so sánh trên terrain 0.25.
Không làm lực đẩy, sàn trơn hay đổi ma sát.

## 2. Bốn model

Mỗi người phụ trách một model. Chỉ actor khác nhau. Số tham số actor là tính tay, sẽ kiểm tra lại bằng code.

- **M1:** observation hiện tại (106), MLP 512-256-128. Khoảng 226k tham số.
- **M2:** observation hiện tại, MLP lớn hơn để đối chứng dung lượng. Đề xuất 640-320-128, khoảng 322k.
- **M3:** observation + 5 cặp (observation, action) gần nhất ghép thẳng (781), MLP 512-256-128. Khoảng 572k.
- **M4:** lịch sử đó (675) qua encoder 675 → 128 → 32, ghép với observation (138), MLP 512-256-128. Khoảng 334k.

Lịch sử chỉ gồm các bước đã qua và được xoá khi bắt đầu episode mới.

## 3. Giữ nguyên cho cả 4 model

- Critic 512-256-128, 224 đầu vào, không nhận lịch sử. Cùng reward, lệnh, stage, seed, bộ test.
- PPO: γ 0.97, unroll 20, 4 epoch, 32 minibatch, learning rate tối đa 3e-4 (KL 0.01).
- Flat: 8192 env, 49.152M step mỗi block, seed 42 + số block.
- Terrain: 20.480 env, 102.4M step, seed 1949594168.
- Cùng phiên bản thư viện; cùng loại GPU nếu so thời gian train.

## 4. Workflow

**A. Code**
- [x] Env: tham số `history` (M3, M4 dùng chung); mặc định 0 để M1, M2 không đổi.
- [x] M4: `src/envs/m4_network.py` (encoder, hàm nạp checkpoint dùng chung cho eval, probe, render).
- [x] `run_v3_curriculum.py`: `--model`, `--last-stage`, `--stage-blocks`, `--promote`, `--s2-loose-blocks`.
- [x] Test M4: `tests/test_m4.py`.
- [ ] M2: cho `run_v3_curriculum.py` nhận kích thước mạng (đang cố định 512-256-128) (người phụ trách M2).
- [ ] M3: thêm lựa chọn `M3` vào `--model` với `history=5` và MLP thường (người phụ trách M3).

**B. Kiểm tra trước khi chạy dài**
- [ ] Smoke test cả 4 model; đo tốc độ và VRAM với 20.480 env terrain.

**C. Train và eval, làm giống nhau cho từng model**
- [ ] Train flat từ đầu: S1 → S2 → S3, tối đa 8 / 16 / 7 block, pass gate thì lên stage.
- [ ] Eval checkpoint S3 trên terrain 0.25 khi chưa fine-tune (zero-shot).
- [ ] Fine-tune từ checkpoint S3: `train_kaggle.py --terrain mixed --difficulty 0.25`,
      `--v3-stage configs/stages/periodic_v3_S3.json`.
- [ ] Eval lại: `eval_v3_terrain.py --difficulty 0.25 --stage configs/stages/periodic_v3_S3.json`
      `--cases stand fwd0p5 fwd1p0 back0p4 left0p3 turn run2p0`.

Lệnh cho M4 (cần biến môi trường trong README). M1 dùng cùng lệnh, bỏ `--model M4` và ở bước fine-tune
thêm `--policy-hidden 512 256 128 --value-hidden 512 256 128 --privileged-critic`:

```bash
# 0. Kiểm tra nhanh trên GPU thuê (mở nvidia-smi để xem VRAM). training/kl_mean phải nhỏ (cỡ 0.01-0.1).
#    Không dùng --smoke để xem KL: rollout 4 bước làm KL của M4 lớn giả tạo.
T="--model M4 --require-gpu --num-minibatches 32 --checkpoints 2 --gamma 0.97 --log-training-metrics"
$PYTHON -u scripts/train_kaggle.py $T --num-envs 8192 --steps 1638400 \
  --v3-stage configs/stages/periodic_v3_S1.json --output-dir runs/check_m4_flat
$PYTHON -u scripts/train_kaggle.py $T --num-envs 20480 --steps 1638400 --terrain mixed --difficulty 0.25 \
  --v3-stage configs/stages/periodic_v3_S3.json --restore runs/check_m4_flat/checkpoints/000001638400 \
  --output-dir runs/check_m4_terrain

# 1. Flat S1 -> S3. Chạy lại đúng lệnh này để tiếp tục nếu bị ngắt.
$PYTHON -u scripts/run_v3_curriculum.py --model M4 --run-dir runs/m4 --gamma 0.97 --seed 42 \
  --last-stage S3 --stage-blocks 8 16 7 --s2-loose-blocks 5 --promote gate-or-cap
CK=$($PYTHON -c "import json; print(json.load(open('runs/m4/state.json'))['checkpoint'])")

# 2. Eval zero-shot; bước 4 dùng lại lệnh này với checkpoint đã fine-tune và --out khác
EVAL="--difficulty 0.25 --stage configs/stages/periodic_v3_S3.json --cases stand fwd0p5 fwd1p0 back0p4 left0p3 turn run2p0"
$PYTHON -u scripts/eval_v3_terrain.py --checkpoint $CK $EVAL --out runs/m4_terrain/eval_zeroshot

# 3. Fine-tune trên terrain 0.25
$PYTHON -u scripts/train_kaggle.py --model M4 --require-gpu --terrain mixed --difficulty 0.25 \
  --v3-stage configs/stages/periodic_v3_S3.json --num-envs 20480 --num-minibatches 32 --checkpoints 10 \
  --seed 1949594168 --gamma 0.97 --log-training-metrics --steps 102400000 \
  --restore $CK --output-dir runs/m4_terrain/train

# 4. Eval sau fine-tune
$PYTHON -u scripts/eval_v3_terrain.py --checkpoint runs/m4_terrain/train/checkpoints/000102400000 \
  $EVAL --out runs/m4_terrain/eval_finetuned
```

`--promote gate-or-cap`: pass thì lên stage, hết block mà chưa pass vẫn lên và ghi vào `not_passed`.
`--promote fixed`: luôn chạy đủ 8 / 16 / 7 block. **Cả nhóm phải dùng cùng một lựa chọn.**

**D. Kết quả**
- [ ] Render video, lập bảng so sánh, viết báo cáo.

## 5. Cách đánh giá

- 100 trial × 20 s mỗi test. Terrain: 5 loại × 7 test.
- Pass khi sống ≥ 90 % và sai số vận tốc trung bình 1 s ≤ max(0.08, 0.2 × |lệnh|) m/s.
- Chạy 2.0 m/s cần thêm flight ≥ 10 % và double support ≤ 5 %.
- M4 so với M1: tác dụng của lịch sử + encoder. M4 so với M2: lịch sử hay chỉ do mạng to hơn.
  M4 so với M3: encoder hay ghép thẳng.

## 6. Output

- Mỗi model: checkpoint flat, checkpoint terrain, `results.json` + `summary.md` trước và sau fine-tune.
- Bảng so sánh: tỉ lệ sống, sai số vận tốc, số test pass, số tham số, số step đã train, thời gian train.
- Learning curve, video từng địa hình, báo cáo kết luận (kể cả khi lịch sử không giúp).

## 7. Cần nhóm chốt trước khi train

- Kích thước M2 (đề xuất 640-320-128, gần bằng M4).
- Lên stage: `--promote gate-or-cap` hay `--promote fixed` (đề xuất `fixed`, để số step bằng nhau).
- Số seed fine-tune terrain: 1 hay 3 (đề xuất 3, thêm khoảng 10 giờ mỗi model).

## 8. GPU và rủi ro

- Đề xuất 1 × RTX 4090 24 GB: 20.480 env đã là mức tối đa của 16 GB, M3/M4 cần thêm bộ nhớ.
- Tối đa khoảng 40 giờ mỗi model theo tốc độ RTX 5060 Ti, với 1 seed.
- Một seed chưa đủ để kết luận chắc chắn; ghi rõ trong báo cáo.
- Policy không nhìn thấy mặt đất phía trước, nên địa hình gồ ghề và dốc có thể vẫn fail ở 0.25.
