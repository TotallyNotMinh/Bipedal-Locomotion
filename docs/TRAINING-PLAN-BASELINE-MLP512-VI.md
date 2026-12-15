# Kế hoạch train baseline G1 flat — MLP [512, 256, 128], obs 103 → 58

**Ngày lập:** 01/12/2026
**Dựa trên:** `PLAN-1.md` (Phase 2–4, mục 6–7), `TRAINING-PLAN-VI.md`, và các chẩn đoán thất bại `results/diagnosis_20261129/DIAGNOSIS-VI.md`, `results/reward_v2_view_20261129/VIEW-DIAGNOSIS-VI.md`.
**Trạng thái (01/12/2026):** S0 đã cài đặt: `src/envs/periodic_v3_reward.py`, `src/envs/g1_v3.py`, `configs/stages/periodic_v3_S{1..5}.json`, các flag mới trong `scripts/train_kaggle.py`, test `tests/test_periodic_v3_reward.py` + `tests/test_g1_v3_env.py`; smoke GPU tại `results/periodic_v3_S0_smoke_20261201/`. Chưa cài: mirror loss (P1), các chỉ số gait người ở mục 7.2 trong evaluator. Chưa train S1–S5. Mọi trọng số và ngưỡng dưới đây là điểm khởi đầu, phải hiệu chỉnh bằng pilot.

---

## 0. Tóm tắt điều hành

| Hạng mục | Quyết định |
|---|---|
| Robot / sim | Unitree G1 29 actuator, MuJoCo Playground `flat_terrain`, MJX-JAX, ctrl 50 Hz (dt 0,02 s), sim 500 Hz |
| Actor | MLP `103 → 512 → 256 → 128 → 58`, swish; 58 = 29 mean + 29 scale của phân phối tanh-Normal (Brax) |
| Critic | MLP `103 → 512 → 256 → 128 → 1`. Baseline dùng critic đối xứng (cùng `state`); critic có thông tin đặc quyền để làm ablation P1 |
| Thuật toán | Brax PPO hiện có + timeout bootstrap đã có trong `g1_m1.py`; γ = 0,99 |
| Kỹ năng | Đứng yên · đi (đa hướng) · chạy (có pha bay) · nhảy hai chân (hop tại chỗ / về trước) — **cùng một policy** |
| Cơ chế điều khiển gait | **Đồng hồ gait theo từng chân** (periodic reward composition). Chế độ gait được mã hóa bằng độ lệch pha trái/phải và duty factor, nên **không cần đổi obs 103 chiều** |
| "Giống người" | Không có mocap ở baseline: dùng ràng buộc sinh cơ học (duty, cadence, độ nhấc chân, vung tay đối pha, thân thẳng, tiếp đất mềm, năng lượng thấp, đối xứng). Mocap/AMP là bước nâng cấp sau baseline |
| Điều kiện tiên quyết | Phải sửa 5 lỗi môi trường đã đo được (mục 2) **trước** khi train. Hai lượt train trước (tổng ~160M step) đều 0/100, kể cả đứng yên |

**Lưu ý phạm vi:** PLAN-1 mục 2 xếp chạy/nhảy vào *out of scope*. Kế hoạch này là **nhánh capability** mở rộng. Không gọi checkpoint này là "M1 reference" của PLAN-1. Do actor có ~225k tham số so với ~107k của M1 256×256, khi so sánh nghiên cứu nó đóng vai trò gần với **M2 (đối chứng dung lượng)**. Ghi rõ điều này trong `m1_config.json`.

---

## 1. Hợp đồng mạng và dữ liệu

### 1.1. Observation 103 chiều (giữ nguyên layout upstream, đã kiểm tra trong `joystick.py:_get_obs`)

| Chỉ số | Nội dung | Ghi chú |
|---|---|---|
| 0:3 | vận tốc tuyến tính pelvis (local) + nhiễu | |
| 3:6 | gyro pelvis | |
| 6:9 | vector trọng lực trong khung pelvis | |
| 9:12 | command `(vx, vy, ωz)` | `g1_m1.step` đã ghi đè để khớp command hiện hành |
| 12:41 | `q − q_default` (29) | |
| 41:70 | `q̇` (29) | |
| 70:99 | action trước (29) | |
| 99:103 | `[cos φ_L, cos φ_R, sin φ_L, sin φ_R]` | **kênh chế độ gait**, xem 1.3 |

### 1.2. Output 58 chiều

Brax `make_ppo_networks` với `NormalTanhDistribution` cho lớp cuối có `2 × action_size = 58` đơn vị: 29 mean và 29 tham số scale (softplus + `min_std`). Action = `tanh(sample)` ∈ [−1, 1]. Target PD = `q_default + 0,5 · a`. Khi eval deterministic, chỉ dùng mode của phân phối (tanh của mean).

### 1.3. Mã hóa chế độ gait mà không thêm chiều obs

Mỗi chân có một pha `φ_i ∈ [0, 2π)`. Môi trường (không phải policy) điều khiển đồng hồ này:

| Chế độ | Lệch pha `φ_R − φ_L` | Duty (tỉ lệ stance) | Tần số sải `f` | Cách policy nhận ra |
|---|---|---|---|---|
| Stand | đóng băng (`phase_dt = 0`) | 1,0 | 0 | command = 0, pha không đổi |
| Walk | π | 0,62 → 0,55 | 1,0 + 0,3·v Hz (≈1,0–1,4) | lệch pha π, \|v\| < 1,4 |
| Run | π | 0,40 → 0,33 | 1,5 → 1,8 Hz | lệch pha π, \|v\| ≥ 1,8 |
| Walk→Run | π | nội suy tuyến tính theo \|v\| ∈ [1,4; 1,8] | nội suy | |
| Hop/Jump | **0** (hai chân cùng pha) | 0,45 | 1,6–2,0 Hz | `cos φ_L = cos φ_R`, `sin φ_L = sin φ_R` |

Duty là hàm xác định của tốc độ command, nên policy suy ra được từ obs 9:12. Hop khác walk ở chỗ 4 kênh pha trùng nhau theo cặp. **Obs vẫn đúng 103 chiều và giữ nguyên ngữ nghĩa** (cos/sin pha mỗi chân).

Ngưỡng walk→run lấy theo số Froude ≈ 0,5: chiều dài chân G1 hông→đất ≈ 0,68 m (đo từ keyframe `knees_bent`: hip z 0,682 m), nên `v = √(0,5 · 9,81 · 0,68) ≈ 1,83 m/s`. Người chuyển sang chạy ở Fr ≈ 0,5, nên dải blend kết thúc tại 1,8 m/s là hợp lý.

Khi chuyển chế độ trong episode (walk ↔ hop), **không nhảy pha đột ngột**: dịch dần `φ_R` về độ lệch đích trong 0,5 s và đổi duty/tần số tuyến tính. Pha ghi vào obs luôn là pha đang dùng để tính reward.

### 1.4. Kiến trúc và số tham số

```
Actor : 103 → 512 → 256 → 128 → 58   (swish)  = 224.954 tham số
Critic: 103 → 512 → 256 → 128 → 1    (swish)  = 217.601 tham số
M1 cũ : 103 → 256 → 256 → 58                  = 107.322 tham số
```

Thay đổi code: trong `scripts/train_kaggle.py` biến `NETWORK` phải thành cấu hình được (`--policy-hidden 512 256 128 --value-hidden 512 256 128`) và ghi vào `m1_config.json`. Thêm test: forward pass ra shape `(B, 58)`, đếm tham số khớp bảng trên. **Không warm-start** từ checkpoint 256×256 vì shape khác nhau. Train từ đầu.

---

## 2. Điều kiện tiên quyết: sửa môi trường (P0, chặn mọi lượt train)

Các lượt `humanlike` v1/v2 đã thất bại với nguyên nhân đo được. Nếu không sửa, reward mới cũng sẽ thất bại theo cùng cách.

| # | Vấn đề đã đo | Cách sửa | Test bắt buộc |
|---|---|---|---|
| E1 | Pelvis xuống dưới sàn (z = −0,03 m) mà `done = false`, do floor chỉ va chạm với bàn chân | Thêm termination khi: pelvis cao hơn nền < 0,40 m, **hoặc** độ nghiêng pelvis > 60°, **hoặc** độ nghiêng torso > 60°. Tùy chọn: bật collision floor ↔ đầu gối/hông/tay và terminate khi có va chạm không phải chân | Đặt state pelvis z = 0,3 → `done`; đứng nominal → không `done` |
| E2 | Right hip-roll range sai `[−0,524; 2,967]` (Menagerie PR196) | Version hóa asset: right hip-roll = `[−2,967; 0,524]`. Tính lại soft limits | Test đọc `jnt_range` của cả hai hông |
| E3 | Reset rất khó: khớp × U(0,5; 1,5), vận tốc gốc ±0,5, chân nhấc 2,5 cm | Curriculum reset: khởi đầu khớp + U(±0,05 rad), vận tốc gốc ±0,1, chân chạm sàn; tăng dần tới phân phối upstream ở stage S5 | Thống kê khoảng cách reset theo stage |
| E4 | γ = 0,97 → tầm nhìn ≈ 0,67 s, quá ngắn để học thăng bằng 20 s và pha bay | γ = 0,99 (≈2 s); ablation 0,995 ở S3–S4 | Ghi γ vào config |
| E5 | Return không xếp hạng theo thời gian sống (chết sớm return −2,08 > sống lâu hơn −2,73) | Reward mỗi bước khi đứng tốt phải **dương**: có `alive`, các phạt được chuẩn hóa/bão hòa mềm, termination đủ lớn | Unit test xếp hạng (mục 4.7) |
| E6 | Ràng buộc bề rộng bàn chân cũ phạt khi < 0,15 m, trong khi bề rộng hông thật = 0,129 m (đo được) → phạt cả tư thế nominal | Vùng không phạt 0,10–0,28 m | Tư thế nominal có cost = 0 |

Giữ termination khi chân–chân hoặc chân–ống quyển va chạm. Không gỡ nó để tạo ra pass giả.

Lực khớp đã bị giới hạn ở mức khớp (`jnt_actfrcrange`: hông 88 N·m, gối 139 N·m, cổ chân 50 N·m), sát thông số G1 thật. Đây là điều kiện tốt để chạy/nhảy không bị phi thực tế. Không nới giới hạn này.

---

## 3. Triết lý thiết kế reward

1. **Task trước, style sau, nhưng không khóa style sau tracking.** Lượt v2 nhân style với tracking hẹp, nên reward gait gần như bằng 0 khi sai số > 0,1 m/s (đo được: 2,3e−8 tại sai số 0,25). Reward gait mới là dense, dương, **chỉ điều kiện theo đồng hồ**, không theo tracking.
2. **Một khung thống nhất cho mọi gait.** Theo *periodic reward composition* (Siekmann et al. 2021): trong pha swing thì phạt lực tiếp xúc, trong pha stance thì phạt vận tốc bàn chân. Chỉ cần đổi lệch pha và duty để có đứng, đi, chạy, nhảy.
3. **"Giống người" = các ràng buộc sinh cơ học đo được**, mỗi ràng buộc ứng với một chỉ số eval ở mục 7. Không có term nào chỉ để "trông đẹp" mà không đo được.
4. **Năng lượng thấp** là động lực tự nhiên mạnh nhất cho dáng đi tự nhiên (Fu et al. 2021, *Minimizing energy consumption leads to the emergence of gaits*). Tăng dần trọng số năng lượng theo curriculum.
5. **Đối xứng trái/phải** bằng mirror loss trong PPO (P1). Đây là cách hiệu quả nhất để loại bỏ dáng khập khiễng.
6. Mọi term đều bị chặn biên (exp hoặc `x/(1+x)`), không dùng hard cap gây bão hòa gradient như `min(·, 4)` cũ.
7. Tổng có trọng số được nhân `dt = 0,02` đúng **một lần** (giữ cơ chế upstream). Các trọng số dưới đây là **trước** khi nhân dt.

---

## 4. Hàm reward `periodic_v3`

Ký hiệu: `c = (c_x, c_y, c_ω)` là command, `v` là vận tốc pelvis trong khung yaw, `ω` là yaw-rate, `F_i` là lực pháp tuyến chân i, `u_i` là vận tốc phẳng của chân i, `g_xy` là thành phần ngang của trọng lực trong khung thân, `m g ≈ 327 N` (khối lượng 33,3 kg), `mode ∈ {stand, walk, run, hop}`.

### 4.1. Nhóm Task (luôn bật)

| Term | Công thức | w | Ghi chú |
|---|---|---|---|
| `track_lin` | `exp(−‖v_xy − c_xy‖² / σ_v²)`, `σ_v = max(0,25; 0,2·‖c_xy‖)` | **+1,5** | σ nở theo tốc độ để chạy 2,5 m/s vẫn có gradient |
| `track_yaw` | `exp(−(ω − c_ω)² / 0,25)` | **+0,8** | |
| `alive` | 1 nếu chưa terminate | **+0,5** | Đảm bảo đứng tốt có return dương (E5) |
| `termination` | 1 khi ngã/va chạm (không tính timeout) | **−100** | Nhân dt → −2; lớn hơn tổng alive kỳ vọng trong ~2 s |
| `lin_vel_z` | `v_z²` | −0,5 (stand/walk), **0** (run/hop) | Không phạt bật nảy khi chạy/nhảy |
| `ang_vel_xy` | `‖ω_xy‖²` | −0,15 | giữ upstream |

### 4.2. Nhóm Gait theo đồng hồ (lõi của đứng/đi/chạy/nhảy)

Với mỗi chân, xác suất mềm "đang stance" theo pha (dùng hàm bậc thang mượt, độ rộng chuyển tiếp κ = 0,04 chu kỳ):

```
s_i = E[stance | φ_i, duty]       ∈ [0, 1]
w_i = 1 − s_i                     (swing)

r_gait = ½ Σ_i [ w_i · exp(−(F_i / 0,15·mg)²)      # swing: chân không được chịu lực
               + s_i · exp(−(‖u_i‖ / 0,10)²) ]      # stance: chân không được trượt/di chuyển
```

| Term | w | Ghi chú |
|---|---|---|
| `gait_clock` | **+1,0** | Dense, ∈ [0, 1], **không** nhân tracking. Stand: `s_i = 1` cho cả hai chân → thưởng hai chân chịu lực và đứng yên |
| `swing_height` | **+0,5** | `w_i · exp(−(h_i − h*(φ_i))² / 0,03²)`, với `h* = H_mode · sin²(π·tiến độ swing)`. `H_walk = 0,08`, `H_run = 0,12`, `H_hop = 0,10` m (đo từ đế chân tới mặt sàn) |
| `contact_sync` | **+0,3** (chỉ hop) | `1 − |contact_L − contact_R|`: hai chân cất cánh và tiếp đất cùng lúc |
| `flight` | **+0,3** (run/hop) | Thưởng khi **cả hai** chân đều swing theo đồng hồ và thực sự không chạm đất. Đây là điều phân biệt chạy với đi nhanh |

Tính chất: ở walk, duty > 0,5 nên đồng hồ tự tạo ~20% thời gian double support như người. Ở run, duty < 0,5 nên đồng hồ tự tạo pha bay. Không cần reward riêng cho từng gait.

### 4.3. Nhóm Tư thế giống người (style)

Mỗi term có hệ số curriculum `λ_style` (0,3 ở S1 → 1,0 ở S4).

| Term | Công thức (tóm tắt) | w | Mục tiêu sinh cơ học |
|---|---|---|---|
| `torso_upright` | `exp(−((θ_pitch − θ*)² + θ_roll²) / 0,08²)` trên torso, `θ* = clip(0,04·c_x; 0; 0,12)` rad | +0,6 | Thân thẳng, nghiêng nhẹ ra trước khi nhanh (người chạy ≈ 5–8°) |
| `pelvis_height` | `exp(−(h − h*)² / 0,04²)` chỉ khi có ≥1 chân stance; `h* = 0,75` (stand/walk), 0,72 (run) | +0,4 | Không đi khom, không nhón |
| `pelvis_level` | `‖ω_pelvis,xy‖²` + roll pelvis² | −0,3 | Hông không lắc quá mức |
| `arm_swing` | `exp(−Σ_side (q_shoulder,pitch + k·q_hip,pitch)² / 0,04)`, `k = 0,5` walk, 0,8 run; hop: `q_sh,L = q_sh,R` | +0,3 × `forward_fraction` | Tay vung **đối pha** với chân cùng bên |
| `elbow_pose` | `exp(−(q_elbow − e*)² / 0,1)`, `e* = 0,6` stand/walk, 1,4 run (~80°) | +0,15 | Khuỷu khép khi chạy |
| `arm_tuck` | `(q_sh,roll − q0)² + q_sh,yaw²` vượt vùng 0,15 rad | −0,3 | Không dang tay để giữ thăng bằng |
| `waist` | `q_waist,roll² + (q_waist,pitch − q0)²`; waist yaw cho phép ±0,15 rad | −0,5 | Thân không vặn/gập |
| `hip_dev` | `q_hip,roll² + q_hip,yaw²` | −0,25 | giữ upstream; chống chân vòng kiềng/đá ngang |
| `knee_stance` | phạt khi chân stance có `q_knee < 0,10` (gối khóa thẳng) hoặc `> 1,0` (khom) | −0,3 | Gối hơi gập lúc chịu lực như người |
| `foot_flat` | `s_i · ‖g_xy,foot_i‖²` | −0,5 | Bàn chân phẳng khi stance, không nhón/lật mép |
| `foot_yaw` | góc yaw bàn chân − yaw pelvis, vượt 0,2 rad | −0,2 | Không xoay mũi chân ra/vào |
| `feet_width` | ngoài vùng [0,10; 0,28] m theo trục ngang thân | −1,0 | Chân rộng bằng hông, không bắt chéo |
| `stand_pose` | chỉ ở stand: `‖q − q_default‖²` (trọng số theo khớp upstream) | −0,5 | Đứng tự nhiên, tay buông |
| `stand_still` | chỉ ở stand: `‖v_xy‖²/0,1² + ω²/0,3² + 0,01‖q̇‖²`, dạng `x/(1+x)` | −1,0 | Không trôi, không giậm chân. Mềm, không hard cap |

### 4.4. Nhóm Tiếp đất mềm và tải trọng

| Term | Công thức | w | Ghi chú |
|---|---|---|---|
| `impact` | `max(0, F_i − F_cap)/mg`, `F_cap = 1,5 mg` walk, 2,8 mg run, 3,5 mg hop | −0,5 | Người chạy có GRF ~2,5 BW |
| `touchdown_vel` | `v_z,foot²` tại bước vừa chạm đất | −1,0 | Hạ chân mềm |
| `landing_knee` | hop/run: phạt `q_knee < 0,35` tại thời điểm tiếp đất | −0,5 | Gối khuỵu để hấp thụ lực |

### 4.5. Nhóm Hiệu quả và mượt (tăng dần theo `λ_reg`: 0,2 → 1,0)

| Term | Công thức | w |
|---|---|---|
| `action_rate` | `‖a_t − a_{t−1}‖²` | −0,02 |
| `action_smooth2` | `‖a_t − 2a_{t−1} + a_{t−2}‖²` | −0,01 |
| `dof_acc` | `‖q̈‖²` | −2,5e−7 |
| `torque` | `Σ (τ_j / τ_max,j)²` | −0,05 |
| `energy` | `Σ |τ_j · q̇_j| / (m g ‖v‖ + 30)` (xấp xỉ cost of transport) | −0,02 |
| `dof_pos_limits` | vượt soft limit | −1,0 |
| `collision` | va chạm không chí mạng | −0,1 |

### 4.6. Bảng trọng số theo chế độ

| Term | stand | walk | run | hop |
|---|---|---|---|---|
| `gait_clock` | 1,0 (hai chân stance) | 1,0 | 1,0 | 1,0 |
| `swing_height` | 0 | 0,5 | 0,5 | 0,5 |
| `flight` | 0 | 0 | 0,3 | 0,3 |
| `contact_sync` | 0 | 0 | 0 | 0,3 |
| `lin_vel_z` | −0,5 | −0,5 | 0 | 0 |
| `arm_swing` | 0 | 0,3 | 0,3 | 0,3 (đồng pha) |
| `stand_still`, `stand_pose` | bật | 0 | 0 | 0 |
| `F_cap` | 1,5 mg | 1,5 mg | 2,8 mg | 3,5 mg |

### 4.7. Unit test reward bắt buộc trước PPO

Mỗi test tạo trạng thái có kiểm soát rồi so sánh **tổng reward một bước** (và return 100 bước khi cần):

1. Stand: đứng yên hai chân chạm sàn > giậm chân tại chỗ > trôi 0,1 m/s > ngã.
2. Stand: return của "sống 100 bước tư thế xấu" > "ngã ở bước 20" (sửa E5).
3. Walk 0,5 m/s: đi đúng > đứng lì > đi lùi > trượt ngang > nhảy hai chân.
4. Walk 0,1 m/s: đi đúng > đứng lì (chống "đứng lì là đủ").
5. Run 2,0: có pha bay > đi nhanh không bay (cùng tốc độ).
6. Hop: hai chân đồng bộ > luân phiên.
7. Tracking sai 0,3 m/s mà gait đúng vẫn có `gait_clock > 0,5` (sửa vấn đề bootstrap).
8. Tư thế nominal: `feet_width = 0`, `knee_stance = 0`, `foot_flat ≈ 0`.
9. Mọi term hữu hạn khi pelvis dưới sàn, NaN đã bị chặn.

---

## 5. Command sampler và cấu hình PPO

### 5.1. Sampler (thay sampler upstream đang lấy mẫu độc lập)

| Chế độ | Tỉ lệ (S5) | Phân phối |
|---|---|---|
| stand | 15% | `c = 0` |
| walk | 45% | bin tốc độ đều: 0,1–0,4 / 0,4–0,8 / 0,8–1,4 m/s; hướng: 60% tiến, 15% lùi (≤ 0,6), 25% ngang/chéo (≤ 0,5); `c_ω ∈ [−1, 1]` |
| run | 25% | `c_x ∈ [1,8; 2,5]` (mở dần tới 3,0 nếu S3 đạt), `|c_y| ≤ 0,3`, `|c_ω| ≤ 0,5` |
| hop | 15% | `c_x ∈ [0; 0,8]`, `c_y = 0`, `c_ω = 0` |
| chuyển chế độ | — | 50% episode có 1–3 lần đổi lệnh, mỗi đoạn 4–8 s, ramp 0,5 s |

Ghi tỉ lệ **environment steps** thật theo chế độ vào metrics, không chỉ tỉ lệ ở reset.

### 5.2. PPO

| Tham số | Giá trị | Lý do |
|---|---|---|
| `num_envs` | benchmark 1024 / 2048 / 4096, chọn theo thông lượng | Lượt trước 512 env ≈ 7k quyết định/s trên RTX 5060 Ti 16 GB. Mạng to hơn và nhiều env hơn cần đo lại |
| `unroll_length` | 24 | |
| `num_minibatches` / epochs | 8 / 5 | |
| `discounting` γ | **0,99** | E4 |
| `gae_lambda` | 0,95 | |
| `clipping_epsilon` | 0,2 | |
| `learning_rate` | 3e-4, ADAPTIVE_KL, `desired_kl = 0,01` | giữ |
| `entropy_cost` | 0,005 → 0,002 từ S3 | giảm rung khi đã có gait |
| `max_grad_norm` | 1,0 | |
| `normalize_observations` | True | |
| `episode_length` | 1000 (20 s) | |
| Nhiễu obs | upstream level 1,0 | giữ |
| Push | tắt ở S1–S4; bật ở S5 (0,1–1,0 m/s, mỗi 5–10 s) | |

**Mirror loss (P1):** thêm vào loss đã patch (`with_timeout_targets`) một term `λ_sym · ‖π(M_o·o) − M_a·π(o)‖²`, với `λ_sym = 0,5`. `M_o` và `M_a` là ma trận hoán vị trái↔phải có đổi dấu cho các khớp roll/yaw, `v_y`, `ω_x`, `ω_z`, `g_y`, `c_y`, `c_ω`, và **hoán đổi pha L/R**. Cần test: áp gương hai lần ra đồng nhất; tư thế nominal đối xứng.

---

## 6. Curriculum theo stage (flat)

Ngân sách là ước lượng. Ở ~6k quyết định/s thì 100M ≈ 4,6 h. Phải đo lại sau pilot.

| Stage | Nội dung | Reset | λ_style / λ_reg | Ngân sách trần | Gate để chuyển stage |
|---|---|---|---|---|---|
| **S0** | Sửa E1–E6, reward v3, sampler, mạng 512-256-128, test, smoke GPU | — | — | — | Mọi unit test pass; smoke 2 update; reload checkpoint cho action giống hệt |
| **S1** | Đứng + đi chậm: 40% stand, 60% walk 0,1–0,6 m/s tiến | dễ | 0,3 / 0,2 | 60M | Stand 90/100 × 20 s; walk 0,2 và 0,5: 90/100 |
| **S2** | Walk đa hướng 0–1,4 m/s + yaw | dễ → vừa | 0,6 / 0,5 | 150M | Gate từng hướng × từng bin; giữ gate S1 |
| **S3** | Mở run 1,4 → 2,5 m/s | vừa | 0,8 / 0,7 | 150M | Run 2,0: 90/100, flight fraction ≥ 8% mỗi sải; giữ walk |
| **S4** | Hop tại chỗ → hop tiến 0–0,8 m/s | vừa | 1,0 / 0,8 | 100M | Hop: ≥ 80/100 sống, apex đế chân ≥ 5 cm, sync ≥ 90% |
| **S5** | Trộn toàn bộ + chuyển lệnh + push + reset đầy đủ upstream | đầy đủ | 1,0 / 1,0 | 100M | Toàn bộ gate S1–S4 + stop–go + chuyển chế độ |

Quy tắc: không tăng nhiều yếu tố một lúc. Sau 3 block 10M không cải thiện task metric thì dừng lại chẩn đoán (xem video, cơ cấu termination), không đổ thêm budget. Mỗi stage warm-start từ checkpoint cha (cùng kiến trúc) và ghi lineage.

**Pilot bắt buộc trước S1 dài:** 3 pilot 10M, chỉ khác một yếu tố mỗi lần: (a) v3 đầy đủ, (b) v3 với γ = 0,97, (c) v3 với reset upstream. Mục đích là chứng minh từng sửa đổi E3/E4 có ích, không chỉ giả định.

---

## 7. Đánh giá: task gate + chỉ số "giống người"

### 7.1. Task gate (100 trial × 20 s, seed validation cố định, deterministic)

- **Moving:** sống đủ 20 s **và** sai số XY trung bình sau 2 s ≤ `min(0,15; max(0,05; 0,15·‖c‖))` **và** quãng đường có dấu ≥ 70% tích phân command. Đạt nếu ≥ 90/100.
- **Stand:** sống đủ, tốc độ trung bình ≤ 0,05 m/s, trôi ≤ 0,15 m, double support ≥ 90%.
- **Stop–go / chuyển chế độ:** về ≤ 0,05 m/s trong 2 s; không ngã khi walk↔run↔hop.
- Phân loại nguyên nhân termination: nghiêng, pelvis thấp, va chạm chân–chân, NaN.

### 7.2. Chỉ số dáng người (báo cáo, gate mềm)

So sánh với dải người sau khi chuẩn hóa theo Froude (chiều dài chân 0,68 m):

| Chỉ số | Đo bằng | Dải mục tiêu (walk) | Dải mục tiêu (run) |
|---|---|---|---|
| Duty factor | contact thật | 0,58–0,65 | 0,30–0,42 |
| Double support | contact | 15–25% chu kỳ | 0 |
| Flight fraction | contact | 0 | 10–30% |
| Tần số sải | FFT của contact | 0,9–1,4 Hz | 1,4–1,9 Hz |
| Chiều dài bước / chiều dài chân | vị trí chân | 0,5–0,8 | 0,9–1,3 |
| Symmetry index (thời gian stance, độ dài bước) | L vs R | < 10% | < 10% |
| Gập gối đỉnh khi swing | `q_knee` | 0,9–1,1 rad (~55–65°) | ≥ 1,4 rad |
| Gập gối khi stance | `q_knee` | 0,15–0,40 rad | 0,3–0,7 rad |
| Pitch thân | IMU torso | ±5° | 3–10° về trước |
| Tương quan tay–chân cùng bên | `corr(q_sh,pitch, q_hip,pitch)` | ≤ −0,5 | ≤ −0,5 |
| Clearance đỉnh | đế chân | 5–10 cm | 8–15 cm |
| GRF đỉnh | contact force | ≤ 1,5 BW | ≤ 3 BW |
| Cost of transport | `Σ|τq̇| / (mgv)` | báo cáo, theo dõi xu hướng giảm | |

Hop: apex, lệch pha cất cánh L/R ≤ 40 ms, GRF tiếp đất ≤ 4 BW, gối ≥ 0,4 rad tại tiếp đất.

Báo cáo các chỉ số này trong `evaluation/*.json` theo từng case, kèm video so sánh cùng góc máy. Không dùng một "style score" gộp để thay cho task gate.

---

## 8. Thay đổi mã nguồn dự kiến

| File | Thay đổi |
|---|---|
| `src/envs/humanlike_reward_v3.py` (mới) | `GaitClock` (pha, duty, tần số theo mode/tốc độ), `periodic_v3_terms()`; `REWARD_VERSION = 'periodic_v3'`. **Giữ nguyên** v2 để eval checkpoint cũ |
| `src/envs/g1_m1.py` | Profile `periodic_v3`; termination E1; reset curriculum E3; sampler chế độ 5.1; ghi pha vào obs 99:103; thu contact force, vận tốc/hướng bàn chân, torso pitch cho reward và metrics |
| Asset (bản sao có version) | E2 sửa right hip-roll |
| `scripts/train_kaggle.py` | Kích thước mạng cấu hình được; `--gamma`, `--entropy-cost`, `--unroll-length`; mirror loss (P1); log từng reward term + tỉ lệ mode + nguyên nhân termination |
| `scripts/evaluate_campaign.py` | Gate 7.1 theo mode; chỉ số 7.2 |
| `configs/stages/periodic_v3_S{1..5}.json` | Stage config cho `run_campaign.py` |
| `tests/test_periodic_v3_reward.py`, `tests/test_network_shape.py`, `tests/test_mirror.py`, `tests/test_termination_v3.py` | Các test ở 2, 4.7, 1.4, 5.2 |

---

## 9. Rủi ro và phương án dự phòng

| Rủi ro | Dấu hiệu | Phương án |
|---|---|---|
| Vẫn không đứng được ở S1 | median sống < 5 s sau 30M | Xem video và cơ cấu termination; thử 100% stand với reset nominal; kiểm tra lại E1 có terminate quá sớm không |
| Giậm chân tại chỗ khi được lệnh đi chậm | progress < 70% nhưng `gait_clock` cao | Tăng `track_lin`, thêm term progress có dấu, chặn biên |
| Đồng hồ và động lực "đánh nhau" (rung, vấp) | contact mismatch cao, action_rate cao | Nới κ, giảm `gait_clock` 1,0 → 0,5, cho tần số dao động ±15% |
| Chạy không xuất hiện pha bay (chỉ đi nhanh) | flight < 3% | Tăng `flight`, giảm duty run xuống 0,33, mở ramp tốc độ chậm hơn |
| Hop không cất cánh | apex < 2 cm | Hop tại chỗ riêng 100% ở đầu S4; tăng `flight`, giảm `F_cap` phạt |
| Style hack (vung tay nhưng ngã) | style cao, tracking thấp | Style có `λ_style` thấp ở đầu; không dùng style để quyết định gate |
| Quên kỹ năng cũ ở S3–S4 | gate S1–S2 rớt | Retention ≥ 40% walk/stand trong sampler; giảm lr ceiling xuống 1e-4 |
| Mạng to hơn làm chậm | sps giảm > 30% | Benchmark 1.4; sim thường chiếm phần lớn thời gian, không phải MLP |

---

## 10. Nâng cấp sau baseline (không chặn baseline)

1. **Critic đặc quyền:** đưa vận tốc thật không nhiễu, lực tiếp xúc, ma sát, pha/duty vào critic. Actor vẫn 103 chiều.
2. **Mocap → "giống người thật":** retarget LAFAN1/AMASS sang G1, rồi dùng AMP (Adversarial Motion Priors) hoặc tracking reward theo motion tham chiếu. Heuristic chỉ cho dáng *hợp lý về sinh cơ học*; muốn *giống người* thật sự thì cần dữ liệu người.
3. Nhảy rời rạc theo lệnh (một cú nhảy theo trigger) thay vì hop tuần hoàn: cần thêm kênh lệnh, tức là đổi obs 103 → không thuộc baseline này.
4. Nhánh M3/M4 (history) theo PLAN-1, dùng cùng reward v3 đã freeze.

## Tài liệu tham khảo

- Siekmann et al., *Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition*, ICRA 2021 — arXiv:2011.01387
- Fu et al., *Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots*, CoRL 2021 — arXiv:2111.01674
- Peng et al., *AMP: Adversarial Motion Priors*, SIGGRAPH 2021 — arXiv:2104.02180
- Schulman et al., *PPO* — arXiv:1707.06347
- MuJoCo Playground G1 joystick, commit `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`
