# Báo cáo kết quả M4: actor có history encoder

Ngày chạy: 29–30/12/2026. Code: nhánh `M4`, commit `a3d91cd`. Kế hoạch chung: [PLAN.md](PLAN.md).

## 1. Tóm tắt

- **Đất phẳng:** M4 đạt 8/8 test ở cuối S3, gồm đứng, đi các hướng, vừa đi vừa quay và chạy 2 m/s.
- **Terrain 0.25:** fine-tune nâng số test đạt từ **8/35 lên 20/35**. Đất phẳng, dốc nhẹ và đồi đạt 19/21.
- **Chưa giải quyết được:** đất gồ ghề đạt 0/7. Dốc đứng có vật cản đạt 1/7, và test đạt đó chỉ là đứng yên.
- **Chưa kết luận được lịch sử có giúp hay không.** Cần kết quả M1, M2, M3 chạy cùng cấu hình. Báo cáo này chỉ có M4 với 1 seed.

## 2. Model

5 cặp (observation, action) gần nhất (675 số) đi qua encoder 675 → 128 → 32, rồi ghép với observation
hiện tại (106 số) thành 138 đầu vào cho MLP 512 → 256 → 128.

| | Số tham số | Đầu vào |
|---|---|---|
| Actor M4 | 333.530 | observation hiện tại + lịch sử đã nén |
| Critic (giống nhau ở cả 4 model) | 279.553 | 224 giá trị đặc quyền, không có lịch sử |

## 3. Thiết lập

| | Flat (S1 → S2 → S3) | Fine-tune terrain |
|---|---|---|
| Số env | 8.192 | 20.480 |
| Số step | 31 block × 49.152.000 = 1.523.712.000 | 102.400.000 |
| Lên stage | `--promote fixed`: luôn đủ 8 / 16 / 7 block | bắt đầu từ checkpoint cuối S3 |
| Seed | 42 + số block | 1949594168 |
| γ / minibatch | 0.97 / 32 | 0.97 / 32 |
| Tốc độ | khoảng 58.000 step/s | khoảng 14.400 step/s |
| Thời gian train (không tính test) | khoảng 20 phút mỗi block | 2,1 giờ |

GPU: RTX 4090 bản 48 GB. VRAM cao nhất **27,2 GB** ở bước terrain, nên card 24 GB không đủ nếu giữ cấu hình bộ nhớ này.
Cả quy trình mất khoảng 25 giờ, gồm cả test và một lần tạm dừng 10 phút.

**Cách chấm:** 100 lượt × 20 s mỗi test. Đạt khi sống ≥ 90 % và sai số vận tốc trung bình 1 s ≤ max(0.08, 0.2 × |lệnh|) m/s.
Test chạy còn cần đủ pha bay. "Sống" nghĩa là lượt test không bị kết thúc sớm vì **bất kỳ lý do nào**, không chỉ ngã (xem mục 6).

## 4. Đất phẳng

![Sai số vận tốc theo block](figures/m4/flat_error.png)

*Mỗi điểm là một block. Dưới đường đứt là đạt yêu cầu về sai số.*

| Stage | Block đầu tiên đạt hết test | Block cuối |
|---|---|---|
| S1 | 5 / 8 | 3/3 |
| S2 | 9 / 16 | 7/7 |
| S3 | 4 / 7 | 8/8 |

Kết quả của checkpoint cuối (S3 block 7), cũng là điểm bắt đầu fine-tune:

| Test | Sống | Sai số (m/s) | Giới hạn |
|---|---|---|---|
| Đứng | 99 % | 0.02 | 0.08 |
| Đi 0.2 m/s | 99 % | 0.05 | 0.08 |
| Đi 0.5 m/s | 100 % | 0.05 | 0.10 |
| Đi 1.0 m/s | 100 % | 0.10 | 0.20 |
| Lùi 0.4 m/s | 100 % | 0.04 | 0.08 |
| Ngang 0.3 m/s | 100 % | 0.04 | 0.08 |
| Vừa đi vừa quay | 100 % | 0.04 | 0.08 |
| Chạy 2.0 m/s | 100 % | 0.21 | 0.40 |

![Chạy 2 m/s](figures/m4/run.jpg)

Diễn biến đáng chú ý:

- **S1, block 1–3:** robot đứng yên hoặc ngã khi được lệnh đi. Từ block 4 mới bắt đầu bước.
- **S2, đi ngang** là kỹ năng chậm nhất: dao động quanh giới hạn đến block 11, rồi ổn định từ block 12.
- **S2, block 14–15:** test đứng tụt xuống 86 % và 70 % rồi hồi phục ở block 16. Số test đạt vì vậy phụ thuộc
  vào việc dừng ở block nào.
- **KL tăng vọt ở đầu S2** (trung bình 7,8 triệu trong 5 triệu step đầu, sau đó về 0.012). Trong S1 lệnh quay luôn bằng 0,
  nên bộ chuẩn hoá coi đầu vào này gần như không đổi (độ lệch chuẩn 0.001). Khi S2 đưa lệnh quay vào, giá trị sau chuẩn hoá
  lớn hơn bình thường hàng trăm lần. Policy đã hồi phục.
  Mọi model đều có đầu vào này, nhưng M3 và M4 nhận thêm 5 bản sao trong lịch sử, nên có thể bị ảnh hưởng mạnh hơn M1 và M2.

## 5. Terrain, độ khó 0.25

![Tỉ lệ sống trước và sau fine-tune](figures/m4/terrain_survival.png)

*Chỗ chỉ thấy hình thoi xanh là hai giá trị trùng hoặc gần trùng nhau.*

| Địa hình | Trước fine-tune | Sau fine-tune |
|---|---|---|
| Phẳng | 6/7 | **7/7** |
| Dốc nhẹ (4,3°) | 1/7 | **6/7** |
| Đồi (cao 16 cm) | 1/7 | **6/7** |
| Gồ ghề (nhiễu 4 cm) | 0/7 | 0/7 |
| Dốc đứng (10°) + khối cản cao khoảng 11 cm | 0/7 | 1/7 |
| **Tổng** | **8/35** | **20/35** |

Chi tiết sau fine-tune, dạng sống / sai số (m/s), in đậm là đạt:

| Địa hình | Đứng | Đi 0.5 | Đi 1.0 | Lùi 0.4 | Ngang 0.3 | Đi + quay | Chạy 2.0 |
|---|---|---|---|---|---|---|---|
| Phẳng | **91% / 0.06** | **100% / 0.05** | **100% / 0.09** | **100% / 0.05** | **100% / 0.06** | **100% / 0.04** | **100% / 0.24** |
| Dốc nhẹ | **100% / 0.02** | **100% / 0.05** | **100% / 0.09** | **100% / 0.04** | **100% / 0.05** | **100% / 0.04** | 48% / 0.33 |
| Đồi | 91% / 0.080 | **98% / 0.05** | **100% / 0.08** | **100% / 0.07** | **100% / 0.06** | **99% / 0.05** | **100% / 0.24** |
| Gồ ghề | 2% / 1.17 | 2% / 1.13 | 0% / 1.25 | 0% / 1.30 | 0% / 1.30 | 0% / 1.18 | 0% / 1.34 |
| Dốc đứng + vật cản | **100% / 0.02** | 1% / 1.26 | 0% / 1.40 | 4% / 1.10 | 44% / 0.38 | 5% / 0.90 | 0% / 1.48 |

Test đứng trên đồi trượt sát nút: sai số chỉ vượt giới hạn 0.08 một chút.

![Đường học khi fine-tune](figures/m4/finetune_curve.png)

*Các đỉnh nhọn đều đặn xuất hiện khi rất nhiều env cùng hết 20 s một lúc, không phải do policy tốt lên đột ngột.*

Độ dài episode tăng nhanh trong khoảng 40 triệu step đầu rồi dao động quanh 12–15 s. Chỉ train thêm với cùng cấu hình
có lẽ không đủ để giải quyết hai địa hình khó.

## 6. Vì sao thất bại

Đo lại checkpoint đã fine-tune trên 50 lượt mỗi test và ghi điều kiện làm lượt test kết thúc. Một lượt có thể thoả nhiều điều kiện cùng lúc.

| Test | Kết thúc sớm | Nghiêng > 60° | Hông thấp < 0.4 m | Ống chân chạm đất / vật cản | Hai chân vướng nhau |
|---|---|---|---|---|---|
| Gồ ghề, đứng | 48/50 | **36** | 10 | 2 | không tách riêng (tối đa 5) |
| Gồ ghề, đi 0.5 | 50/50 | 15 | 16 | 10 | 16 |
| Gồ ghề, đi 1.0 | 50/50 | 14 | 15 | 12 | 17 |
| Dốc đứng, đi 0.5 | 48/50 | 2 | 11 | **32** | 6 |
| Dốc đứng, đi 1.0 | 50/50 | 2 | **33** | 29 | 0 |

**Gồ ghề: robot mất thăng bằng thật.** Ngay cả khi chỉ cần đứng, robot thường đổ sau khoảng 4 s.
Khi đi, nguyên nhân trải đều giữa đổ người, khuỵu và vướng chân.

![Đất gồ ghề](figures/m4/rough.jpg)

**Dốc đứng: chủ yếu vấp vật cản.** Ở tốc độ 0.5 m/s, 29/48 lượt kết thúc chỉ vì ống chân chạm đất hoặc vật cản, khi robot chưa ngã.
Đây là luật của môi trường terrain và áp dụng cho cả 4 model. Một giải thích hợp lý, chưa được kiểm chứng: reward nhắm
nhấc chân 8 cm khi đi, thấp hơn khối cản khoảng 11 cm, và robot không nhìn thấy vật cản phía trước.

![Dốc đứng và vật cản](figures/m4/steep.jpg)

**Chạy 2 m/s trên dốc nhẹ (48 %): robot không ngã mà chạy lệch khỏi làn.** Cả 21/21 lượt kết thúc sớm đều do ra khỏi làn rộng 48 m.
Test chạy trên đất phẳng trước fine-tune (56 %) cũng vậy: 17/17 lượt. Robot chỉ nhận lệnh tốc độ quay, không nhận hướng cần giữ,
nên hướng chạy trôi dần. Hai con số này phản ánh khả năng giữ hướng, không phải thăng bằng.

## 7. Giới hạn

- **Chỉ 1 seed**, cho cả flat và fine-tune. Chênh lệch vài test giữa các model có thể là ngẫu nhiên.
- **Số test đạt là thước đo thô** (90 % là đạt, 89 % là trượt). Khi so sánh nên dùng tỉ lệ sống và sai số.
- **Terrain eval dùng một bản đồ cố định, trùng với bản đồ lúc fine-tune.** Kết quả không nói lên khả năng tổng quát sang bản đồ mới.
- **Actor được cho sẵn vận tốc thân**, nên lịch sử có thể ít giá trị hơn so với robot thật.
- Không so 20/35 với kết quả 19/55 của lần chạy cũ: độ khó, bộ test và lượng train đều khác.
- Mục 6 đo 50 lượt nên số liệu có thể lệch so với bộ 100 lượt ở mục 5. Đo lại cùng một test cũng lệch vài lượt.

## 8. So sánh với M1–M3

Điền khi có kết quả. Các model phải dùng cùng cấu hình ở mục 3.

| | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Tham số actor | | | | 333.530 |
| Flat, block cuối | | | | 8/8 |
| Terrain trước fine-tune | | | | 8/35 |
| Terrain sau fine-tune | | | | 20/35 |
| Tỉ lệ sống trung bình trên terrain (35 test) | | | | 62 % (trước: 44 %) |

- M4 so với M1: tác dụng của lịch sử cộng encoder.
- M4 so với M2: do lịch sử hay chỉ do mạng to hơn.
- M4 so với M3: encoder hay ghép thẳng.

**Đề xuất cho nhóm**

1. Chạy fine-tune terrain với 3 seed cho mỗi model, vì đây là phần so sánh chính.
2. Ghi riêng các lượt ra khỏi làn, không tính chung với ngã, cho cả 4 model.
3. Người làm M3 nên đo VRAM trước: M3 giữ lịch sử giống M4 nên cũng có thể cần trên 24 GB.

## 9. File kết quả

Nằm trong `runs/server_m4/` trên máy của người chạy M4 (không đưa lên git):

- `Bipedal-Locomotion/runs/m4/`: checkpoint và log của 31 block, `state.json`.
- `Bipedal-Locomotion/runs/m4_terrain/`: checkpoint fine-tune (`train/checkpoints/000102400000`), `results.json` và `summary.md` trước và sau.
- `videos/`: 12 video và `end_causes.jsonl` (số liệu mục 6).
