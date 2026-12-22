# Định hướng dự án: Robot hình người đi trên các địa hình khác nhau như thế nào?

_Robot Unitree G1 (29 khớp) · Mô phỏng MuJoCo MJX · Học tăng cường PPO · Thuyết trình 11/01/2027_

Tài liệu này nêu **những gì quan trọng nhất của dự án**, tức là những gì sẽ trình bày.
Tiến độ chi tiết xem ở [PROGRESS.md](PROGRESS.md).

---

## 1. Câu hỏi nghiên cứu

Robot thật không đo được trực tiếp những thứ quyết định nó có đi vững hay không:

- ma sát của sàn,
- lực đẩy từ bên ngoài,
- hình dạng mặt đất (khi không có camera).

Có nhiều cách thiết kế input cho policy: chỉ quan sát hiện tại, thêm history (vài quan sát gần
nhất), hoặc cho nhìn thấy độ cao mặt đất.

> **Câu hỏi:** trên **từng loại địa hình và từng mức khó**, các model với input khác nhau đi như
> thế nào? Địa hình nào làm chúng khác nhau, địa hình nào thì không?

Mục tiêu là một **bản đồ hiệu năng** (model × loại địa hình × mức khó), không phải chứng minh một
model thắng.

## 2. Thông điệp chính khi thuyết trình

1. **Train trong điều kiện ngẫu nhiên** (domain randomization) là yếu tố lớn nhất giúp robot đi vững.
2. **Trên sàn phẳng** (ma sát, cú đẩy), input khác nhau không làm các model khác nhau: M1 ≈ M3, kể cả
   với history dài hơn và train lâu hơn (thí nghiệm A, B).
3. **Trên địa hình**, bản đồ hiệu năng cho thấy:
   - loại địa hình nào và từ mức khó nào thì robot "mù" bắt đầu ngã;
   - ở đâu nhìn thấy mặt đất (oracle) tạo khác biệt, ở đâu không;
   - history có thay đổi gì ở những chỗ đó không.
4. **Phương pháp chặt chẽ:**
   - mọi model xuất phát từ cùng một policy;
   - có đối chứng capacity (input nhiễu);
   - nhiều seed;
   - test cả ở mức khó hơn mọi thứ đã gặp khi train.

## 3. Mạch trình bày (4 phần, phần 4 là phần chính)

```
1. Dạy robot đi, chạy   →   2. Sàn phẳng: ma sát + cú đẩy   →   3. Kiểm tra lại (A, B)   →   4. So model trên các địa hình
   (base policy)             (history có giúp?)        (thí nghiệm A, B)          (robot "mù")
```

### Phần 1: Base policy

- **Reward theo "đồng hồ bước chân"** (gait clock): quy định lúc nào mỗi chân chạm đất.
- **Curriculum có cổng kiểm tra.** Chỉ lên mức sau khi qua mọi bài test:
  1. đứng và đi;
  2. đi mọi hướng và xoay;
  3. chạy 2 m/s có pha bay.
- **Actor–critic bất đối xứng:** critic được xem thông tin đặc quyền, còn actor chỉ dùng cảm biến
  có trên robot thật.

### Phần 2: So model trên sàn phẳng (ma sát và cú đẩy)

| Model | Input của actor | Vai trò |
|---|---|---|
| M1 | quan sát hiện tại | baseline |
| M2 | + input nhiễu, cùng kích thước với M3 | đối chứng: mạng to hơn có tự giúp không? |
| M3 | + history 5 bước (0.1 s) | câu hỏi chính |

- **Cùng điểm xuất phát:** input mới có trọng số 0, nên lúc đầu 3 model hành xử y hệt nhau.
- **Cùng fine-tune:** ma sát ngẫu nhiên, ma sát đổi giữa chừng, cú đẩy ngẫu nhiên. Mỗi model 5 seed.
- **Bài test:** sàn thường, sàn trơn hơn mọi thứ đã gặp khi train, ma sát đổi đột ngột, đẩy ngang 1 m/s.
- **Kết quả:**
  - Fine-tune ngẫu nhiên giúp rất nhiều. Ví dụ đi 1 m/s trên sàn trơn: survival tăng từ 61 % lên 98 %.
  - M3 ≈ M1 ở mọi bài test.
  - M2 hơi kém hơn, tức là input thừa không miễn phí.

### Phần 3: Kiểm tra lại kết quả sàn phẳng (thí nghiệm A, B)

Trên sàn phẳng các model gần như bằng nhau. Trước khi kết luận, kiểm tra hai lý do có thể làm
khác biệt bị che mất (các paper thấy memory có ích như Siekmann 2020, RMA 2021, Li 2024 đều dùng
lịch sử dài hơn và train lâu hơn):

| Thí nghiệm | Giả thuyết | Cách làm |
|---|---|---|
| A | 0.1 s quá ngắn | history 25 bước (0.5 s) |
| B | train quá ngắn để học cách dùng history | train lâu gấp 4, đo ở block 2, 4, 8 |

Sàn phẳng chỉ là một điều kiện. Câu hỏi lớn hơn là: **khi mặt đất thay đổi, các model có còn bằng nhau không?** → Phần 4.

### Phần 4: So model trên các điều kiện địa hình khác nhau (phần chính)

- **Địa hình** theo chuẩn legged_gym (Rudin 2022). Các ô 8 m, có 7 loại × 10 mức khó:

  | Loại | Khi train (mức khó nhất) | Khi test (khó hơn) |
  |---|---|---|
  | phẳng | — | — |
  | dốc lên / xuống | 15° | 20° |
  | gồ ghề | ±5 cm | ±6.3 cm |
  | dốc gồ ghề | 15° + ±5 cm | 20° + ±6.3 cm |
  | cầu thang lên / xuống | bậc 15 cm | bậc 18.7 cm |

- **Curriculum kiểu "game":** robot đi tốt thì lên mức khó hơn, đi kém thì xuống mức dễ hơn.
- **4 model**, cùng train trên địa hình như nhau, chỉ khác input của actor:

  | Model | Input của actor |
  |---|---|
  | M1 | quan sát hiện tại ("mù") |
  | M2 | + input nhiễu (đối chứng capacity) |
  | M3 | + history 0.5 s |
  | M_oracle | + độ cao mặt đất quanh robot (35 điểm) |

- **Kết quả cần có:** với mỗi loại địa hình, đường survival (và quãng đường đi được) theo mức khó,
  mỗi model một đường. Từ đó đọc ra địa hình nào tách các model ra, và từ mức khó nào.

## 4. Những gì sẽ mang ra thuyết trình

- **Hình:**
  - sàn phẳng: survival theo từng bài test (cột theo model, chấm theo seed); survival theo thời
    gian train (thí nghiệm B);
  - **địa hình (hình chính):** lưới 6 ô, mỗi ô một loại địa hình, trục ngang là mức khó, mỗi model
    một đường survival; kèm heatmap model × địa hình ở mức khó nhất.
- **Video:**
  - trước và sau fine-tune trên sàn trơn;
  - M1 và M3 cùng bị đẩy;
  - 4 model trên cùng cầu thang và dốc gồ ghề, mức khó hơn train.
- **Kết luận** theo 4 thông điệp ở mục 2, cùng giới hạn của nghiên cứu: chỉ trong mô phỏng, chỉ
  dùng history dạng ghép thẳng (stacking), chưa có encoder hay LSTM.

## 5. Kế hoạch chốt (cập nhật 22/12)

Đây là kế hoạch duy nhất. Tiến độ thực tế ghi ở [PROGRESS.md](PROGRESS.md).

### Các quyết định đã chốt

| Câu hỏi | Quyết định | Lý do |
|---|---|---|
| Rút ngắn B? | **Không**, giữ đủ 19 ca eval ở block 2 / 4 / 8 | thời gian không gấp; giữ so sánh được với study gốc |
| K của M2 / M3 trên địa hình | **K = 25 (0.5 s)** | một bước chân ~0.4 s; history phải chứa ít nhất một bước mới có thông tin về mặt đất |
| Model trên địa hình | M1, M2, M3, M_oracle | M2 vẫn là đối chứng capacity |
| Số seed | pilot 1 seed; study chính **3 seed** (thêm seed 3–4 nếu còn thời gian) | 4 model × 3 seed vừa trong 1 tuần GPU |
| Độ dài fine-tune | **6 block** (295 triệu bước), từ base S3 | cần đủ lâu để curriculum lên mức khó; pilot sẽ kiểm tra |
| Lệnh khi train | chỉ đi bộ 0.3–1.0 m/s, giữ ma sát và cú đẩy ngẫu nhiên | chạy trên cầu thang ngoài phạm vi |
| Bài test địa hình | đi thẳng 0.6 m/s, 100 episode × 20 s, trên: phẳng + 6 loại × 3 mức (d = 0.5, d = 1 mức train khó nhất, d = 4/3 khó hơn train) = **19 ca** | đủ điểm để vẽ đường theo mức khó, cả trong và ngoài phạm vi train |
| Chỉ số | survival, quãng đường đi được, sai số vận tốc; mỗi ca: mean ± std qua seed | bản đồ hiệu năng model × địa hình × mức khó |
| Điều kiện qua pilot | ở mức d = 4/3, survival của M1 **dưới 80 %** ở ít nhất 2 loại địa hình, và oracle không kém M1 | nếu mọi model đều ~100 % thì bản đồ không có gì để đọc: tăng độ khó và pilot lại |

### Lịch

| Ngày | GPU (H100) | Việc trên laptop |
|---|---|---|
| 22/12 – 02:00 23/12 | A (K = 25) | hoàn thiện code địa hình: `expand_obs_checkpoint.py` (scan cho critic), M_oracle + 19 ca test trong `run_temporal_study.py`, stage `periodic_v3_T_terrain.json`; chạy test |
| 23/12 – ~15:30 24/12 | B (train 8 block) | video base trên địa hình (kiểm tra chân chạm đất), viết sẵn script phân tích địa hình |
| 24/12 tối | chạy thử ngắn code địa hình | phân tích A + B → cập nhật TEMPORAL_STUDY, report, slide phần 3 |
| 25 – 27/12 | **Pilot:** M1 + M_oracle, 1 seed, 6 block, 19 ca test | xem video, kiểm tra điều kiện qua pilot |
| 28 – 29/12 | dự phòng: tăng độ khó và pilot lại nếu không qua | |
| 30/12 – 05/01 | **Study chính:** 4 model × 3 seed (+ seed 3–4 nếu kịp) | theo dõi qua Telegram |
| 06 – 10/01 | (GPU rảnh: render video) | phân tích, report, slide, tập thuyết trình |
| **11/01** | | **Thuyết trình** |

Ước lượng thời gian GPU (đo trên H100: 1 block ≈ 15 phút trên sàn phẳng, 1 ca eval ≈ 4.4 phút):
mỗi job địa hình ≈ 6 block + 19 ca ≈ 3 giờ (địa hình có thể chậm hơn sàn phẳng; pilot sẽ đo).
Study chính 12 job ≈ 1.5–2 ngày; thêm seed 3–4 (8 job) ≈ 1 ngày.
