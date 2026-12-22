# Định hướng dự án: Robot hình người có cần "trí nhớ ngắn hạn" để đi vững?

_Robot Unitree G1 (29 khớp) · Mô phỏng MuJoCo MJX · Học tăng cường PPO · Thuyết trình 11/01/2027_

Tài liệu này nêu **những gì quan trọng nhất của dự án**, tức là những gì sẽ trình bày.
Tiến độ chi tiết xem ở [PROGRESS.md](PROGRESS.md).

---

## 1. Câu hỏi nghiên cứu

Robot thật không đo được trực tiếp những thứ quyết định nó có đi vững hay không:

- ma sát của sàn,
- lực đẩy từ bên ngoài,
- hình dạng mặt đất (khi không có camera).

Nó chỉ cảm nhận được **hậu quả** của chúng theo thời gian: chân trượt, thân nghiêng, bước hụt.

> **Câu hỏi:** cho policy xem lại vài quan sát gần nhất (history) có giúp robot tự suy ra điều nó
> không nhìn thấy, và nhờ đó đi vững hơn không? Nếu có thì **trong điều kiện nào**?

## 2. Thông điệp chính khi thuyết trình

1. **Train trong điều kiện ngẫu nhiên** (domain randomization) là yếu tố lớn nhất giúp robot đi vững.
2. **Trí nhớ ngắn (0.1 s) không giúp** khi đối mặt với ma sát và cú đẩy. Robot học một dáng đi
   "cẩn thận chung" dùng được cho mọi trường hợp, nên không cần đoán đang có gì thay đổi.
3. **Khi robot không nhìn thấy mặt đất**, history có giúp không? So sánh với một robot được nhìn
   thấy (oracle) cho biết history lấy lại được bao nhiêu phần lợi thế đó.
4. **Phương pháp chặt chẽ:**
   - mọi model xuất phát từ cùng một policy;
   - có đối chứng capacity (input nhiễu);
   - nhiều seed;
   - có bài test khó hơn mọi thứ đã gặp khi train.

## 3. Mạch trình bày (4 phần)

```
1. Dạy robot đi, chạy   →   2. Ma sát + cú đẩy   →   3. Vì sao không giúp?   →   4. Địa hình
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

### Phần 2: So sánh 3 model dưới ma sát và cú đẩy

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

### Phần 3: Vì sao history không giúp?

Các paper cho thấy memory có ích (Siekmann 2020, RMA 2021, Li 2024) đều dùng lịch sử dài hơn và
train lâu hơn. Hai thí nghiệm kiểm tra hai nguyên nhân này:

| Thí nghiệm | Giả thuyết | Cách làm |
|---|---|---|
| A | 0.1 s quá ngắn | history 25 bước (0.5 s) |
| B | train quá ngắn để học cách dùng history | train lâu gấp 4, đo ở block 2, 4, 8 |

### Phần 4: Robot "mù" trên địa hình (phần chính mới)

- **Ý tưởng:** địa hình là thứ không thể xử lý bằng một dáng đi chung. Robot không nhìn thấy mặt
  đất thì chỉ suy ra được đang lên dốc hay lên cầu thang qua nhiều bước chân. Đây là tình huống
  memory có khả năng giúp nhất (Lee 2020, Siekmann 2021).
- **Địa hình** theo chuẩn legged_gym (Rudin 2022). Các ô 8 m, có 7 loại × 10 mức khó:

  | Loại | Khi train (mức khó nhất) | Khi test (khó hơn) |
  |---|---|---|
  | phẳng | — | — |
  | dốc lên / xuống | 15° | 20° |
  | gồ ghề | ±5 cm | ±6.3 cm |
  | dốc gồ ghề | 15° + ±5 cm | 20° + ±6.3 cm |
  | cầu thang lên / xuống | bậc 15 cm | bậc 18.7 cm |

- **Curriculum kiểu "game":** robot đi tốt thì lên mức khó hơn, đi kém thì xuống mức dễ hơn.
- **Model:** M1, M2, M3, và **M_oracle**. Oracle được "nhìn" độ cao mặt đất quanh mình, là giới hạn trên.
- **Câu hỏi chính:** history lấy lại được bao nhiêu phần khoảng cách giữa robot mù (M1) và robot
  nhìn được (oracle)?
- **Điểm kiểm tra sớm (pilot):** nếu oracle không hơn M1 rõ ràng thì địa hình quá dễ và phải tăng độ khó.

## 4. Những gì sẽ mang ra thuyết trình

- **Hình:** survival theo từng bài test (cột theo model, chấm theo seed); đường cong survival theo
  thời gian train (thí nghiệm B); survival theo loại địa hình và độ khó (M1 / M3 / oracle).
- **Video:**
  - trước và sau fine-tune trên sàn trơn;
  - M1 và M3 cùng bị đẩy;
  - robot mù và oracle trên cầu thang.
- **Kết luận** theo 4 thông điệp ở mục 2, cùng giới hạn của nghiên cứu: chỉ trong mô phỏng, chỉ
  dùng history dạng ghép thẳng (stacking), chưa có encoder hay LSTM.

## 5. Lịch đến buổi thuyết trình

| Thời gian | Việc |
|---|---|
| 18 – 21/12 | Phần 1 và Phần 2 |
| 22 – 24/12 | Phần 3 (thí nghiệm A + B trên GPU); viết môi trường địa hình |
| 25 – 30/12 | Phần 4: pilot trên địa hình |
| 31/12 – 06/01 | Phần 4: study chính trên địa hình |
| 07 – 10/01 | Phân tích, report, slide, video, tập thuyết trình |
| **11/01** | **Thuyết trình** |
