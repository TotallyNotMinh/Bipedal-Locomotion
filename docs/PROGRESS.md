# Tiến độ dự án

_Cập nhật: 22/12/2026. Định hướng chung xem ở [PLAN.md](PLAN.md)._

| Phần | Nội dung | Trạng thái |
|---|---|---|
| 1 | Base policy (đi, đi mọi hướng, chạy) | ✅ Xong |
| 2 | Study M1 / M2 / M3 dưới ma sát và cú đẩy, 5 seed | ✅ Xong |
| 3 | Thí nghiệm A (history 0.5 s) và B (train lâu gấp 4) | 🔄 Đang chạy trên H100 |
| 4 | Bản đồ hiệu năng 4 model × 7 loại địa hình × mức khó | 🔄 Đang viết code; môi trường địa hình đã có |
| — | Report, slide | 🟡 Có bản theo Phần 1–2; cập nhật sau Phần 3–4 |

---

## Phần 1: Base policy ✅

- **Train lại từ đầu** trên AWS A10G, 18–19/12:
  - S1 (đứng, đi) pass ở block 3;
  - S2 (đi mọi hướng) pass ở block 7;
  - S3 (chạy 2 m/s) pass ở block 5, với 14 % thời gian bay.
- **Checkpoint:** `runs/curriculum/S3_block05/train/checkpoints/000049152000`. Đây là điểm xuất phát
  của mọi thí nghiệm sau.

## Phần 2: Ma sát và cú đẩy ✅ (xong 21/12)

- **Thiết kế:** 3 model × 5 seed, mỗi model fine-tune 2 block (98 triệu bước). Bài test gồm sàn
  thường, sàn trơn μ = 0.25, ma sát đổi 1.0 → 0.3, và đẩy ngang 1 m/s.
- **Kết quả chính:**
  - Fine-tune ngẫu nhiên giúp rất nhiều so với base. Đi 1 m/s trên sàn trơn: 61 % → 98 %.
    Chạy 2 m/s trên sàn trơn: 7 % → khoảng 40 %.
  - M3 ≈ M1 ở mọi bài test, chênh lệch nằm trong độ lệch chuẩn giữa các seed.
  - M2 hơi kém hơn. Đây là model duy nhất làm hỏng kỹ năng cũ (đi ngang, 2/5 seed).
- **Bảng, hình và chi tiết:** `docs/study_results/` và [TEMPORAL_STUDY.md](TEMPORAL_STUDY.md).
- **Report:** `report/main.tex` (11 trang, đã bỏ phần dáng đi giống người).
- **Slide:** `docs/presentation/`.

## Phần 3: Thí nghiệm A + B 🔄

- **Máy:** H100 80 GB (neo.fpt.ai), tmux session `ab`. Launcher: `scripts/fpt/run_followups.sh`.
- **A:** M2 + M3 với history 25 bước, 3 seed, thư mục `runs/study_K25`. Chạy lại 22/12 lúc 14:26
  (lần đầu bị chạy trùng hai bản). Dự kiến xong ~02:00 ngày 23/12.
- **B:** M1 + M3, train 8 block, đo ở block 2 / 4 / 8, 3 seed, thư mục `runs/study_long`.
  Tự chạy sau khi A xong. Dự kiến xong ~15:30 ngày 24/12.
- **Tốc độ trên H100:** 1 block ≈ 15 phút (74k bước/giây), 1 ca eval ≈ 4.4 phút.
- **Theo dõi:** bot Telegram chạy trong tmux `tg` trên H100.
- **Đã kiểm tra:**
  - eval base trên H100 khớp với số cũ (survival 100 %, sai số 0.051);
  - bản chạy thử ngắn của cả pipeline (K = 25, đo giữa chừng) đều pass.
- **Khi xong:** chạy `scripts/compare_temporal_followups.py` (launcher tự chạy) để có bảng và hình.

## Phần 4: Địa hình 🔄

**Đã xong (22/12):**

- `src/envs/terrain_v3.py`: 7 loại địa hình (phẳng, dốc lên / xuống, gồ ghề, dốc gồ ghề,
  cầu thang lên / xuống) × 10 mức khó, ô 8 m. Mức test khó hơn train là d = 4/3: dốc 20°, bậc 18.7 cm.
- `src/envs/g1_v3.py`:
  - sàn phẳng được thay bằng heightfield; actor vẫn mù;
  - critic được thêm height scan 35 điểm;
  - tuỳ chọn oracle (`HistoryConfig(scan=True)`);
  - chế độ eval trên một ô lớn 48 m;
  - curriculum kiểu game (lên hoặc xuống mức theo quãng đường đi được).
- Môi trường sàn phẳng cũ giữ nguyên kích thước observation và chuỗi số ngẫu nhiên, nên checkpoint
  cũ vẫn dùng được.
- `tests/test_terrain_v3.py`: test hình dạng địa hình, độ cao mặt đất so với va chạm thật của MuJoCo
  (sai lệch dưới 2 mm), robot xuất hiện đứng vững, curriculum lên và xuống mức đúng.
- Hình xem trước: `docs/terrain_preview/`.

**Còn lại:**

1. ✅ `scripts/train.py`: đã có `--eval-terrain TYPE D` và `--terrain-scan` (oracle); eval địa hình
   ghi thêm quãng đường đi được (`mean_distance_m`).
2. ✅ `expand_obs_checkpoint.py`: `--critic-scan` / `--actor-scan`. Normaliser của scan lấy mean/std
   ước lượng từ địa hình train (`terrain_v3.scan_statistics`, std ≈ 0.03–0.13), không phải std 1.
3. ✅ `run_temporal_study.py`: M_oracle; stage có địa hình thì tự dùng 19 ca test (đi thẳng 0.6 m/s,
   ma sát thường, không đẩy). Sanity check theo từng model, nên study chính dùng lại job của pilot.
4. ✅ Stage `configs/stages/periodic_v3_T_terrain.json`; launcher `scripts/fpt/run_terrain.sh pilot|main`
   (thư mục `runs/terrain_study`).
5. ✅ Test: `tests/test_terrain_study.py` + toàn bộ `test_temporal_study.py`, `test_m1_trainer.py` pass.
   Chạy thử train trên laptop không được (hết RAM khi compile), nên chạy thử trên H100.
6. Đưa code lên H100 sau khi B xong (24/12), chạy thử ngắn (`--smoke` với init oracle), rồi
   **pilot** M1 và oracle (25–27/12): `bash scripts/fpt/run_terrain.sh pilot`.
7. Study chính: `bash scripts/fpt/run_terrain.sh main`, 4 model × 3 seed, K = 25 (30/12 – 05/01).
   Chi tiết ở PLAN.md mục 5.

## Hạ tầng

- **H100:** `ssh -i ~/.ssh/id_ed25519 root@124.197.18.254`. Repo ở `~/Bipedal-Locomotion`, môi
  trường nạp bằng `source ~/g1env.sh`. Base S3 và `runs/study` đã có trên máy.
- **AWS g5.2xlarge:** không còn cần. Dữ liệu đã chép về laptop tại `runs/aws/server/` và lên H100.
  Nên stop hoặc terminate máy để khỏi tốn tiền.
