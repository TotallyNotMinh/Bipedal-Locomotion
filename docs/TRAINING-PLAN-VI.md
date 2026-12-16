# Kế hoạch train G1: bám hướng, điều chỉnh tốc độ, đứng yên → fine-tune địa hình

**Ngày rà soát:** 28/11/2026.  
**Trạng thái:** đã bổ sung reward profile `humanlike` và kiểm tra PPO smoke trên GPU; curriculum tốc độ/địa hình mới chưa được triển khai, chưa chạy training dài.  
**Nguồn chính:** `/home/nekoartisan/Downloads/PLAN-1.md` và source thực tế trong `/home/nekoartisan/Downloads/Bipedal-Locomotion-main`. Hai bản `PLAN-1.md` trong Downloads và trong repo có nội dung giống nhau; đường dẫn `Plan-1.md` người dùng đưa không tồn tại do khác chữ hoa/thường.

## 1. Quyết định chính

**Train một policy command-conditioned trên flat trước; đứng yên là một chế độ của cùng policy, không phải policy khác. Chỉ warm-start sang địa hình khi policy vượt bộ kiểm định flat đầy đủ.**

Lộ trình:

```text
Kiểm tra simulator / reward / checkpoint
  → flat: đứng + đi chậm phía trước
  → flat: tăng tốc phía trước
  → flat: trái / phải / lùi / chéo và giữ hướng
  → flat: dừng–đi, tăng–giảm tốc, đổi hướng trong cùng episode
  → lưu checkpoint flat bất biến + đánh giá zero-shot địa hình
  → gentle_slopes
  → rolling_hills
  → rough_terrain
  → steep_slopes_obstacles, chỉ khi các kỹ năng trước còn tốt
  → một policy mixed cuối cùng, kiểm định riêng từng địa hình
```

Đây là nhánh **capability training** theo yêu cầu hiện tại. Giữ nguyên nhánh M1 reference để không biến kết quả reward/curriculum mới thành baseline nguyên bản của PLAN-1. M2–M4 và benchmark ma sát/push vẫn có vị trí trong nghiên cứu gốc, nhưng không phải điều kiện để bắt đầu xây dựng khả năng đi lại này. Bậc/chướng ngại khó vẫn là mục tiêu mở rộng; không cam kết đạt toàn bộ độ khó tối đa chỉ vì đã dành đủ steps.

**Mọi tốc độ, ngưỡng đánh giá, tỷ lệ sampling và budget mới dưới đây đều là cấu hình khởi điểm đề xuất, chưa phải kết quả thực nghiệm hay bảo đảm hội tụ.**

## 2. Kiến trúc và reward: giữ gì, bổ sung gì

### 2.1. Dùng đường train thật, không dùng các thông số placeholder

| Hạng mục | Source hiện có | Quyết định |
|---|---|---|
| Robot | G1 29 actuator; `g1_m1.py:25–30` kiểm tra asset | Giữ nguyên; không dùng mô tả 23-DOF cũ ở phần đầu README |
| Actor / critic | Hai MLP riêng, hidden layers `(256, 256)`, đều nhận `state`; `train_kaggle.py:20–21` | Khởi đầu giữ kiến trúc để tách ảnh hưởng curriculum/reward |
| Input / output | `state` 103 chiều; action 29 chiều; có hành động trước và pha bước, không có cửa sổ history bổ sung | Giữ shape để có thể warm-start checkpoint M1 tương thích |
| Điều khiển | PD position target `q_default + 0.5 × action` trong task pinned | Không đổi gain/action scale trong cùng một thí nghiệm curriculum |
| Thời gian | Quyết định 0,02 s; vật lý 0,002 s; episode reference 1.000 quyết định | Gate chuẩn 20 s; có kiểm tra dài hơn riêng |
| Terrain thật | `G1TerrainM1` tạo heightfield collision, mỗi episode chọn một lane | Dùng lớp này làm nền cho nhánh terrain |
| Restore | Nạp weights và normalization; không phải resume optimizer/RNG/counter | Ghi rõ warm-start và số steps mới ở từng stage |

### 2.2. Những gì trainer chưa làm được

- `--eval-command` chỉ dùng khi **eval**, không ép command cho training.
- `--difficulty` cố định cả lần chạy; `--terrain mixed` chọn đều các category lúc reset. Chưa có curriculum tiến triển trong đường PPO này.
- `TerrainCurriculum` và `UnifiedG1TerrainEnv` là phần riêng; có file hoặc test pass không có nghĩa chúng đã điều khiển PPO trong `train_kaggle.py`.
- `UnifiedG1TerrainEnv` còn dùng placeholder obs58/action23 và nhận observation từ bên ngoài, không phải simulator của đường PPO M1. Không thay nó vào đường train thật chỉ vì có sẵn `update_curriculum()`.
- `--eval-world` hiện chỉ có cho mixed evaluation, không phải world-command training trên flat.
- `gate_a.json` kiểm tra sống đủ horizon và mean tracking error ở `[0.5, 0, 0]`; chưa đủ chứng minh đứng yên, đi đúng hướng ở nhiều tốc độ hoặc thực sự vượt chướng ngại.
- Mixed eval không có trường `passed` cho từng terrain. Cần một bộ quyết định gate mới, không suy diễn từ việc file JSON được tạo.
- Logging hiện ghi scalar callback, nhưng trainer chưa bật Brax `log_training_metrics` và đang tắt train-time evaluation. Cần bổ sung episodic return, reward-component curves và episode outcomes thật; chưa thể mặc định `metrics.jsonl` đã có chúng.

### 2.3. Reward cho đi và đứng phải không xung đột

Task pinned có reward tracking, phase, feet-air-time và phạt pose/termination. Nó đã có `stand_still`, nhưng feet-air-time bỏ qua command và nhánh cố định phase lúc zero-command đang được comment. Vì vậy cần kiểm thử chế độ đứng, không mặc định zero command đồng nghĩa hai chân đứng yên. Các điểm này có thể đối chiếu trực tiếp với source task tại đúng revision đã khóa.[1]

Đề xuất nhánh reward `locomotion_capability_v1`:

1. Giữ tracking XY và yaw là mục tiêu chính; reward và evaluator phải dùng cùng frame.
2. Khi command thực sự bằng zero: không thưởng bước chân/air-time; thêm hoặc điều chỉnh phạt vận tốc thân, yaw-rate, vận tốc khớp và trượt chân. Ưu tiên hai chân tiếp xúc, nhưng cho phép chỉnh thăng bằng nhỏ.
3. Khi đang đi: dùng gait reward có điều kiện, clearance đo so với nền tại chân; không dùng độ cao chân tuyệt đối trên đồi/dốc.
4. Bật phạt action-rate/energy ở mức nhỏ sau khi có gait; không tăng mạnh nhiều hệ số một lúc. Reward reference đang có các hệ số này bằng 0.
5. Nếu policy đứng lì khi nhận tốc độ thấp, thử tracking chuẩn hóa theo tốc độ hoặc một thành phần progress **có điều kiện command khác zero**, được chặn biên. Không thưởng displacement khi được yêu cầu đứng.
6. Trước PPO dài, unit-test tổng reward và từng thành phần trên các trạng thái có kiểm soát: đúng lệnh, đứng lì khi cần đi, đi ngược, trôi ngang, quay vòng; trong chế độ đứng so sánh đứng ổn với giậm chân/trôi người. Đây là kiểm tra shaping, chưa thay thế đánh giá policy.
7. Không vô tình bật phạt world vertical velocity hoặc world base-height khiến việc leo dốc bị phạt chỉ vì tăng cao độ. Nếu dùng các term này, phải thiết kế lại theo terrain và version hóa.

Không sửa trực tiếp `site-packages`. Thêm environment/config capability có version trong repo; giữ nguyên reference để chạy lại được. Giữ họ thuật toán PPO với clipped objective thay vì đổi thuật toán trong lúc kiểm định curriculum.[2] Đường thực thi vẫn dùng implementation Brax hiện tại.

### 2.4. Đã cài: reward `humanlike` cho dáng đi và nhấc chân thích ứng

**Bật bằng `--reward-profile humanlike`** trên flat hoặc mixed. Không chỉ thêm mô tả: hàm `humanlike_terms()` và `gait_targets()` nằm trong `src/envs/humanlike_reward.py`, được gọi từ `G1M1.humanlike_reward()` trong đường PPO thật. Profile mặc định khi train mới vẫn là `reference`; khi restore, trainer kế thừa profile từ `m1_config.json` nếu metadata còn đi cùng checkpoint. Eval từ chối profile khác metadata để tránh thay đổi gait phase âm thầm. Khi copy checkpoint, giữ cả run config hoặc chỉ rõ profile nếu metadata bị tách rời.

**Đây là shaping heuristic, không phải motion-capture imitation và chưa chứng minh robot đi giống người.** Các mục thiết kế ở 2.3 chưa đồng nghĩa toàn bộ capability curriculum đã hoàn thành.

| Thành phần đã cài | Tác dụng / trọng số trước khi nhân dt |
|---|---|
| `human_clearance` | Bám quỹ đạo nhấc chân mượt theo swing phase; `+0.50` |
| `human_contact` | Nhịp chân trái/phải lệch nửa chu kỳ, stance/swing phù hợp; `+0.25` |
| `human_arm_swing` | Khuyến khích tay và chân cùng bên vung ngược chiều, giảm ảnh hưởng khi đi ngang; `+0.05` |
| `human_stance_slip` | Phạt vận tốc bàn chân thực khi tiếp xúc, không nhầm vận tốc thân là trượt chân; `−0.15` |
| `human_feet_width` | Phạt chân bắt chéo hoặc quá rộng; vùng không phạt 0,10–0,40 m theo trục ngang thân; `−0.10` |
| `human_action_rate` | Phạt action thay đổi gắt; `−0.01` |
| `human_stand` | Ở zero-command: phạt drift/yaw-rate, chuyển động khớp và nhấc chân/mất double support; `−0.50` |

Reward tracking, posture, joint limits và termination gốc được giữ. Trong profile mới, tắt reward feet-phase/air-time và cost feet-slip cũ để không chồng các mục tiêu mâu thuẫn. Tổng reward vẫn được nhân control dt đúng một lần bởi task upstream.

**Độ nhấc chân thích ứng:**

- Mốc đi thường là **6 cm**; mốc tốc độ cao là **12 cm**. Blend tăng từ tốc độ command 1,0 lên 1,8 m/s, không dùng tốc độ thân tự phát để chọn chạy.
- Probe heightfield phía trước từng chân theo hướng command thế giới; tăng peak theo `0.8 × positive terrain rise`, chặn peak ở **22 cm**. Đo clearance từ đáy đế chân tới nền local, không lấy world Z; heightfield chỉ dùng trong reward, actor vẫn 103 chiều.
- Chỉ nhấc theo swing phase với đường cong sin-bình-phương, không thưởng nhấc càng cao càng tốt. Ở lệnh đứng, target nhấc chân bằng 0 và các bonus bước chân bằng 0.
- Tần số mục tiêu tăng 1,3 → 2,2 Hz; stance duty giảm 0,62 → 0,45. Duty của chế độ tốc độ cao cho phép flight ngắn, không ép mọi tốc độ phải luôn một chân chống.
- Bonus style chỉ có khi còn sống và đang bám vận tốc/yaw command; không được dùng style score để thay gate task. Dù vậy vẫn phải kiểm tra reward hacking bằng rollout.

**Giới hạn:** mức 22 cm là target cap ban đầu, không bảo đảm vượt platform danh nghĩa 25 cm hoặc mọi discontinuity ở d=1. Probe ngắn theo hai điểm cũng không phải bộ lập kế hoạch đặt chân. Chưa thêm height-scan cho actor, reference motion hoặc curriculum chạy. Sampler training mặc định vẫn là sampler cũ; có reward hỗ trợ lệnh 1,8 m/s không có nghĩa trainer đang lấy mẫu đầy đủ tốc độ đó.

Clearance dùng 9 điểm đế chân và hai probe phía trước, có thể bỏ sót đỉnh hẹp giữa các mẫu. Cost slip dùng vận tốc foot-site XY làm proxy, không phải vận tốc tiếp tuyến chính xác tại điểm contact. Khi đổi version/weights/target sau này, phải giữ source/config snapshot để eval checkpoint cũ: resolver hiện kiểm tra tên profile, chưa tự đối chiếu mọi tham số giữa metadata và code mới.

**Mở rộng yêu cầu chạy:** sau F4, có thể bổ sung stage R riêng để mở command range tốc độ cao, thử duty/cadence mới và đánh giá tracking + flight duration + contact forces + té ngã. Chỉ gọi là chạy khi rollout đo được gait tương ứng, không chỉ vì target duty dưới 0,5. Không tự chạy stage này trong lần sửa reward.

## 3. Hợp đồng command: đúng tốc độ, đúng hướng, không quay vòng

### 3.1. Định nghĩa đầu vào

- Command gồm vận tốc phẳng và yaw-rate; lệnh **đứng** là toàn bộ vector bằng 0, không phải chỉ `vx=0`.
- Mặc định mục tiêu người dùng là hướng di chuyển trong **world XY**. Chuyển world velocity sang local command bằng **yaw-only rotation** ở mỗi quyết định; tránh dùng phép quay 3D có roll/pitch làm sai mục tiêu khi lên dốc.
- Tách hướng di chuyển và hướng nhìn của robot. Giai đoạn đầu giữ heading tham chiếu, cho phép bước ngang/lùi mà không bắt robot luôn quay mặt theo vector vận tốc. Nếu muốn quay mặt theo hướng đi, dùng một chế độ heading-controller riêng, ghi rõ trong run config.
- Heading-controller phía ngoài có thể sinh yaw-rate command từ sai lệch yaw đã wrap/clamp; không cần thêm target heading vào observation 103 chiều. Đánh giá cả high-level command lẫn local command thực đưa vào actor.
- Sau khi đổi command: reward transition đó phải gắn với command đã điều khiển transition, observation kế tiếp phải chứa command mới. Kiểm thử để không lệch một bước.

### 3.2. Sampling và chuyển chế độ

- Sampling theo **bin tốc độ** để tốc độ cao không lấn hết đi chậm/đứng. Zero-command phải là một atom có xác suất riêng.
- Sampler reference hiện lấy độc lập `vx∈[-1,1]`, `vy∈[-0.5,0.5]`, yaw-rate `∈[-1,1]`, với xác suất 10% cả vector bằng zero; đây không phải curriculum. Các trường upstream `command_config.a/b` không được sampler này sử dụng, nên phải kiểm tra hành vi sampling thật thay vì chỉ sửa các trường đó.
- Luôn giữ khoảng 20% episode/segment đứng ở các stage flat ban đầu; điều chỉnh tỷ lệ sau khi có evidence, không bỏ zero khi nâng tốc độ.
- Train cả episode command cố định và episode đổi command, giữ mỗi segment khoảng 3–6 s. Kiểm tra thêm jump command có kiểm soát; không chỉ train lệnh được làm mượt.
- Có thể thử ramp khoảng 0,3–0,8 s cho một phần transition. Gate phải ghi rõ target là ramp hay step; không đánh giá theo lệnh đã làm mượt rồi quảng cáo đáp ứng tức thời.
- Khởi đầu reset pose/velocity nhẹ hơn reference nếu cần; tăng dần về phân phối reset đã freeze. Ghi đây là thay đổi environment, không phải bản M1 nguyên gốc.

## 4. Curriculum flat

**Giá trị khởi điểm:** tiến tới 1,2 m/s phía trước; bước ngang/lùi tối đa 0,5 m/s trước. Không đòi 1,2 m/s ở mọi hướng hoặc trên mọi địa hình. Core curriculum vẫn ưu tiên đi bộ; chạy là stage mở rộng R sau khi đi/dừng tốt, theo yêu cầu bổ sung ở 2.4. Không đặt mục tiêu nhảy.

| Stage | Phân phối command đề xuất | Điều kiện để chuyển tiếp |
|---|---|---|
| F1 — đứng + bước chậm | 30% zero; còn lại đi trước 0,1–0,4 m/s, yaw mục tiêu ổn định | Đứng thực sự không giậm chân liên tục; đi 0,1/0,2/0,4 đúng chiều |
| F2 — tăng tốc | 20% zero; sampling đều các bin 0,1–0,4, 0,4–0,8 rồi mở 0,8–1,2 m/s | Mỗi bin mới đạt gate; các bin cũ vẫn đạt |
| F3 — đa hướng | 20% zero; giữ đi trước; thêm trái/phải/lùi 0,1–0,5 m/s rồi các hướng chéo | Kiểm tra riêng từng hướng và từng bin; không lấy pooled score để che một hướng lỗi |
| F4 — chuyển động theo chuỗi | Phối hợp fixed command và stop–go, tăng–giảm tốc, đổi hướng; thêm yaw-rate nhỏ nếu cần | Đi→dừng→đi, đổi hướng không ngã; giữ các gate fixed-command |

Nếu F1 khó hội tụ, bắt đầu phần moving với 0,3–0,5 m/s dễ quan sát progress hơn, rồi bổ sung 0,1–0,2. **Thứ tự mở curriculum có thể đổi theo pilot, nhưng đầu ra cuối vẫn phải gồm tốc độ thấp.** Không chọn riêng một clip vài bước để tuyên bố đã đi ổn định.

### Gate flat đề xuất

- Mỗi case: 100 trial × 20 s, cùng reset seeds giữa checkpoint; không autoreset trong trial. Dùng validation seeds cho lựa chọn checkpoint; giữ một bộ final-test độc lập.
- Moving: ít nhất 90/100 trial **đồng thời** sống đủ horizon, đi đúng chiều, đạt signed progress tối thiểu và sai số trong giới hạn. Sau settling 2 s, đề xuất mean XY error ≤ `min(0.15, max(0.03, 0.20 × speed))` m/s; signed progress ≥ 70% tích phân command trên cùng cửa sổ. Nhờ vậy lệnh 0,1 m/s không thể pass chỉ vì đứng im và error dưới 0,25.
- Báo cáo thêm heading drift, cross-track drift, yaw-rate error. Gate ban đầu: heading drift cuối trial ≤ 10° với case giữ heading, cross-track displacement ≤ 0,3 m; hiệu chỉnh bằng pilot và freeze trước final evaluation.
- Standing: ít nhất 90/100 trial sống đủ horizon; sau settling 2 s mean speed ≤ 0,05 m/s, dịch chuyển so với vị trí đầu cửa sổ ≤ 0,15 m, yaw drift ≤ 10°; kiểm tra double support và tỷ lệ swing để loại giậm chân tại chỗ. Đề xuất double-support ≥ 90% và mỗi chân không có swing rõ rệt quá 5% thời gian; đo bằng contact + local clearance, không chỉ contact rung.
- Stop–go: sau command zero đạt speed ≤ 0,05 m/s trong tối đa 2 s và giữ được ít nhất 2 s; báo cáo quãng đường hãm. Tiếp tục đi lại thành công sau khi nhận command mới.
- Bổ sung các rollout 60 s ở đứng, đi chậm, đi vừa, đi nhanh và stop–go để tìm bất ổn dài hạn; chạy trong arena đủ rộng và phân loại boundary exit riêng với fall. Không áp gate 20 s nguyên xi cho video dài.

Ghi cả error chỉ khi còn sống và error có phạt phần thời gian sau ngã như evaluator hiện tại. Không loại trial ngã khỏi mẫu; đồng thời không chẩn đoán tracking kém chỉ từ metric bị dominated bởi thời gian sau ngã.

## 5. Fine-tune địa hình trong folder

### 5.1. Chốt checkpoint cha và kiểm tra zero-shot

- Chọn checkpoint flat vượt **toàn bộ** gate đứng/đi/đa hướng/chuyển lệnh; copy bất biến, tính digest, lưu config và normalization.
- Trước fine-tune, chạy zero-shot trên từng terrain ở độ khó nhẹ. Lưu bảng riêng để phân biệt khả năng chuyển giao với kết quả đã train trên terrain.
- Một nhánh fine-tune tuần tự tạo **một policy tổng hợp**: flat → dốc → đồi → rough → steep. Không train năm specialist rồi coi đó là một policy biết cả năm loại.

### 5.2. Mở category tuần tự, không mixed tất cả từ đầu

| Thứ tự | Category đúng tên trong YAML | Khởi đầu / tăng độ khó | Command ban đầu |
|---|---|---|---|
| T1 | `gentle_slopes` | `d=0 → 0.25 → 0.50 → 0.75 → 1.0`; có thể dùng bước 0,05 gần biên pass/fail | 0,2–0,5 m/s lên dốc; kiểm tra xuống dốc riêng; sau đó đứng và chéo |
| T2 | `rolling_hills` | Bắt đầu `d=0`, tăng khi đạt gate; terrain seed train/val/test tách riêng | 0,2–0,5 m/s; giữ các hướng đã đạt |
| T3 | `rough_terrain` | Bắt đầu `d=0`; theo dõi vấp chân, clearance và slip; có thể cần mức bridge nhẹ hơn cấu hình gốc | 0,15–0,4 m/s trước; sau đó mở rộng theo evidence |
| T4 | `steep_slopes_obstacles` | Đầu tiên bridge từ dốc đơn giản, sau đó geometry gốc ở `d=0`; chỉ tăng khi thực sự vượt ridge/platform | 0,25–0,5 m/s, world uphill; mở rộng cone dần, giữ giới hạn YAML |
| T5 | Tất cả category đã đạt | Consolidation với nhiều mức khó và seed, không ép mọi terrain lên d=1 đồng thời | Giữ phân phối theo từng terrain; kiểm tra flat tốc độ cao vẫn còn |

**Độ khó 0 không phải flat.** Theo YAML/source: gentle slope đã có gradient 0,04; rough đã có noise ±0,02 m; steep có gradient 0,12, ridge 0,05 m và platform danh nghĩa 0,06 m. Ở d=1, steep gradient 0,35, ridge 0,15 m, platform danh nghĩa 0,25 m và platform boost có random factor. Các thông số `obstacle_width`/`obstacle_spacing` trong YAML chưa được generator steep hiện tại truyền vào công thức kích thước/vị trí; không hứa thay chúng sẽ đổi geometry.

Dốc gentle theo công thức YAML tương ứng khoảng 2,29° / 4,29° / 6,28° / 8,25° / 10,20° ở d=0 / 0,25 / 0,5 / 0,75 / 1. Đây là góc của gradient nền, không phải góc tại mép platform/ridge.

Nếu bridge terrain cần thấp hơn mức gốc: tạo config/version geometry riêng và ghi rõ đã đổi; không gắn nhãn kết quả bridge là đã pass địa hình gốc. Đặc biệt steep có ridge tối thiểu hard-code trong generator, không thể chỉ đổi một `difficulty` để biến thành dốc trơn.

### 5.3. Retention để không quên đứng/đi flat

Phân phối khởi điểm đề xuất khi đã mở nhiều category: 60% terrain frontier, 20% flat và 20% chia các terrain cũ. Khi chỉ có flat + frontier, flat nhận toàn bộ 40% retention. Sampling tính ở reset; log thêm tỷ trọng **environment steps** thật vì episode dài/ngắn khác nhau.

Nếu kỹ năng cũ thất bại qua 3 vòng validation có dữ liệu mới: chuyển 75% tập trung kỹ năng/terrain lỗi, giữ 25% cho các kỹ năng đã mở. Sau 3 vòng phục hồi có dữ liệu mới thì trở lại phân phối bình thường. Không dùng lại cùng cửa sổ episode để đếm thành nhiều lần xác nhận độc lập.

Mỗi category cần difficulty riêng. Trainer mixed hiện áp một difficulty chung, nên không đáp ứng được việc frontier tăng khó nhưng anchor cũ giữ ở mức đã đạt. Có thể thực hiện từng block với atlas cố định chứa các lane `(category, difficulty, seed)` rồi dựng block mới khi chuyển curriculum; phải đo lại JIT và dùng snapshot/config rõ ràng. Hướng curriculum có kiểm định là một lựa chọn thiết kế; tài liệu học locomotion bằng curriculum không chứng minh budget hay khả năng hội tụ cho G1 trong repo này.[3]

### 5.4. Các giới hạn cần xử lý đúng

- `steep_slopes_obstacles` bắt buộc đi lên trong cone ±45° và yaw command zero theo code hiện tại. Không gửi zero/lùi/xuống vào case này rồi kết luận policy thất bại: constructor đang từ chối các fixed-command đó. Trong scope đầu, đứng/lùi/xuống được kiểm định trên flat và các terrain không hạn chế; dừng trên steep cần phiên bản environment riêng, không âm thầm bỏ uphill constraint.
- Gentle slope hiện chưa có world-uphill training như steep; phải bổ sung routing command thay vì chỉ xoay lệnh ở evaluator.
- Spawn phải không xuyên sàn dưới cả hai chân, không chỉ tại pelvis; kiểm tra collision native MuJoCo, heightfield/raycast, non-foot strikes và lane boundaries trước PPO.
- Địa hình hiện sinh lại cùng map theo seed trong config; đổi PRNG training seed không đồng nghĩa đổi terrain geometry. Cần nhiều geometry seeds/điểm xuất phát và validation map chưa train.
- Nếu bật feet-height/feet-clearance reward trước đây có scale 0, phải chuyển **tất cả term mới bật** sang độ cao local; override feet-phase hiện có chưa tự sửa các term khác.

### 5.5. Gate địa hình phải chứng minh đã đi qua thử thách

Mỗi `(terrain, difficulty, command, frame)` là một case riêng: 100 trial × 20 s cho survival/tracking/progress; giữ gate flat và các terrain cũ. Đề xuất ít nhất 90% joint-success, mean tracking error ≤ 0,20 m/s **và** progress ≥ 70% tích phân command; với tốc độ thấp vẫn dùng ngưỡng chặt theo tốc độ như flat để loại idle. Xác nhận qua 3 checkpoint validation liên tiếp trước promotion; không coi đây là 3 training seed độc lập.

**Survival không đồng nghĩa traversal.** Steep spawn gần x=8,5 m, platform bắt đầu khoảng x=14 m; ở 0,25 m/s, 20 s chỉ tương ứng 5 m lý tưởng và có thể chưa chạm platform. Cần một bài traversal riêng: spawn trước ridge/platform đã xác định, xác minh đường đi cắt thử thách, đặt finish line, và dùng horizon 40–60 s hoặc tính theo route length/speed. Report số ridge/platform thật đã vượt; không dùng `min_avg_distance=6.0` cứng cho mọi tốc độ hoặc cho standing.

Cho phép chỉ đạt độ khó trung gian: ghi chính xác frontier tốt nhất. Nếu nhiều checkpoint không cải thiện, dừng để xem termination/contact/rollout; không tự động đổ thêm budget hoặc tăng khó.

## 6. Kế hoạch triển khai trước khi train dài

| Ưu tiên | Thay đổi dự kiến — **chưa có sẵn** | Kiểm chứng bắt buộc |
|---|---|---|
| P0 | Tạo environment capability/config riêng; command sampler theo speed bin, atom zero, mode chuyển lệnh, frame rõ ràng | Sampling đúng bin; command trong obs khớp thời điểm; JIT/vmap chạy |
| P0 | Mode đứng không bị gait shaping kéo sang giậm chân | Reward tests + rollout đứng/stop–go |
| P0 | Evaluator mở rộng: signed progress, drift, settling/stopping time, joint success, cause of termination | Synthetic trajectories: đứng lì, đi ngược, quay vòng, early fall, timeout |
| P0 | Logging episode outcomes, reward terms và validation theo checkpoint | Có record sau episode thật; phân biệt callback throughput/loss với task performance |
| P0 | Giữ timeout bootstrap hiện có, test lại sau đổi env/wrapper | Timeout dùng final observation; fall không bootstrap; GAE không qua reset |
| P0 | Smoke optimizer + checkpoint round-trip trên GPU | Có update thật, reload đúng actions với cùng observation/PRNG |
| P1 | Terrain stage weights, difficulty/map seed theo lane, health checks | Locked terrain probability=0; anchor còn tồn tại; patience cần dữ liệu mới |
| P1 | Supervisor tuần tự, gate-driven, snapshot source và log lineage | Fail gate không dispatch tiếp; restart không nộp trùng; output không ghi đè |
| P1 | Render rollout đã ghi từ checkpoint | Video decode được, overlay target/measured cùng frame, dừng tại first termination |
| P2 | Robustness friction/push và M2–M4 theo PLAN-1 | So sánh cùng contract/reward/budget; không gọi capability checkpoint là reference chưa sửa |

Không thêm ví dụ CLI cho các flag curriculum chưa tồn tại. Có thể giới hạn category hiện tại bằng **bản sao YAML** có `terrain.stages` là subset, rồi dùng `--terrain mixed --terrain-config ...`; nhưng các category vẫn được chọn đều và dùng chung difficulty, chưa thay thế thiết kế retention ở trên.

## 7. Hardware, PPO và budget

### 7.1. Phần đã đo trong lần rà soát này

- Máy hiện tại có RTX 5060 Ti, driver báo 16.311 MiB, compute capability 12.0. Đây không phải A10G 24 GB của PLAN-1.
- Có Python environment `/home/nekoartisan/locomotion-g1/.venv-m1-locked/bin/python`: JAX 0.6.2, Brax 0.14.2, MuJoCo/MJX 4.0.1, Playground 0.2.0, pytest 8.4.2.
- Đã kiểm tra source `joystick.py` cài trong environment trùng byte với revision Playground pinned `124a73fa3303f75a62f8fe04d329b829ed0ebdfb`.
- Không có số đo throughput PPO mới cho curriculum đề xuất. Không suy ra số giờ train từ tên GPU hoặc benchmark tổng hợp.

### 7.2. Cấu hình PPO ban đầu

Giữ nền trainer: actor/critic 256×256, learning rate tối đa 3e-4 với ADAPTIVE_KL, desired KL 0,01, clip 0,2, entropy 0,005, gamma 0,97, lambda 0,95, unroll 20, 4 update epochs, normalize observations. Chỉ thay một nhóm biến mỗi experiment. Nếu fine-tune bị quên kỹ năng cũ, thử giảm learning-rate ceiling về 1e-4 trong nhánh mới; CLI hiện chưa expose tùy chọn này.

Pilot flat thử `num_envs=256`, rồi 512 nếu vừa VRAM. Pilot terrain thử 64, rồi 128 nếu phù hợp. Đây là điểm bắt đầu, không phải cấu hình tối ưu đã benchmark. Giữ `num_envs` chia hết cho `num_minibatches × devices`; chọn số env dựa trên throughput lẫn time-to-quality, không dựa trên VRAM đầy.

Với sm_120, dùng bộ cờ ổn định đã có trong workflow local trước khi benchmark JAX: `MUJOCO_GL=egl`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, cache JAX bền vững, `XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"`. Phải smoke thực tế trên GPU trước khi coi environment sẵn sàng cho PPO.

### 7.3. Ngân sách theo block, có dừng sớm theo gate

- Smoke: hai PPO updates nhỏ, save/load/inference. Không dùng để đánh giá gait.
- Pilot: khoảng 1.024.000 quyết định, ít nhất đủ vài khoảng log sau JIT để đo tốc độ. Không phải mốc hội tụ.
- Block capability đầu: 10.240.000 **quyết định mới**, checkpoint/eval định kỳ; có thể chọn 5.120.000 nếu pilot chỉ ra chi phí cao.
- Mỗi stage chỉ cấp tiếp một block sau khi xem gate và video. Sau khoảng 3 block không cải thiện task metrics, dừng chẩn đoán trước khi cấp thêm. Nếu đã pass, chuyển sớm, không tiêu hết cap.
- Mỗi lần warm-start ghi riêng steps kế thừa và steps mới; không gọi optimizer reset là uninterrupted resume.
- Với trainer hiện tại, budget phải chia hết cho `num_envs × unroll_length × checkpoints`. Ví dụ 512 env, unroll 20, 10 checkpoint → bội 102.400; 64 env → bội 12.800. Các số budget trên chia hết cho cả hai cấu hình.
- ETA chỉ tính sau pilot matching: `startup/JIT + remaining_steps / measured_sps + evaluation/export`. Dùng median các khoảng sau warm-up và đối chiếu Δsteps/Δelapsed. Re-pilot khi thay batch, simulator workload hoặc GPU.

Pilot một seed để tìm lỗi. Khi cấu hình freeze, nếu đủ compute thì lặp ít nhất 3 training seeds; dùng cùng protocol cuối và báo mean ± std. Nhiều trial từ một checkpoint không thay cho nhiều training seeds. Chưa chọn AWS/Kaggle thay người dùng và chưa cấp một campaign nhiều giờ.

## 8. Những lệnh hiện tại đã có — không phải curriculum hoàn chỉnh

`--help` đã được thực thi để xác nhận các flag dưới đây tồn tại. Ví dụ smoke local sau đây **chưa được chạy trong lần lập kế hoạch này**; nó vẫn dùng reward/command reference chứ chưa dùng curriculum đề xuất:

```bash
cd /home/nekoartisan/Downloads/Bipedal-Locomotion-main
P=/home/nekoartisan/locomotion-g1/.venv-m1-locked/bin/python
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/home/nekoartisan/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"

# Chọn output chưa tồn tại/rỗng. Trainer từ chối ghi đè thư mục có dữ liệu.
"$P" -u scripts/train_kaggle.py --smoke --require-gpu \
  --output-dir results/m1_reference_smoke_before_capability
```

Evaluation reference đã hỗ trợ `--eval-only --restore CHECKPOINT --eval-command 0 0 0` trên flat. Với slope mixed, có thể dùng `--eval-world --eval-category gentle_slopes --eval-command 0.3 0 0` để đo chiều world +X. Phải thay `CHECKPOINT` bằng checkpoint thực đã xác minh; đây không phải flag train command.

## 9. Artifacts và điều kiện bàn giao

Mỗi stage cần có:

- Source/config snapshot + hashes, dependency lock, GPU/backend, seed, command frame.
- Run config ghi parent checkpoint/digest, steps mới/kế thừa, terrain seed/difficulty/sampling weights.
- Checkpoint đầy đủ với normalization; reload/inference test.
- `metrics.jsonl`; evaluation JSON theo từng case, per-trial survival/progress/drift/error/termination cause.
- Video fixed-command và stop–go đã kiểm tra cả thời lượng; overlay target/actual, terrain/difficulty và first termination.
- Bảng flat retention và terrain frontier, phân biệt zero-shot với fine-tuned.

**Được gọi là hoàn thành mục tiêu capability:** cùng một checkpoint vượt đứng/đi chậm/đi nhanh/đa hướng/chuyển lệnh trên flat, và vượt traversal tại các mức khó công bố của terrain đã mở mà không mất kỹ năng cũ. Không yêu cầu một tốc độ tối đa giống nhau trên flat và chướng ngại. Không tuyên bố d=1 toàn bộ nếu evidence chỉ ở d thấp hơn.

### Kiểm tra thực tế trong lần lập kế hoạch

- CLI `scripts/train_kaggle.py --help`: thành công trong environment M1 đã có.
- Nhóm trainer/curriculum/geometry/history/uphill/scenario tests trên CPU: **18 passed**, 1 deprecation warning.
- Nhóm mixed terrain CLI/native collision/cone tests: **3 passed**, 1 test MJX reset bị chủ động deselect.
- Tổng: **21 test pass**; chưa chạy GPU optimizer smoke, chưa đo PPO throughput, chưa đánh giá checkpoint cho curriculum mới. Những test này không phải bằng chứng robot đã đi ổn.
- Đã chạy lại cả nhóm trong một lệnh: **21 passed, 1 deselected**, 1 deprecation warning; JUnit XML xác nhận 21 testcase, 0 failure/error. Test deselect là batch MJX reset trên terrain, không phải một test đã pass.

### Kiểm chứng sau khi bổ sung reward `humanlike`

- Regression + reward tests: **35 passed, 1 deselected**, 1 deprecation warning từ dependency. Test deselect vẫn là batch MJX reset cũ; không tính nó là pass.
- GPU flat smoke và mixed smoke: mỗi run thực hiện **2 PPO updates / 32 quyết định**, save checkpoint và load policy để inference; cả hai lệnh kết thúc thành công.
- Mixed smoke sinh report cho đúng **5/5 category**, mỗi category chỉ **2 trial × 8 quyết định**. Đã đọc lại đủ JSON và xác minh digest checkpoint; không dùng survival trong smoke để kết luận robot đi/leo tốt.
- Artifacts: `results/humanlike_validation_20261128/{flat_smoke,mixed_smoke}/`; manifest `results/humanlike_validation_20261128/validation.json` ghi tests, report và source hashes.
- Chưa chạy campaign hội tụ, chưa đo gait người bằng reference motion, chưa kiểm định chạy thật hoặc traversal dài.
- Review độc lập đã hoàn tất: không phát hiện lỗi logic hoặc bảo mật chặn bàn giao. Các giới hạn về speed curriculum, finite terrain probes, slip proxy và cấu hình restore đã được ghi rõ; không biến test pass thành tuyên bố gait thành công.

## Sources

[1] https://raw.githubusercontent.com/google-deepmind/mujoco_playground/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/g1/joystick.py
[2] https://arxiv.org/abs/1707.06347
[3] https://arxiv.org/abs/2109.11978
