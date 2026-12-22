# HRL-VGAE: điều phối SFC đa mục tiêu trong mạng NFV

## Bài toán và kiến trúc

Các yêu cầu SFC đến theo thời gian trên một mạng vật lý. Mỗi yêu cầu có nguồn, đích, băng thông, chuỗi VNF (CPU/RAM/HDD) và deadline. Hệ thống chọn yêu cầu cần xử lý, đặt từng VNF lên server, định tuyến giữa các VNF và tới đích. Hai tiêu chí là tỷ lệ chấp nhận (AR) và chi phí triển khai.

| Thành phần | Vai trò |
|---|---|
| MNVGAE | Mã hóa đồ thị thành embedding node `z_nodes` và embedding toàn cục `z_global` |
| High-level (HL) | DQN chấm điểm từng SFC trong hàng đợi, đầu ra Q 2 chiều |
| Low-level (LL) | DQN chấm điểm từng server cho VNF hiện tại, đầu ra Q 2 chiều |
| Dijkstra | Tìm đường theo delay và mức nghẽn |
| Chebyshev + bộ điều khiển trọng số | Gộp Q 2 chiều theo trọng số `(w_acc, w_cost)` |

## Môi trường và cài đặt

Python 3.10 trở lên, Bash. Chạy mọi lệnh từ thư mục gốc repository.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torch_geometric numpy networkx matplotlib scipy
```

`scipy` dùng cho kiểm định thống kê (code có phương án dự phòng nếu thiếu). Phiên bản thư viện chưa được cố định.

## Dữ liệu

- Huấn luyện: `data/testcase/{topology}_{distribution}_{difficulty}.json`
- Đánh giá: `data/test/{topology}/{distribution}/{difficulty}/episode_*.json`

Mỗi file gồm `V` (node), `E` (link), `F` (loại VNF), `R` (request). Khi nạp: `arrival = floor(T)`, `deadline = arrival + ceil(d_max)`.

Code dùng ID node trực tiếp làm chỉ số mảng, nên ID phải liên tục từ 0.

## Trình tự chạy

### 1. (Tùy chọn) Pretrain VGAE

```bash
python scripts/pretrain_vgae.py --episode data/testcase/cogent_uniform_normal.json \
  --epochs 100 --out checkpoints/pretrained_vgae.pt
```

Để dùng, thêm `--pretrained-vgae checkpoints/pretrained_vgae.pt` khi train. Khi đó các lớp tĩnh của VGAE bị đóng băng. Với cấu hình mặc định (không temporal), VGAE không được cập nhật tiếp.

### 2. Huấn luyện

```bash
python scripts/train.py --train-file data/testcase/cogent_uniform_normal.json \
  --checkpoint checkpoints/cogent_uniform_normal.pt \
  --csv logs/cogent_uniform_normal.csv --epochs 20 --pretrained-vgae checkpoints/pretrained_vgae.pt
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--train-dir DIR` | Train trên mọi `episode_*.json` trong thư mục (khi không có `--train-file`) |
| `--val-file` / `--val-dir` | Validation, lưu thêm `<checkpoint>_best.pt` |
| `--resume-train` | Tiếp tục từ `--checkpoint`; `--epochs` là tổng số epoch |
| `--checkpoint-interval N` | Lưu checkpoint chính sau mỗi N episode hoàn tất (mặc định 5); luôn lưu episode cuối |
| `--save-replay-buffer` | Lưu cả replay buffer, cần đặt ở lần chạy trước khi resume |
| `--temporal` | Bật temporal cell (mặc định tắt) |
| `--controller-mode` | `adaptive` (mặc định), `ar_only`, `fixed`, `random_continuous`, `operational_feedback` |

Log train chỉ xuất hiện khi một episode hoàn tất; log đánh giá chỉ xuất hiện khi một file hoàn tất. Các log có timestamp và gồm thời lượng xử lý; train cũng ghi thời gian tích lũy. Các giai đoạn lớn chỉ ghi START/COMPLETE, không có heartbeat hoặc tiến độ theo thời gian.

Chế độ `operational_feedback` bắt buộc có ngưỡng:

```bash
python scripts/train.py --train-file data/testcase/cogent_uniform_normal.json \
  --checkpoint checkpoints/cogent_uniform_normal_target.pt \
  --csv logs/cogent_uniform_normal_target.csv --epochs 20 \
  --controller-mode operational_feedback --target-ar 0.85 --cost-budget 200
```

`target_feedback` xuất hiện trong CLI nhưng bộ điều khiển không chấp nhận và sẽ báo lỗi.

### 3. Đánh giá AR và chi phí

```bash
python scripts/evaluate.py --ar-cost-only \
  --checkpoint checkpoints/cogent_uniform_normal.pt \
  --episodes data/test/cogent/uniform/normal/episode_*.json \
  --pareto-out results/eval/cogent_uniform_normal/eval.json
```

Thêm `--controller-mode adaptive --online-adaptation --window-size 50` để cập nhật trọng số theo cửa sổ request.

Đánh giá toàn bộ test set:

```bash
python scripts/evaluate.py --ar-cost-only --checkpoint checkpoints/cogent_uniform_normal.pt \
  --data-dir data/test --recursive --max-episodes 0 --pareto-out results/eval/all.json
```

Thay thế HL bằng heuristic, giữ LL đã huấn luyện:
  
```bash
python scripts/evaluate.py --ar-cost-only --ablation FIFO-HL \
  --checkpoint checkpoints/cogent_uniform_normal.pt \
  --episodes data/test/cogent/uniform/normal/episode_*.json \
  --pareto-out results/eval/cogent_uniform_normal/fifo_hl.json
```

(Đổi `FIFO-HL` thành `Random-HL` hoặc `Greedy-LL` cho các biến thể tương ứng.)

### 4. Quét Pareto và hypervolume

```bash
python scripts/evaluate.py --pareto-scan --compute-hv \
  --checkpoint checkpoints/cogent_uniform_normal.pt \
  --episodes data/test/cogent/uniform/normal/episode_0000.json \
  --pareto-out results/eval/pareto.json --hv-out results/eval/hv.json
```

Mặc định quét 11 trọng số (`--pareto-points`). Nên quét từng episode vì HV gộp mọi điểm trong file vào một front. Báo cáo ghi trạng thái và số điểm dự kiến/thực tế; các tổng hợp HV/front chỉ dùng scan hoàn chỉnh đã xác minh, còn scan legacy thiếu số điểm dự kiến được đánh dấu unverified và loại khỏi tổng hợp. Khi so sánh các phương pháp, đặt cùng `--c-min`, `--c-max`.

### 5. Ablation kiến trúc (train riêng từng biến thể)

```bash
for a in HRL-MLP HRL-noPref HRL-noVGAE; do
  python scripts/train.py --ablation $a --train-file data/testcase/cogent_uniform_normal.json \
    --checkpoint checkpoints/$a.pt --csv logs/$a/train.csv --epochs 20
  python scripts/evaluate.py --ar-cost-only --ablation $a --checkpoint checkpoints/$a.pt \
    --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/$a.json
done
```

`HRL-noGRU` trùng với `HRL-VGAE` ở cấu hình mặc định. Muốn so sánh GRU, mô hình đầy đủ phải train và đánh giá với `--temporal`.

### 6. So sánh nhiều phương pháp trên một scenario

```bash
python scripts/run_experiments.py --mode single_scenario --study preference_ablation \
  --topology COGENT --distribution Uniform --workload Normal \
  --scenario-file data/test/cogent/uniform/normal/episode_0000.json \
  --checkpoint checkpoints/cogent_uniform_normal.pt
```

`--study` còn có `baseline_comparison` và `architecture_ablation`. Hai study này hiện cho kết quả không so sánh công bằng (một số biến thể chạy mạng chưa huấn luyện, hoặc bị đổi encoder). Script cũng không báo lỗi khi đường dẫn checkpoint sai.

Toàn bộ 36 scenario (đọc từ `data/testcase/`, là thư mục dùng để train):

```bash
python scripts/run_experiments.py --mode full_36_scenarios \
  --checkpoint-template 'checkpoints/{scenario}.pt' --online-adaptation
```

### 7. Vẽ biểu đồ

```bash
python scripts/plot_results.py --csv logs/cogent_uniform_normal.csv --out plots
python scripts/plot_results.py --pareto-json results/eval/pareto.json \
  --hv-json results/eval/hv.json --out plots
```

### Kiểm thử

```bash
python tests/test_preference_and_pipeline.py
```

## Luồng thuật toán

1. **Reset.** Sao chép topology, khởi tạo timeline tài nguyên, đưa request có `arrival <= 0` vào hàng đợi.
2. **Quan sát.** Mỗi node có 8 đặc trưng: CPU đã dùng, CPU trống, tổng CPU, có phải server, mức dùng băng thông trung bình, bậc node, delay xử lý, giá CPU. VGAE tạo `z_nodes`, `z_global`.
3. **HL chọn SFC.** Đầu vào: `z_global`, embedding nguồn và đích, 6 đại lượng (băng thông, độ dài chuỗi, thời gian còn lại, độ khẩn, tổng CPU, khoảng cách hop), trọng số ưu tiên. Dùng epsilon-greedy khi train.
4. **LL đặt từng VNF.** Lọc server đủ CPU/RAM/HDD tại thời điểm hiện tại, chấm Q và chọn. Khi khám phá, ưu tiên server trong 3 hop.
5. **Định tuyến.** Loại link thiếu băng thông, trọng số cạnh `delay + lambda * (omega^rho - 1)`, `rho` là mức dùng link.
6. **Giữ chỗ tài nguyên.** CPU/RAM/HDD và băng thông được giữ trong `[cur_t, serve_end)`, với `serve_end = cur_t + delay đường + proc_delay + delay VNF`.
7. **Tới đích và admission.** Định tuyến đoạn cuối. Từ chối nếu thiếu server, thiếu đường, hoặc `env.t + tổng delay > deadline`, rồi rollback. Ngược lại commit.
8. **Thời gian.** Khi hàng đợi rỗng, môi trường tiến tới sự kiện kế tiếp hoặc bước nguyên kế tiếp. Tài nguyên tự trống khi hết khoảng giữ chỗ. Request quá hạn tính là bị từ chối.

### Reward và mục tiêu

Chi phí triển khai của một SFC: giá CPU/RAM/HDD nhân lượng yêu cầu, cộng `bw * số_hop`, cộng `0.5 * số_hop`.

Khi chấp nhận:

- `r_quality = clip(1 - (1.0*path_cost/hop_tb + 0.5*delay/dl_budget + 0.5*min(1, 2*load_std)) / 2, 0, 1)`; mỗi thành phần được chặn tại 1.
- HL: `r_acc = (norm_revenue + 2*urgency + r_quality_tb) / 4`
- HL: `r_cost = 1 - deploy_cost / max_cost`
- LL, mỗi VNF: `[r_quality, r_cost]`

Khi từ chối: HL nhận `[-1, -1]`, LL nhận `[-1, -1]` chia đều cho các bước đã thực hiện.

Chọn hành động: `score = -(max_i d_i + rho * sum_i d_i)`, với `d_i = w_i * (z*_i - q_i) / (z*_i - z_nadir_i)`.

## Huấn luyện, checkpoint và đánh giá

**Huấn luyện**

- Số episode = `epochs × số file × passes-per-file`.
- 2 epoch đầu là warmup (epsilon = 1). Sau đó epsilon giảm theo hàm mũ, chạm 0.05 sau 75% số episode còn lại.
- HL và LL cập nhật sau mỗi 4 SFC được xử lý, MSE trên Q 2 chiều, clip gradient 10, sao chép target mỗi 50 bước train.
- VGAE cập nhật sau mỗi 20 SFC được chấp nhận, loss = tái tạo cạnh (negative sampling) + KL. Embedding DQN được detach; replay lưu tham chiếu quan sát thô và tái mã hóa bằng encoder hiện tại khi lấy mẫu.
- Ở chế độ `adaptive`, mỗi episode có xác suất 0.5 dùng trọng số ngẫu nhiên. Các episode còn lại cập nhật bộ điều khiển sau khi kết thúc.

**Checkpoint.** Checkpoint chính được ghi nguyên tử sau mỗi 5 episode hoàn tất (có thể đổi bằng `--checkpoint-interval`) và luôn ở episode cuối; episode chưa hoàn thành không làm checkpoint mới. Nội dung checkpoint vẫn gồm trọng số VGAE, HL, LL, target, optimizer, epsilon, trạng thái scalarizer, trạng thái RNG, cấu hình tương thích và manifest train/validation cùng test root. Checkpoint cũ thiếu metadata bị từ chối mặc định; chỉ dùng với `--allow-legacy-checkpoint` khi chấp nhận không xác minh được split/tương thích. Bản `_best` chọn theo AR validation, hòa thì theo chi phí thấp hơn; nếu có cải thiện giữa các chu kỳ, bản tốt nhất được ghi ở chu kỳ checkpoint kế tiếp.

**Đánh giá.** Mạng bị đóng băng, epsilon = 0, không có optimizer. Lưu ý ở phiên bản hiện tại:

- `evaluate.py` không khôi phục trọng số ưu tiên và `utopia/nadir` từ checkpoint; trọng số khởi đầu là `(0.5, 0.5)`.
- `utopia/nadir` vẫn thay đổi trong lúc đánh giá, nên thứ tự episode có thể ảnh hưởng kết quả.
- Chế độ `adaptive` chỉ đổi trọng số từ cửa sổ thứ 10 (500 request với cửa sổ 50).

## Tham số quan trọng (`config.py`)

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `vgae.d_hidden / d_latent` | 64 / 32 | Kích thước ẩn và embedding |
| `vgae.lr / train_every_steps` | 1e-3 / 20 | Learning rate, chu kỳ cập nhật VGAE |
| `vgae.temporal` | False | Bật temporal cell |
| `qnet.lr / gamma` | 5e-4 / 0.95 | Learning rate, hệ số chiết khấu |
| `qnet.batch_size` | 64 | Kích thước batch |
| `qnet.hl_buffer_size / ll_buffer_size` | 15000 / 72000 | Dung lượng replay |
| `qnet.target_update_freq` | 50 | Chu kỳ sao chép target |
| `qnet.eps_start / eps_end` | 1.0 / 0.05 | Exploration (`eps_decay` không được `train.py` dùng) |
| `train.train_interval_sfc` | 4 | Chu kỳ train DQN |
| `train.k_hop_explore` | 3 | Phạm vi khám phá của LL |
| `train.random_pref_prob` | 0.5 | Xác suất dùng trọng số ngẫu nhiên |
| `pareto.chebyshev_rho` | 0.05 | Hệ số augment |
| `pareto.w_min / w_max` | 0.05 / 0.95 | Biên trọng số |
| `pareto.adaptive_window_n / warmup` | 10 / 2 | Lịch sử tối thiểu và warmup của bộ điều khiển |
| `pareto.eta / kappa / ema_alpha` | 0.5 / 0.05 / 0.3 | Bước, độ suy giảm, hệ số EMA |
| `reward.alpha / beta / gamma_load` | 1.0 / 0.5 / 0.5 | Trọng số phạt chất lượng |
| `reward.theta / lambda_L` | 2.0 / 1.0 | Trọng số urgency và chất lượng |
| `reward.omega_bw / lambda_penalty` | 100 / 1.0 | Phạt nghẽn khi định tuyến |