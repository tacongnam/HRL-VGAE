# HRL-VGAE: Hierarchical Deep Reinforcement Learning with Variational Graph Auto-Encoding for Online VNF Placement

Hệ thống điều phối Service Function Chain (SFC) trực tuyến trong mạng lõi 5G NFV kết hợp:
- **MN-VGAE**: Mã hóa đồ thị mạng vật lý (GCN + Residual Skip + tùy chọn GRU temporal).
- **Hierarchical RL (HRL)**: Tầng cao (`HLAgent`) chọn yêu cầu SFC; tầng thấp (`LLAgent`) đặt tuần tự từng VNF.
- **Congestion-aware Dijkstra & Transactional Resource Management**: Định tuyến có xét nghẽn và cơ chế Commit/Rollback.
- **Multi-Objective Evaluation**: Đánh giá biên Pareto với Hypervolume (HV), IGD+, Additive Epsilon ($I_{\epsilon+}$), R2, và Empirical Attainment Function (EAF).

---

## 1. Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Huấn luyện (`train.py` & `pretrain_vgae.py`)

### 2.1. Tiền huấn luyện VGAE (tùy chọn)
```bash
python scripts/pretrain_vgae.py --epochs 100 --device auto
```

### 2.2. Huấn luyện HRL-VGAE trên một kịch bản
```bash
python scripts/train.py \
  --train-file data/testcase/nsf_centers_easy.json \
  --checkpoint checkpoints/nsf_centers_easy_HRL-VGAE.pt \
  --csv logs/nsf_centers_easy_HRL-VGAE.csv \
  --epochs 20 \
  --passes-per-file 1 \
  --warmup-epochs 4 \
  --ablation HRL-VGAE \
  --seed 42 \
  --device auto
```

Các chế độ `--ablation` hỗ trợ:
- `HRL-VGAE` (mặc định)
- `HRL-noVGAE`
- `DefaultBaseline` (Greedy)
- `Random-Fit` (Random-HL)
- `GreedyFIFO` (FIFO-HL)
- `GreedyLowLevel` (Greedy-LL)

---

## 3. Đánh giá / Test (`evaluate.py`)

### 3.1. Đánh giá Acceptance Ratio & Deployment Cost
```bash
python scripts/evaluate.py eval \
  --checkpoint checkpoints/nsf_centers_easy_HRL-VGAE.pt \
  --episode data/testcase/nsf_centers_easy.json \
  --ablation HRL-VGAE \
  --device auto
```

### 3.2. Quét biên Pareto & Tính các chỉ số đa mục tiêu (HV, R2, IGD+)
```bash
python scripts/evaluate.py scan \
  --checkpoint checkpoints/nsf_centers_easy_HRL-VGAE.pt \
  --episode data/testcase/nsf_centers_easy.json \
  --out results/pareto_scan.json \
  --device auto

python scripts/evaluate.py hv \
  --scan-json results/pareto_scan.json \
  --out results/hv_summary.json
```

---

## 4. Chạy thực nghiệm tổng hợp (`kaggle.py`)

`kaggle.py` tự động chuẩn bị tập test dùng chung, huấn luyện, đánh giá và tổng hợp bảng kết quả cho các tổ hợp `Topology × Distribution × Difficulty × Ablation`.

### 4.1. Chạy toàn bộ thực nghiệm mặc định
```bash
python kaggle.py --epochs 20 --device auto
```

### 4.2. Chạy lọc theo Topology, Distribution, Difficulty hoặc Ablation
```bash
python kaggle.py \
  --topology nsf conus \
  --distribution centers uniform \
  --difficulty easy normal \
  --ablation HRL-VGAE DefaultBaseline GreedyLowLevel \
  --epochs 20 \
  --compute-cross-mo \
  --device auto
```

### 4.3. Chỉ đánh giá lại từ checkpoint có sẵn (`--eval-only`) hoặc ép train lại (`--force-train`)
```bash
python kaggle.py --eval-only --compute-cross-mo --device auto
python kaggle.py --force-train --epochs 20 --device auto
```

---

## 5. Thực nghiệm đánh giá hiệu quả huấn luyện (`scripts/run_training_effectiveness.py`)

Script `scripts/run_training_effectiveness.py` cung cấp các thực nghiệm cô lập đóng góp của quá trình huấn luyện:

- **EXP-1**: So sánh `untrained`, `partial`, `trained_full`, `frozen_vgae`, `frozen_rl`.
- **EXP-2**: Theo dõi hội tụ qua từng epoch (loss, AR, cost, thời gian).
- **EXP-3**: Độ nhạy ngân sách huấn luyện (`--budgets 0 5 10 20 40 60`).
- **EXP-5**: Độ ổn định đa hạt giống (`--seeds 42 43 44 45 46`) với Mean, Std, Median, IQR, 95% Bootstrap CI.
- **EXP-6**: Chi phí huấn luyện so với hiệu năng (thời gian, bộ nhớ đỉnh, độ trễ suy luận).

### Lệnh chạy từng thực nghiệm
```bash
PYTHONPATH=. python scripts/run_training_effectiveness.py --exp exp1 --nodes 20 --horizon 40 --epochs 20
PYTHONPATH=. python scripts/run_training_effectiveness.py --exp exp2 --nodes 20 --horizon 40 --epochs 20
PYTHONPATH=. python scripts/run_training_effectiveness.py --exp exp3 --budgets 0 5 10 20 40 60
PYTHONPATH=. python scripts/run_training_effectiveness.py --exp exp5 --seeds 42 43 44 45 46 --epochs 20
PYTHONPATH=. python scripts/run_training_effectiveness.py --exp exp6 --epochs 20
```

### Chạy toàn bộ EXP-1 → EXP-6
```bash
PYTHONPATH=. python scripts/run_training_effectiveness.py --exp all --nodes 20 --horizon 40 --epochs 20
```

---

## 6. Tài liệu kiểm toán & tối ưu hóa
- [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md): Đối chiếu mô hình toán học, kiến trúc, chỉ số đa mục tiêu và kết quả kiểm thử.
- [TRAINING_PIPELINE_AUDIT.md](TRAINING_PIPELINE_AUDIT.md): Phân tích lỗi `inference_mode`/Autograd, tối ưu hiệu năng (tăng tốc ~3.28x) và thiết kế thực nghiệm.
