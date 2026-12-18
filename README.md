HRL-VGAE

Chạy mọi lệnh từ thư mục gốc repository (Bash, Python 3.10+).

1. Cài đặt môi trường

python -m venv .venv && source .venv/bin/activate
pip install torch torch_geometric numpy networkx matplotlib scipy


2. Chuẩn bị và kiểm tra dữ liệu

data/testcase/{topology}_{distribution}_{difficulty}.json: dùng cho huấn luyện.

data/test/{topology}/{distribution}/{difficulty}/episode_*.json: dùng cho evaluation.

ls data/testcase
find data/test -name 'episode_*.json' -exec dirname {} \; | sort | uniq -c


Lưu ý: run_experiments.py mặc định đọc data/testcase/. Muốn đánh giá trên data/test/ phải truyền --scenario-file.

3. Huấn luyện HRL-VGAE

Chế độ mặc định là --controller-mode adaptive (không bắt buộc --target-ar và --cost-budget). Các tham số mặc định: seed=42, device=auto, archive_size=200, log_dir=runs, --random-pref-prob 0.5.

python scripts/train.py --train-file data/testcase/cogent_uniform_normal.json --checkpoint checkpoints/cogent_uniform_normal.pt --csv logs/cogent_uniform_normal.csv --epochs 20


Nếu muốn huấn luyện với baseline theo ngưỡng (target_feedback), cần truyền tường minh --target-ar và --cost-budget:

python scripts/train.py \
  --train-file data/testcase/cogent_uniform_normal.json \
  --checkpoint checkpoints/cogent_uniform_normal_target.pt \
  --csv logs/cogent_uniform_normal_target.csv \
  --controller-mode target_feedback \
  --target-ar 0.85 \
  --cost-budget 200 \
  --epochs 20


Thêm --resume-train để huấn luyện tiếp từ checkpoint. Nếu có --val-file hoặc --val-dir, checkpoint tốt nhất sẽ tự động lưu tại <checkpoint>_best.pt.

4. Kiểm tra checkpoint

python -c "import torch; c=torch.load('checkpoints/cogent_uniform_normal.pt', map_location='cpu', weights_only=False); print(c['epoch'], c['ablation_mode'], c['arch_cfg'], c['w_accept'], c['w_cost'])"


5. Evaluation

Đánh giá AR và chi phí triển khai (mặc định giữ nguyên weight cuối từ checkpoint, seed=42, device=auto):

python scripts/evaluate.py --ar-cost-only --checkpoint checkpoints/cogent_uniform_normal.pt --episodes data/test/nsf/centers/easy/episode_*.json   --pareto-out results/eval/nsf_centers_easy.json


Bật adaptive online theo từng cửa sổ request (ưu tiên --controller-mode từ CLI hơn checkpoint):

python scripts/evaluate.py --ar-cost-only --checkpoint checkpoints/cogent_uniform_normal.pt --controller-mode adaptive --online-adaptation --window-size 50 --episodes data/test/nsf/centers/easy/episode_*.json --pareto-out results/eval/nsf_centers_easy_adaptive.json


Toàn bộ test set (--max-episodes 0 để không bị cắt còn 10 file):

python scripts/evaluate.py --ar-cost-only --checkpoint checkpoints/cogent_uniform_normal.pt --data-dir data/test --recursive --max-episodes 0   --pareto-out results/eval/all.json


Pareto scan và hypervolume:

python scripts/evaluate.py --pareto-scan --compute-hv --checkpoint checkpoints/cogent_uniform_normal.pt --episodes data/test/nsf/centers/easy/episode_*.json --pareto-out results/eval/pareto.json --hv-out results/eval/hv.json


6. Baseline comparison (Single scenario)

Luôn kiểm tra đường dẫn checkpoint: nếu sai, script vẫn chạy với mô hình chưa huấn luyện.

i=0
for f in data/test/nsf/centers/easy/episode_*.json; do
  python scripts/run_experiments.py \
    --mode single_scenario --study baseline_comparison \
    --topology NSF --distribution Centers --workload Easy \
    --scenario-file "$f" --scenario-id $i \
    --checkpoint checkpoints/cogent_uniform_normal.pt
  i=$((i+1))
done


Random-HL và FIFO-HL ở study này dùng low-level chưa huấn luyện. Để giữ low-level đã huấn luyện, dùng:

python scripts/evaluate.py --ar-cost-only --ablation FIFO-HL --checkpoint checkpoints/cogent_uniform_normal.pt --episodes data/test/nsf/centers/easy/episode_*.json --pareto-out results/eval/fifo_hl.json


7. Architecture ablation

Chạy từng biến thể bằng tiến trình riêng:

for a in HRL-MLP HRL-noGRU HRL-noPref; do
  python scripts/train.py --ablation $a \
    --train-file data/testcase/nsf_centers_easy.json \
    --checkpoint checkpoints/$a.pt \
    --csv logs/$a/train.csv \
    --epochs 20
  python scripts/evaluate.py --ar-cost-only --ablation $a \
    --checkpoint checkpoints/$a.pt \
    --episodes data/test/nsf/centers/easy/episode_*.json \
    --pareto-out results/eval/$a.json
done


FIFO-HL, Random-HL, Greedy-LL: dùng lệnh evaluate.py với checkpoints/cogent_uniform_normal.pt.

8. Preference ablation (Single scenario)

Với --controller-mode adaptive (mặc định), không cần truyền --target-ar và --cost-budget:

python scripts/run_experiments.py \
  --mode single_scenario --study preference_ablation \
  --topology NSF --distribution Centers --workload Easy \
  --scenario-file data/test/nsf/centers/easy/episode_0000.json \
  --checkpoint checkpoints/cogent_uniform_normal.pt


Nếu muốn so sánh thêm biến thể Target-Feedback, truyền --controller-mode target_feedback --target-ar 0.85 --cost-budget 200:

python scripts/run_experiments.py \
  --mode single_scenario --study preference_ablation \
  --topology NSF --distribution Centers --workload Easy \
  --scenario-file data/test/nsf/centers/easy/episode_0000.json \
  --checkpoint checkpoints/cogent_uniform_normal.pt \
  --controller-mode target_feedback \
  --target-ar 0.85 --cost-budget 200


Fixed-Validation cần --val-file (không lấy từ test set); nếu thiếu, trọng số là 0.5.

9. Full 36 scenarios

Script đọc cố định data/testcase/ (3 Topologies × 4 Server Distributions × 3 Workload Levels):

python scripts/run_experiments.py \
  --mode full_36_scenarios \
  --checkpoint checkpoints/cogent_uniform_normal.pt \
  --online-adaptation --window-size 50


Mỗi scenario một checkpoint: thêm --checkpoint-template 'checkpoints/{scenario}.pt'.

10. Xem kết quả

Nguồn

Output

Training

logs/<name>.csv, logs/weight_history.csv, checkpoints/

Evaluation

results/eval/*.json (theo --pareto-out và --hv-out)

Single scenario

results/single_scenario/<study>/<scenario>/: metrics.csv, run_config.json, weight_history.csv (nếu có)

36 scenarios

results/full_evaluation/36_scenarios/summary_36_scenarios.csv và thư mục từng scenario

python scripts/plot_results.py --csv logs/cogent_uniform_normal.csv --out plots
python scripts/plot_results.py --pareto-json results/eval/pareto.json --hv-json results/eval/hv.json --out plots
