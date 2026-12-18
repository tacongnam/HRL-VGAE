# Train
!python scripts/train.py --train-file data/testcase/cogent_uniform_normal.json --checkpoint checkpoints/cogent_uniform_normal.pt --csv logs/cogent_uniform_normal.csv --epochs 20
# Run
!python scripts/evaluate.py --ar-cost-only --checkpoint checkpoints/cogent_uniform_normal.pt --controller-mode adaptive --online-adaptation --window-size 50 --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/adaptive.json
# Pareto Scan
!python scripts/evaluate.py --pareto-scan --compute-hv --checkpoint checkpoints/cogent_uniform_normal.pt --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/pareto.json --hv-out results/eval/cogent_uniform_normal/hv.json
# Single scenario (replaced batch loop with sequential commands)
!python scripts/run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data/test/cogent/uniform/normal/episode_0000.json --checkpoint checkpoints/cogent_uniform_normal.pt
!python scripts/run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data/test/cogent/uniform/normal/episode_0001.json --checkpoint checkpoints/cogent_uniform_normal.pt
!python scripts/run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data/test/cogent/uniform/normal/episode_0002.json --checkpoint checkpoints/cogent_uniform_normal.pt
!python scripts/run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data/test/cogent/uniform/normal/episode_0003.json --checkpoint checkpoints/cogent_uniform_normal.pt
!python scripts/run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data/test/cogent/uniform/normal/episode_0004.json --checkpoint checkpoints/cogent_uniform_normal.pt
# Random HL - FIFO HL
!python scripts/evaluate.py --ar-cost-only --ablation FIFO-HL --checkpoint checkpoints/cogent_uniform_normal.pt --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/fifo_hl.json
!python scripts/evaluate.py --ar-cost-only --ablation Random-HL --checkpoint checkpoints/cogent_uniform_normal.pt --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/random_hl.json
# Ablation training and evaluation
!python scripts/train.py --ablation HRL-MLP --train-file data/testcase/cogent_uniform_normal.json --checkpoint checkpoints/HRL-MLP.pt --csv logs/cogent_uniform_normal/HRL-MLP/train.csv --epochs 20
!python scripts/evaluate.py --ar-cost-only --ablation HRL-MLP --checkpoint checkpoints/HRL-MLP.pt --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/HRL-MLP.json
!python scripts/train.py --ablation HRL-noGRU --train-file data/testcase/cogent_uniform_normal.json --checkpoint checkpoints/HRL-noGRU.pt --csv logs/cogent_uniform_normal/HRL-noGRU/train.csv --epochs 20
!python scripts/evaluate.py --ar-cost-only --ablation HRL-noGRU --checkpoint checkpoints/HRL-noGRU.pt --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/HRL-noGRU.json
!python scripts/train.py --ablation HRL-noPref --train-file data/testcase/cogent_uniform_normal.json --checkpoint checkpoints/HRL-noPref.pt --csv logs/cogent_uniform_normal/HRL-noPref/train.csv --epochs 20
!python scripts/evaluate.py --ar-cost-only --ablation HRL-noPref --checkpoint checkpoints/HRL-noPref.pt --episodes data/test/cogent/uniform/normal/episode_*.json --pareto-out results/eval/cogent_uniform_normal/HRL-noPref.json
!python scripts/run_experiments.py --mode single_scenario --study preference_ablation --topology COGENT --distribution Uniform --workload Normal --scenario-file data/test/cogent/uniform/normal/episode_0000.json --checkpoint checkpoints/cogent_uniform_normal.pt
!python scripts/plot_results.py --csv logs/cogent_uniform_normal.csv --out plots
!python scripts/plot_results.py --pareto-json results/eval/cogent_uniform_normal/pareto.json --hv-json results/eval/cogent_uniform_normal/hv.json --out plots