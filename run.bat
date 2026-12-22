@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=%CD%\.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python was not found on PATH and .venv\Scripts\python.exe is missing.
        popd
        exit /b 1
    )
    set "PYTHON=python"
)

set "EPISODES="
for %%F in ("data\test\cogent\uniform\normal\episode_*.json") do if exist "%%~fF" call :AppendEpisode "%%~fF"
if not defined EPISODES (
    echo No matching evaluation episodes were found.
    popd
    exit /b 1
)

rem Train
"%PYTHON%" scripts\train.py --train-file data\testcase\cogent_uniform_normal.json --checkpoint checkpoints\cogent_uniform_normal.pt --csv logs\cogent_uniform_normal.csv --epochs 20
rem Run
"%PYTHON%" scripts\evaluate.py --ar-cost-only --checkpoint checkpoints\cogent_uniform_normal.pt --controller-mode adaptive --online-adaptation --window-size 50 --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\adaptive.json
rem Pareto Scan
"%PYTHON%" scripts\evaluate.py --pareto-scan --compute-hv --checkpoint checkpoints\cogent_uniform_normal.pt --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\pareto.json --hv-out results\eval\cogent_uniform_normal\hv.json
rem Single scenario (replaced batch loop with sequential commands)
"%PYTHON%" scripts\run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data\test\cogent\uniform\normal\episode_0000.json --checkpoint checkpoints\cogent_uniform_normal.pt
"%PYTHON%" scripts\run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data\test\cogent\uniform\normal\episode_0001.json --checkpoint checkpoints\cogent_uniform_normal.pt
"%PYTHON%" scripts\run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data\test\cogent\uniform\normal\episode_0002.json --checkpoint checkpoints\cogent_uniform_normal.pt
"%PYTHON%" scripts\run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data\test\cogent\uniform\normal\episode_0003.json --checkpoint checkpoints\cogent_uniform_normal.pt
"%PYTHON%" scripts\run_experiments.py --mode single_scenario --study baseline_comparison --topology COGENT --distribution Uniform --workload Normal --scenario-file data\test\cogent\uniform\normal\episode_0004.json --checkpoint checkpoints\cogent_uniform_normal.pt
rem Random HL - FIFO HL
"%PYTHON%" scripts\evaluate.py --ar-cost-only --ablation FIFO-HL --checkpoint checkpoints\cogent_uniform_normal.pt --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\fifo_hl.json
"%PYTHON%" scripts\evaluate.py --ar-cost-only --ablation Random-HL --checkpoint checkpoints\cogent_uniform_normal.pt --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\random_hl.json
rem Ablation training and evaluation
"%PYTHON%" scripts\train.py --ablation HRL-MLP --train-file data\testcase\cogent_uniform_normal.json --checkpoint checkpoints\HRL-MLP.pt --csv logs\cogent_uniform_normal\HRL-MLP\train.csv --epochs 20
"%PYTHON%" scripts\evaluate.py --ar-cost-only --ablation HRL-MLP --checkpoint checkpoints\HRL-MLP.pt --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\HRL-MLP.json
"%PYTHON%" scripts\train.py --ablation HRL-noGRU --train-file data\testcase\cogent_uniform_normal.json --checkpoint checkpoints\HRL-noGRU.pt --csv logs\cogent_uniform_normal\HRL-noGRU\train.csv --epochs 20
"%PYTHON%" scripts\evaluate.py --ar-cost-only --ablation HRL-noGRU --checkpoint checkpoints\HRL-noGRU.pt --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\HRL-noGRU.json
"%PYTHON%" scripts\train.py --ablation HRL-noPref --train-file data\testcase\cogent_uniform_normal.json --checkpoint checkpoints\HRL-noPref.pt --csv logs\cogent_uniform_normal\HRL-noPref\train.csv --epochs 20
"%PYTHON%" scripts\evaluate.py --ar-cost-only --ablation HRL-noPref --checkpoint checkpoints\HRL-noPref.pt --episodes %EPISODES% --pareto-out results\eval\cogent_uniform_normal\HRL-noPref.json
"%PYTHON%" scripts\run_experiments.py --mode single_scenario --study preference_ablation --topology COGENT --distribution Uniform --workload Normal --scenario-file data\test\cogent\uniform\normal\episode_0000.json --checkpoint checkpoints\cogent_uniform_normal.pt
"%PYTHON%" scripts\plot_results.py --csv logs\cogent_uniform_normal.csv --out plots
"%PYTHON%" scripts\plot_results.py --pareto-json results\eval\cogent_uniform_normal\pareto.json --hv-json results\eval\cogent_uniform_normal\hv.json --out plots

popd
exit /b

:AppendEpisode
set "EPISODES=%EPISODES% "%~1""
exit /b
