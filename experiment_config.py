import json
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"


def load_experiment_config(path: Optional[str | Path] = None) -> dict:
    config_path = Path(path) if path else CONFIG_PATH
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be an object: {config_path}")
    return data


def normalize_choice(value: str, choices: tuple[str, ...]) -> str:
    return next((choice for choice in choices if choice.lower() == value.lower()), "")


def normalize_scenario(topology: str, distribution: str, difficulty: str) -> tuple[str, str, str]:
    topologies = ("NSF", "CONUS", "COGENT")
    distributions = ("Uniform", "Rural", "Urban", "Centers")
    difficulties = ("Easy", "Normal", "Hard")
    values = (
        normalize_choice(topology, topologies),
        normalize_choice(distribution, distributions),
        normalize_choice(difficulty, difficulties),
    )
    invalid = [v for v in values if not v]
    if invalid:
        raise ValueError(
            f"Invalid scenario (topology={topology}, distribution={distribution}, "
            f"difficulty={difficulty}). Available topologies={topologies}, "
            f"distributions={distributions}, difficulties={difficulties}"
        )
    return values


def resolve_scenario(config: dict, topology: Optional[str] = None,
                     distribution: Optional[str] = None,
                     difficulty: Optional[str] = None) -> tuple[str, str, str]:
    defaults = config["experiment"]
    return normalize_scenario(
        topology or defaults["topology"],
        distribution or defaults["distribution"],
        difficulty or defaults["difficulty"],
    )


def resolve_episode_paths(config: dict, topology: str, distribution: str,
                          difficulty: str, max_episodes: Optional[int] = None) -> list[str]:
    test_dir = (ROOT / config["paths"]["test_episode_dir"]).resolve()
    scenario_dir = test_dir / topology.lower() / distribution.lower() / difficulty.lower()
    if not scenario_dir.is_dir():
        raise FileNotFoundError(f"No test episode directory found: {scenario_dir}")
    paths = sorted(str(p) for p in scenario_dir.glob("episode_*.json"))
    if not paths:
        raise FileNotFoundError(f"No episode_*.json files found in {scenario_dir}")
    if max_episodes is not None and max_episodes > 0:
        paths = paths[:max_episodes]
    return paths


def resolve_checkpoint(config: dict, topology: str, distribution: str,
                       difficulty: str, ablation: str) -> str:
    checkpoint_dir = (ROOT / config["paths"]["checkpoint_dir"]).resolve()
    scenario = f"{topology.lower()}_{distribution.lower()}_{difficulty.lower()}"
    candidates = [
        checkpoint_dir / ablation / f"{scenario}.pt",
        checkpoint_dir / f"{scenario}.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"No checkpoint found for scenario={scenario}, ablation={ablation}. "
        f"Tried: {', '.join(str(p) for p in candidates)}"
    )


def resolve_checkpoint_output(config: dict, topology: str, distribution: str,
                             difficulty: str, ablation: str) -> str:
    checkpoint_dir = (ROOT / config["paths"]["checkpoint_dir"]).resolve()
    scenario = f"{topology.lower()}_{distribution.lower()}_{difficulty.lower()}"
    return str(checkpoint_dir / ablation / f"{scenario}.pt")


def resolve_output_path(config: dict, topology: str, distribution: str,
                        difficulty: str, ablation: str) -> str:
    results_dir = (ROOT / config["paths"]["results_dir"]).resolve()
    ablation_name = ablation.lower().replace("-", "_")
    scenario = f"{topology.lower()}_{distribution.lower()}_{difficulty.lower()}"
    return str(results_dir / f"{scenario}_{ablation_name}.json")
