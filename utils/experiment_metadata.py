import hashlib
from dataclasses import asdict
from pathlib import Path


def _episode_identity(path: str | Path) -> str:
    resolved = Path(path).resolve()
    scenario_parts = resolved.parent.parts[-3:]
    scenario = "/".join(scenario_parts) if scenario_parts else resolved.parent.name
    return f"{scenario}/{resolved.name}"


def _file_digest(path: str | Path) -> str | None:
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode_manifest(paths: list[str], *, include_digest: bool = True) -> list[dict]:
    return [
        {
            "path": str(Path(path).resolve()),
            "episode_id": _episode_identity(path),
            "sha256": _file_digest(path) if include_digest else None,
        }
        for path in sorted(paths)
    ]


def _manifest_overlap(left: list[dict], right: list[dict]) -> list[str]:
    left_paths = {item["path"] for item in left}
    right_paths = {item["path"] for item in right}
    left_ids = {item["episode_id"] for item in left}
    right_ids = {item["episode_id"] for item in right}
    left_hashes = {item["sha256"] for item in left if item.get("sha256")}
    right_hashes = {item["sha256"] for item in right if item.get("sha256")}
    return sorted(
        left_paths & right_paths
        | left_ids & right_ids
        | left_hashes & right_hashes
    )


def validate_disjoint_splits(
    train_paths: list[str], validation_paths: list[str], test_paths: list[str]
) -> dict:
    manifests = {
        "train": episode_manifest(train_paths),
        "validation": episode_manifest(validation_paths),
        "test": episode_manifest(test_paths, include_digest=False),
    }
    roles = tuple(manifests)
    for i, left_role in enumerate(roles):
        for right_role in roles[i + 1:]:
            overlap = _manifest_overlap(manifests[left_role], manifests[right_role])
            if overlap:
                raise ValueError(
                    f"{left_role.title()} and {right_role} episode splits overlap: "
                    + ", ".join(overlap)
                )
    return manifests


def compatibility_config(cfg) -> dict:
    snapshot = asdict(cfg)
    pareto = snapshot["pareto"]
    return {
        "network": snapshot["network"],
        "sfc": snapshot["sfc"],
        "reward": snapshot["reward"],
        "deploy_cost": snapshot["deploy_cost"],
        "chebyshev": {
            "rho": pareto["chebyshev_rho"],
            "eps": pareto["chebyshev_eps"],
        },
        "revenue_normalization": "canonical-schema-max-v1",
    }


def build_checkpoint_metadata(cfg, split_manifests: dict, test_root: str) -> dict:
    return {
        "format_version": 1,
        "compatibility_config": compatibility_config(cfg),
        "config_snapshot": asdict(cfg),
        "data_split": {
            **split_manifests,
            "test_root": str(Path(test_root).resolve()) if test_root else "",
        },
    }


def validate_checkpoint_compatibility(
    metadata: dict | None, cfg, *, allow_legacy: bool = False
) -> bool:
    if not metadata:
        if allow_legacy:
            return False
        raise ValueError(
            "Checkpoint lacks experiment compatibility metadata; "
            "legacy checkpoints require an explicit override."
        )
    saved = metadata.get("compatibility_config")
    current = compatibility_config(cfg)
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint lacks a valid compatibility configuration.")
    mismatches = [
        key for key, value in current.items()
        if saved.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Incompatible checkpoint experiment configuration: "
            + ", ".join(mismatches)
        )
    return True


def validate_evaluation_split(
    paths: list[str], metadata: dict, *, role: str = "test"
) -> None:
    split = metadata.get("data_split")
    if not isinstance(split, dict):
        raise ValueError("Checkpoint lacks a verifiable data-split manifest.")
    requested = episode_manifest(paths)
    if role == "test":
        test_root = split.get("test_root")
        if not test_root:
            raise ValueError("Checkpoint lacks a held-out test-set root.")
        root = Path(test_root).resolve()
        outside = [
            item["path"] for item in requested
            if not Path(item["path"]).is_relative_to(root)
        ]
        if outside:
            raise ValueError(
                "Evaluation episodes are outside the checkpoint's held-out test root: "
                + ", ".join(outside)
            )
        training_ids = {
            item["episode_id"]
            for key in ("train", "validation")
            for item in split.get(key, [])
        }
        training_hashes = {
            item.get("sha256")
            for key in ("train", "validation")
            for item in split.get(key, [])
            if item.get("sha256")
        }
        overlap = [
            item["path"] for item in requested
            if item["episode_id"] in training_ids
            or (item.get("sha256") and item["sha256"] in training_hashes)
        ]
        if overlap:
            raise ValueError(
                "Evaluation episodes overlap training or validation data: "
                + ", ".join(overlap)
            )
        return

    if role != "validation":
        raise ValueError(f"Unknown evaluation split role: {role}")
    expected = split.get("validation", [])
    expected_by_identity = {item["episode_id"]: item for item in expected}
    for item in requested:
        expected_item = expected_by_identity.get(item["episode_id"])
        if expected_item is None or (
            expected_item.get("sha256")
            and expected_item["sha256"] != item.get("sha256")
        ):
            raise ValueError(
                f"Validation episode is not in the checkpoint's validation split: "
                f"{item['path']}"
            )
