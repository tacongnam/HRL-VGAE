def should_save_checkpoint(
    completed_episodes: int,
    total_episodes: int,
    interval: int,
) -> bool:
    if interval < 1:
        raise ValueError("Checkpoint interval must be at least one episode.")
    return completed_episodes > 0 and (
        completed_episodes % interval == 0
        or completed_episodes == total_episodes
    )
