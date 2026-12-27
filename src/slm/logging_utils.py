
"""
Experiment tracking utilities for SLM fine-tuning.

Provides optional Weights & Biases (W&B) integration.

If W&B is disabled, not installed, or cannot initialize,
the training workflow can continue without experiment tracking.
"""

import json
from pathlib import Path
from typing import Any, Optional


# Keep the active W&B run and module available across function calls.
_wandb = None
_wandb_run = None
_local_log = None


def set_local_log(path: Optional[str]) -> None:
    """Also append every logged metric to a JSON-lines file (None = off)."""
    global _local_log
    _local_log = Path(path) if path else None
    if _local_log:
        _local_log.parent.mkdir(parents=True, exist_ok=True)


def current_run_id() -> Optional[str]:
    """Id of the active W&B run, saved in checkpoints for resuming."""
    return getattr(_wandb_run, "id", None)


def init_wandb(
    config: dict[str, Any],
    run_name: Optional[str] = None,
    tags: Optional[list[str]] = None,
    run_id: Optional[str] = None,
) -> Any:
    """
    Initialize a W&B experiment.

    Expected optional configuration:

        wandb:
            enabled: true
            project: slm-lora-finetuning
            entity: null
            group: null
            job_type: train
            mode: online

    Returns the W&B run if initialization succeeds.
    Returns None if tracking is disabled or unavailable.
    """
    global _wandb, _wandb_run

    wandb_config = config.get("wandb", {})

    # Do not import or initialize W&B when tracking is disabled.
    if not wandb_config.get("enabled", False):
        print("W&B tracking is disabled.")
        return None

    # Import W&B only when it is actually needed.
    try:
        import wandb
    except ImportError:
        print(
            "WARNING: W&B is not installed. "
            "Continuing without experiment tracking."
        )
        return None

    # Finish an existing run before starting another one.
    if _wandb_run is not None:
        finish_wandb()

    try:
        # Collect environment information when available.
        run_config = dict(config)

        try:
            from slm.utils import get_environment_info

            run_config["environment"] = get_environment_info()
        except Exception as error:
            print(
                "WARNING: Could not collect environment information: "
                f"{error}"
            )

        # Build initialization arguments.
        init_args = {
            "project": wandb_config.get(
                "project", "slm-lora-finetuning"
            ),
            "config": run_config,
            "mode": wandb_config.get("mode", "online"),
        }

        # Add optional settings only when provided.
        entity = wandb_config.get("entity")
        group = wandb_config.get("group")
        job_type = wandb_config.get("job_type", "train")

        if entity:
            init_args["entity"] = entity

        if group:
            init_args["group"] = group

        if job_type:
            init_args["job_type"] = job_type

        if run_name:
            init_args["name"] = run_name

        if tags:
            init_args["tags"] = tags

        # Continue the same run when resuming from a checkpoint.
        if run_id:
            init_args["id"] = run_id
            init_args["resume"] = "allow"

        # Start the experiment. If the server cannot be reached, record
        # offline so the run can be uploaded later with `wandb sync`.
        try:
            run = wandb.init(**init_args)
        except Exception as error:
            if init_args["mode"] != "online":
                raise
            print(
                f"WARNING: W&B online start failed ({error}). "
                "Recording offline; upload later with `wandb sync`."
            )
            init_args["mode"] = "offline"
            init_args.pop("resume", None)
            run = wandb.init(**init_args)

        # Handle cases where W&B does not return an active run.
        if run is None:
            print(
                "WARNING: W&B did not create an active run. "
                "Continuing without experiment tracking."
            )
            return None

        _wandb = wandb
        _wandb_run = run

        # Plot against our own step counter, so a resumed run that repeats
        # some steps is not rejected by W&B.
        if hasattr(run, "define_metric"):
            run.define_metric("step")
            run.define_metric("*", step_metric="step")

        print(f"W&B run initialized: {run.name}")
        return run

    except Exception as error:
        # Tracking failure should not stop model training.
        print(
            "WARNING: Could not initialize W&B. "
            f"Continuing without tracking. Reason: {error}"
        )

        _wandb = None
        _wandb_run = None

        return None


def log_metrics(
    metrics: dict[str, Any],
    step: Optional[int] = None,
) -> None:
    """
    Log training or evaluation metrics to the active W&B run.

    Example:
        log_metrics(
            {
                "train/loss": 1.25,
                "eval/perplexity": 8.4,
            },
            step=100,
        )

    Writes to the local log if one is set, then to W&B if a run is active.
    """
    record = dict(metrics)
    if step is not None:
        record["step"] = step

    if _local_log is not None:
        with open(_local_log, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    if _wandb is None or _wandb_run is None:
        return

    try:
        _wandb.log(record)

    except Exception as error:
        # Avoid interrupting training because of a logging failure.
        print(f"WARNING: Could not log metrics to W&B: {error}")


def log_table(name: str, columns: list[str], rows: list[list]) -> None:
    """Log a small table (examples, checkpoint ranking) to W&B."""
    if _wandb is None or _wandb_run is None:
        return

    try:
        _wandb.log({name: _wandb.Table(columns=columns, data=rows)})
    except Exception as error:
        print(f"WARNING: Could not log table to W&B: {error}")


def finish_wandb(exit_code: int = 0) -> None:
    """
    Finish the active W&B run and release its references.

    Calling this function when no run is active is safe.
    """
    global _wandb, _wandb_run

    if _wandb_run is None:
        return

    try:
        _wandb_run.finish(exit_code=exit_code)
        print("W&B run finished.")

    except Exception as error:
        print(f"WARNING: Could not finish W&B run: {error}")

    finally:
        _wandb = None
        _wandb_run = None
