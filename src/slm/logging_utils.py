
"""
Experiment tracking utilities for SLM fine-tuning.

Provides optional Weights & Biases (W&B) integration.

If W&B is disabled, not installed, or cannot initialize,
the training workflow can continue without experiment tracking.
"""

from typing import Any, Optional


# Keep the active W&B run and module available across function calls.
_wandb = None
_wandb_run = None


def init_wandb(
    config: dict[str, Any],
    run_name: Optional[str] = None,
    tags: Optional[list[str]] = None,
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

        # Start the experiment.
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

    Does nothing when no W&B run is active.
    """
    if _wandb is None or _wandb_run is None:
        return

    try:
        _wandb.log(metrics, step=step)

    except Exception as error:
        # Avoid interrupting training because of a logging failure.
        print(f"WARNING: Could not log metrics to W&B: {error}")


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
