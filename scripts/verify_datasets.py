
"""
Verify that datasets configured in configs/datasets.yaml
can be accessed and contain the expected text fields.

This script uses streaming to avoid downloading complete datasets.
"""

import argparse
import json
from pathlib import Path

import yaml
from datasets import load_dataset


def load_yaml(config_path):
    """Read the YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def verify_split(dataset_config, split_name):
    """
    Check whether one dataset split can be loaded
    and contains usable text examples.
    """

    hf_id = dataset_config["hf_id"]
    config_name = dataset_config.get("config")
    text_field = dataset_config["text_field"]

    result = {
        "split": split_name,
        "status": "failed",
        "message": "",
        "examples_checked": 0,
    }

    try:
        # Build the loading arguments.
        load_args = {
            "path": hf_id,
            "split": split_name,
            "streaming": True,
        }

        # Some datasets do not require a configuration name.
        if config_name is not None:
            load_args["name"] = config_name

        # Load the dataset as a stream.
        dataset = load_dataset(**load_args)

        # Check whether the expected column exists.
        available_columns = dataset.column_names

        if text_field not in available_columns:
            raise ValueError(
                f"Expected column '{text_field}' not found. "
                f"Available columns: {available_columns}"
            )

        # Inspect a few examples without downloading the full dataset.
        examples_checked = 0
        usable_example_found = False

        for example in dataset.take(5):
            examples_checked += 1
            text = example.get(text_field)

            if isinstance(text, str) and text.strip():
                usable_example_found = True
                break

        if not usable_example_found:
            raise ValueError(
                f"No non-empty text found in column '{text_field}' "
                f"within the first {examples_checked} examples."
            )

        result["status"] = "passed"
        result["message"] = (
            f"Split loaded successfully. "
            f"Column '{text_field}' contains usable text."
        )
        result["examples_checked"] = examples_checked

    except Exception as error:
        result["message"] = f"{type(error).__name__}: {error}"

    return result


def verify_dataset(dataset_config):
    """Verify the configured splits for one dataset."""

    name = dataset_config["name"]

    print(f"\n{'=' * 60}")
    print(f"Checking dataset: {name}")
    print(f"Hugging Face ID: {dataset_config['hf_id']}")
    print(f"{'=' * 60}")

    split_names = [dataset_config["train_split"]]

    validation_split = dataset_config.get("validation_split")

    if validation_split:
        split_names.append(validation_split)

    results = []

    for split_name in split_names:
        result = verify_split(dataset_config, split_name)
        results.append(result)

        status = result["status"].upper()
        print(f"[{status}] {split_name}: {result['message']}")

    dataset_passed = all(
        result["status"] == "passed" for result in results
    )

    return {
        "dataset": name,
        "hf_id": dataset_config["hf_id"],
        "text_field": dataset_config["text_field"],
        "status": "passed" if dataset_passed else "failed",
        "splits": results,
    }


def main():
    """Run verification for every configured dataset."""

    parser = argparse.ArgumentParser(
        description="Verify datasets from a YAML configuration."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/datasets.yaml",
        help="Path to the datasets YAML file.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="reports/dataset_verification.json",
        help="Path for the JSON verification report.",
    )

    args = parser.parse_args()

    config_path = Path(args.config)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    config = load_yaml(config_path)
    dataset_configs = config.get("datasets", [])

    if not dataset_configs:
        raise ValueError("No datasets found in the YAML configuration.")

    print(f"Verifying {len(dataset_configs)} configured datasets...")

    all_results = []

    for dataset_config in dataset_configs:
        result = verify_dataset(dataset_config)
        all_results.append(result)

    # Count successful and failed datasets.
    passed = sum(
        result["status"] == "passed" for result in all_results
    )
    failed = len(all_results) - passed

    report = {
        "total_datasets": len(all_results),
        "passed": passed,
        "failed": failed,
        "results": all_results,
    }

    # Save the verification report.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"Total datasets: {len(all_results)}")
    print(f"Passed:         {passed}")
    print(f"Failed:         {failed}")
    print(f"Report saved:   {output_path}")

    if failed:
        print("\nSome datasets need attention. Check the report above.")
    else:
        print("\nAll configured datasets passed verification!")


if __name__ == "__main__":
    main()
