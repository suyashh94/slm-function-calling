#!/usr/bin/env python3
"""Create a small dataset for overfit testing and save the samples for verification."""

import json
from pathlib import Path

import numpy as np


def main() -> None:
    # Load full training data
    data_dir = Path("data/model_data")
    train_data = np.load(data_dir / "fc_data_user_commands-train_complete.npy", allow_pickle=True)

    # Take first N samples (deterministic, no shuffle)
    n_samples = 10
    overfit_samples = train_data[:n_samples]

    # Save as overfit training data
    output_dir = Path("data/overfit")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "train.npy", overfit_samples)
    # Use same data for test (we want to check memorization)
    np.save(output_dir / "test.npy", overfit_samples)

    # Also save human-readable version for manual checking
    samples_info = []
    for i, sample in enumerate(overfit_samples):
        samples_info.append(
            {
                "index": i,
                "user": sample["user"],
                "assistant": sample["assistant"],
            }
        )

    with open(output_dir / "samples.json", "w") as f:
        json.dump(samples_info, f, indent=2)

    print(f"Created {n_samples} overfit samples in {output_dir}")
    print("\nSample queries to test after training:")
    print("-" * 50)
    for i, sample in enumerate(overfit_samples[:3]):
        # Extract the user query (remove system prompt formatting)
        user_msg = sample["user"]
        # Find the actual query part
        if "User:" in user_msg:
            query = user_msg.split("User:")[-1].strip()
        else:
            query = user_msg[-200:]  # Last part
        print(f"{i + 1}. {query[:100]}...")
    print("-" * 50)
    print(f"\nFull samples saved to: {output_dir / 'samples.json'}")


if __name__ == "__main__":
    main()
