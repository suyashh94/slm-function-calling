"""Command-line interface for SLM Function Calling."""

import argparse
import sys
from pathlib import Path
from typing import Any

from fc_finetune.config import Config, parse_override


def train_cli() -> None:
    """CLI entry point for training."""
    parser = argparse.ArgumentParser(
        description="Train a function calling model with LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default config
  fc-train --config configs/default.yaml

  # Train GPT-2 model
  fc-train --config configs/default.yaml configs/gpt2.yaml

  # Debug run with limited samples
  fc-train --config configs/default.yaml configs/debug.yaml

  # Override specific parameters
  fc-train --config configs/default.yaml --override training.epochs=5
        """,
    )

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to YAML config file(s). Later files override earlier ones.",
    )

    parser.add_argument(
        "--override",
        "-o",
        type=str,
        nargs="*",
        default=[],
        help="Override config values (format: key=value, e.g., training.epochs=5)",
    )

    args = parser.parse_args()

    # Parse overrides
    overrides: dict[str, Any] = {}
    for override_str in args.override:
        key, value = parse_override(override_str)
        overrides[key] = value

    # Load config
    config_paths = [Path(p) for p in args.config]

    if overrides:
        config = Config.from_yaml_with_overrides(config_paths, overrides)
    else:
        config = Config.from_yaml(*config_paths)

    # Print config summary
    print("=" * 60)
    print("SLM Function Calling - Training")
    print("=" * 60)
    print(f"Base Model: {config.model.base_model}")
    print(f"LoRA Rank: {config.model.lora.r}")
    print(f"Epochs: {config.training.epochs}")
    print(f"Batch Size: {config.training.batch_size}")
    print(f"Learning Rate: {config.training.learning_rate}")
    print(f"Max Samples: {config.data.max_samples or 'All'}")
    print(f"MLflow Tracking: {'Enabled' if config.tracking.enabled else 'Disabled'}")
    print(f"Output: {config.output.adapter_path}")
    print("=" * 60)

    # Import here to avoid slow imports if just checking help
    from fc_finetune.trainer import run_training

    # Run training
    output_path = run_training(config)
    print(f"\nTraining complete! Adapter saved to: {output_path}")


def infer_cli() -> None:
    """CLI entry point for inference."""
    parser = argparse.ArgumentParser(
        description="Run inference with a fine-tuned function calling model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  fc-infer --adapter-path outputs/phi2-fc-adapter

  # Single prediction
  fc-infer --adapter-path outputs/phi2-fc-adapter --query "Set temperature to 22 degrees"

  # With specific base model
  fc-infer --adapter-path outputs/gpt2-fc-adapter --base-model gpt2
        """,
    )

    parser.add_argument(
        "--adapter-path",
        "-a",
        type=str,
        required=True,
        help="Path to the fine-tuned LoRA adapter",
    )

    parser.add_argument(
        "--base-model",
        "-m",
        type=str,
        default="microsoft/phi-2",
        help="Base model name (default: microsoft/phi-2)",
    )

    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Single query to process (if not provided, starts interactive mode)",
    )

    parser.add_argument(
        "--device",
        "-d",
        type=str,
        default=None,
        help="Device to use (cuda/cpu, auto-detected if not specified)",
    )

    args = parser.parse_args()

    # Import here to avoid slow imports
    from fc_finetune.inferencer import Inferencer

    # Initialize inferencer
    print("Loading model...")
    inferencer = Inferencer(
        adapter_path=args.adapter_path,
        base_model=args.base_model,
        device=args.device,
    )

    if args.query:
        # Single prediction
        result = inferencer.predict(args.query)
        print(f"\nQuery: {args.query}")
        print(f"Response: {result['response']}")

        if "error" not in result["parsed"]:
            print(f"Function: {result['parsed']['fn_name']}")
            print(f"Arguments: {result['parsed']['properties']}")
        else:
            print(f"Parse Error: {result['parsed']['error']}")
    else:
        # Interactive mode
        inferencer.interactive()


def eval_cli() -> None:
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a fine-tuned function calling model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate with default test data
  fc-eval --adapter-path outputs/phi2-fc-adapter --config configs/default.yaml

  # Evaluate specific test file
  fc-eval --adapter-path outputs/phi2-fc-adapter --test-file data/model_data/test.npy

  # Limit number of samples
  fc-eval --adapter-path outputs/phi2-fc-adapter --config configs/default.yaml --max-samples 100
        """,
    )

    parser.add_argument(
        "--adapter-path",
        "-a",
        type=str,
        required=True,
        help="Path to the fine-tuned LoRA adapter",
    )

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        nargs="*",
        default=None,
        help="Path(s) to YAML config file(s) for data paths",
    )

    parser.add_argument(
        "--test-file",
        "-t",
        type=str,
        default=None,
        help="Path to test data file (overrides config)",
    )

    parser.add_argument(
        "--base-model",
        "-m",
        type=str,
        default="microsoft/phi-2",
        help="Base model name (default: microsoft/phi-2)",
    )

    parser.add_argument(
        "--max-samples",
        "-n",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for results JSON (default: outputs/eval_results.json)",
    )

    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log results to MLflow",
    )

    args = parser.parse_args()

    # Load config if provided
    if args.config:
        config = Config.from_yaml(*[Path(p) for p in args.config])
    else:
        config = Config()

    # Determine base model: CLI override > config > CLI default
    if args.base_model == "microsoft/phi-2" and config.model.base_model != "microsoft/phi-2":
        base_model = config.model.base_model
    else:
        base_model = args.base_model

    # Determine test file
    if args.test_file:
        test_file = args.test_file
    else:
        test_file = config.data.test_complete

    # Import here to avoid slow imports
    import numpy as np

    from fc_finetune.evaluator import Evaluator
    from fc_finetune.inferencer import Inferencer

    print("=" * 60)
    print("SLM Function Calling - Evaluation")
    print("=" * 60)
    print(f"Adapter: {args.adapter_path}")
    print(f"Base Model: {base_model}")
    print(f"Test File: {test_file}")

    # Load test data
    print("\nLoading test data...")
    test_data = np.load(test_file, allow_pickle=True)

    if args.max_samples:
        test_data = test_data[: args.max_samples]

    print(f"Samples to evaluate: {len(test_data)}")

    # Initialize inferencer
    print("\nLoading model...")
    inferencer = Inferencer(
        adapter_path=args.adapter_path,
        base_model=base_model,
    )

    # Generate predictions
    print("\nGenerating predictions...")
    samples = [{"messages_templated": s} for s in test_data]
    predictions = inferencer.predict_batch(samples, show_progress=True)

    # Evaluate
    print("\nEvaluating predictions...")
    evaluator = Evaluator()
    results = evaluator.evaluate(predictions)

    # Print summary
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    print(f"Total Samples: {results.total}")
    print(f"Correct: {results.correct}")
    print(f"Accuracy: {results.accuracy:.2%}")
    print(f"Function Match Rate: {results.function_match_rate:.2%}")
    print(f"Argument Match Rate: {results.argument_match_rate:.2%}")

    print("\nPer-Function Accuracy:")
    for fn_name, metrics in sorted(results.per_function.items()):
        print(f"  {fn_name}: {metrics.correct}/{metrics.total} ({metrics.accuracy:.2%})")

    # Save results
    output_path = Path(args.output) if args.output else Path("outputs/eval_results.json")
    evaluator.save_results(results, output_path, log_to_mlflow=args.mlflow)
    print(f"\nResults saved to: {output_path}")


def main() -> None:
    """Main CLI dispatcher."""
    if len(sys.argv) < 2:
        print("Usage: python -m fc_finetune.cli <command>")
        print("Commands: train, infer, eval")
        sys.exit(1)

    command = sys.argv[1]
    sys.argv = sys.argv[1:]  # Remove the command from argv

    if command == "train":
        train_cli()
    elif command == "infer":
        infer_cli()
    elif command == "eval":
        eval_cli()
    else:
        print(f"Unknown command: {command}")
        print("Commands: train, infer, eval")
        sys.exit(1)


if __name__ == "__main__":
    main()
