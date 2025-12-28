"""Training orchestration with MLflow integration."""

import os
from pathlib import Path
from typing import Any

import mlflow
from trl import SFTConfig, SFTTrainer

from fc_finetune.config import Config
from fc_finetune.dataset import FunctionCallDataset
from fc_finetune.model import ModelLoader


class Trainer:
    """Orchestrates model training with MLflow tracking."""

    def __init__(self, config: Config) -> None:
        """Initialize the trainer.

        :param config: Full configuration
        """
        self.config = config
        self._model_loader: ModelLoader | None = None
        self._dataset: FunctionCallDataset | None = None
        self._trainer: SFTTrainer | None = None
        self._mlflow_run: Any = None

    def setup(self) -> None:
        """Initialize model, tokenizer, dataset, and trainer."""
        # Setup environment
        self._setup_environment()

        # Start MLflow tracking if enabled
        if self.config.tracking.enabled:
            self._setup_mlflow()

        # Load model and tokenizer
        self._model_loader = ModelLoader(self.config.model)
        model, tokenizer = self._model_loader.load_base_model()

        # Apply LoRA
        model = self._model_loader.apply_lora(model)

        # Load and prepare dataset
        self._dataset = FunctionCallDataset(
            config=self.config.data,
            tokenizer=tokenizer,
            max_seq_length=self.config.training.max_seq_length,
        )
        train_dataset, test_dataset = self._dataset.load_data()

        # Configure SFT trainer
        sft_config = SFTConfig(
            output_dir=self.config.output.dir,
            num_train_epochs=self.config.training.epochs,
            per_device_train_batch_size=self.config.training.batch_size,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            learning_rate=self.config.training.learning_rate,
            max_length=self.config.training.max_seq_length,
            save_strategy="no",  # Don't save checkpoints during training, only final model
            logging_steps=self.config.training.logging_steps,
            eval_steps=self.config.training.eval_steps,
            lr_scheduler_type=self.config.training.lr_scheduler,
            eval_strategy="steps",
            report_to=["mlflow"] if self.config.tracking.enabled else [],
            dataset_kwargs={"skip_prepare_dataset": True},
        )

        self._trainer = SFTTrainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            processing_class=tokenizer,
            args=sft_config,
            data_collator=self._dataset.collate,
        )

    def train(self) -> None:
        """Run training."""
        if self._trainer is None:
            raise RuntimeError("Trainer not initialized. Call setup() first.")

        # Log config to MLflow
        if self.config.tracking.enabled:
            mlflow.log_params(self._flatten_config())

        # Train
        self._trainer.train()

    def save(self) -> Path:
        """Save the trained adapter.

        :return: Path to saved adapter
        """
        if self._model_loader is None or self._model_loader.model is None:
            raise RuntimeError("No model to save. Call setup() and train() first.")

        if self._model_loader.tokenizer is None:
            raise RuntimeError("No tokenizer to save.")

        # Create output directory
        output_path = self.config.output.adapter_path
        output_path.mkdir(parents=True, exist_ok=True)

        # Save adapter and tokenizer
        self._model_loader.model.save_pretrained(output_path)
        self._model_loader.tokenizer.save_pretrained(output_path)

        # Log artifact to MLflow
        if self.config.tracking.enabled:
            mlflow.log_artifact(str(output_path))

        return output_path

    def cleanup(self) -> None:
        """Clean up resources and end MLflow run."""
        if self.config.tracking.enabled and self._mlflow_run is not None:
            mlflow.end_run()

    def _setup_environment(self) -> None:
        """Setup training environment."""
        # Set CUDA device (can be overridden for multi-GPU)
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    def _setup_mlflow(self) -> None:
        """Setup MLflow tracking."""
        mlflow.set_experiment(self.config.tracking.experiment_name)

        run_name = self.config.tracking.run_name
        if run_name is None:
            run_name = f"{self.config.model.base_model.replace('/', '-')}-lora"

        self._mlflow_run = mlflow.start_run(run_name=run_name)

    def _flatten_config(self) -> dict[str, Any]:
        """Flatten config dict for MLflow logging.

        :return: Flattened dict with dot-notation keys
        """
        config_dict = self.config.to_dict()
        flat: dict[str, Any] = {}

        def _flatten(d: dict[str, Any], prefix: str = "") -> None:
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    _flatten(v, key)
                else:
                    flat[key] = v

        _flatten(config_dict)
        return flat


def run_training(config: Config) -> Path:
    """Run the full training pipeline.

    :param config: Configuration
    :return: Path to saved adapter
    """
    trainer = Trainer(config)

    try:
        trainer.setup()
        trainer.train()
        output_path = trainer.save()
        return output_path
    finally:
        trainer.cleanup()
