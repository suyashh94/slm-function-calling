"""Dataset loading and tokenization for function calling fine-tuning."""

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import PreTrainedTokenizer

from fc_finetune.config import DataConfig

# Label index to ignore during loss computation
IGNORE_INDEX = -100


class FunctionCallDataset:
    """Dataset handler for function calling training data."""

    def __init__(
        self,
        config: DataConfig,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int = 1024,
    ) -> None:
        """Initialize the dataset handler.

        :param config: Data configuration
        :param tokenizer: Tokenizer for the model
        :param max_seq_length: Maximum sequence length
        """
        self.config = config
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self._train_dataset: Dataset | None = None
        self._test_dataset: Dataset | None = None

    def load_data(self) -> tuple[Dataset, Dataset]:
        """Load and prepare train/test datasets.

        :return: Tuple of (train_dataset, test_dataset)
        """
        # Load complete training data
        train_complete = self._load_npy(self.config.train_complete)

        # Optionally mix incomplete data
        if self.config.train_incomplete and self.config.incomplete_ratio > 0:
            train_incomplete = self._load_npy(self.config.train_incomplete)

            # Calculate how many incomplete samples to include
            num_incomplete = int(len(train_complete) * self.config.incomplete_ratio)
            num_incomplete = min(num_incomplete, len(train_incomplete))

            if num_incomplete > 0:
                # Randomly sample incomplete data
                rng = np.random.default_rng(42)
                indices = rng.choice(len(train_incomplete), num_incomplete, replace=False)
                train_incomplete = train_incomplete[indices]

                # Combine datasets
                messages = np.concatenate([train_complete, train_incomplete])
            else:
                messages = train_complete
        else:
            messages = train_complete

        # Limit samples if configured (for debugging)
        if self.config.max_samples is not None:
            messages = messages[: self.config.max_samples]

        # Create HuggingFace dataset
        dataset = Dataset.from_dict({"messages_templated": messages.tolist()})

        # Shuffle and split
        dataset = dataset.shuffle(seed=42)
        split = dataset.train_test_split(test_size=self.config.test_split, seed=42)

        # Tokenize datasets
        num_proc = min(4, os.cpu_count() or 1)

        self._train_dataset = split["train"].map(
            self._tokenize,
            batched=False,
            num_proc=num_proc,
            remove_columns=split["train"].column_names,
        )

        self._test_dataset = split["test"].map(
            self._tokenize,
            batched=False,
            num_proc=num_proc,
            remove_columns=split["test"].column_names,
        )

        return self._train_dataset, self._test_dataset

    def load_test_data(self) -> Dataset:
        """Load test data for evaluation.

        :return: Test dataset (not tokenized, raw format)
        """
        test_complete = self._load_npy(self.config.test_complete)

        if self.config.test_incomplete:
            test_incomplete = self._load_npy(self.config.test_incomplete)
            messages = np.concatenate([test_complete, test_incomplete])
        else:
            messages = test_complete

        return Dataset.from_dict({"messages_templated": messages.tolist()})

    def _load_npy(self, path: str) -> np.ndarray[Any, Any]:
        """Load numpy file.

        :param path: Path to .npy file
        :return: Loaded numpy array
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        return np.load(filepath, allow_pickle=True)

    def _tokenize(self, sample: dict[str, Any]) -> dict[str, list[int]]:
        """Tokenize a single sample with label masking.

        Only the assistant response is used for loss computation.

        :param sample: Sample with 'messages_templated' containing system/user/assistant
        :return: Dict with input_ids, attention_mask, and labels
        """
        messages = sample["messages_templated"]

        input_ids: list[int] = []
        attention_mask: list[int] = []
        labels: list[int] = []

        # Process each message part
        message_parts = [messages["system"], messages["user"], messages["assistant"]]

        for i, msg in enumerate(message_parts):
            msg_tokenized = self.tokenizer(msg, truncation=False, add_special_tokens=False)

            input_ids.extend(msg_tokenized["input_ids"])
            attention_mask.extend(msg_tokenized["attention_mask"])

            # Only compute loss on assistant response (index 2)
            if i == 2:
                labels.extend(msg_tokenized["input_ids"])
            else:
                labels.extend([IGNORE_INDEX] * len(msg_tokenized["input_ids"]))

        # Truncate to max length
        return {
            "input_ids": input_ids[: self.max_seq_length],
            "attention_mask": attention_mask[: self.max_seq_length],
            "labels": labels[: self.max_seq_length],
        }

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate function for dynamic padding.

        :param batch: List of tokenized samples
        :return: Batched tensors with padding
        """
        # Convert to lists if needed (HF datasets may return arrays)
        # Also handle missing attention_mask by creating it from input_ids
        processed = []
        for sample in batch:
            input_ids = list(sample["input_ids"])
            # Create attention_mask if missing (all 1s for non-padded tokens)
            if "attention_mask" in sample:
                attention_mask = list(sample["attention_mask"])
            else:
                attention_mask = [1] * len(input_ids)
            processed.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": list(sample["labels"]),
            })

        # Find max length in batch
        max_len = max(len(s["input_ids"]) for s in processed)

        # Pad each sample
        for sample in processed:
            pad_len = max_len - len(sample["input_ids"])
            sample["input_ids"].extend([self.tokenizer.pad_token_id or 0] * pad_len)
            sample["attention_mask"].extend([0] * pad_len)
            sample["labels"].extend([IGNORE_INDEX] * pad_len)

        # Stack into tensors
        return {
            "input_ids": torch.tensor([s["input_ids"] for s in processed]),
            "attention_mask": torch.tensor([s["attention_mask"] for s in processed]),
            "labels": torch.tensor([s["labels"] for s in processed]),
        }

    @property
    def train_dataset(self) -> Dataset | None:
        """Get the training dataset."""
        return self._train_dataset

    @property
    def test_dataset(self) -> Dataset | None:
        """Get the test dataset."""
        return self._test_dataset
