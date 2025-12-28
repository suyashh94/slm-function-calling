"""Evaluation metrics and error classification for function calling."""

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import mlflow

from fc_finetune.schemas import FUNCTION_NAMES, FUNCTION_SCHEMAS, get_schema
from fc_finetune.utils import parse_function_call


class ErrorType(Enum):
    """Types of errors in function call predictions."""

    INVALID_FUNCTION = "InvalidFunction"
    MISSING_PARAMETER = "MissingParameter"
    INCORRECT_PARAMETER_VALUE = "IncorrectParameterValue"
    HALLUCINATED_PARAMETER = "HallucinatedParameter"
    HALLUCINATED_PARAMETER_VALUE = "HallucinatedParameterValue"
    HALLUCINATED_FUNCTION = "HallucinatedFunction"
    INCORRECT_PARAMETER_TYPE_ARRAY = "IncorrectParameterTypeArray"
    MISSING_ARRAY_ELEMENT = "MissingArrayElement"
    HALLUCINATED_ARRAY_ELEMENT = "HallucinatedArrayElement"
    INCORRECT_ARRAY_ELEMENT = "IncorrectArrayElement"


@dataclass
class FunctionMetrics:
    """Metrics for a single function."""

    total: int = 0
    correct: int = 0
    samples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        """Calculate accuracy for this function."""
        return self.correct / self.total if self.total > 0 else 0.0


@dataclass
class EvalResult:
    """Overall evaluation results."""

    total: int = 0
    correct: int = 0
    function_matches: int = 0
    argument_matches: int = 0
    per_function: dict[str, FunctionMetrics] = field(default_factory=dict)
    parse_errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        """Overall accuracy."""
        return self.correct / self.total if self.total > 0 else 0.0

    @property
    def function_match_rate(self) -> float:
        """Rate of correct function identification."""
        return self.function_matches / self.total if self.total > 0 else 0.0

    @property
    def argument_match_rate(self) -> float:
        """Rate of correct argument extraction (given correct function)."""
        return self.argument_matches / self.function_matches if self.function_matches > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "summary": {
                "total": self.total,
                "correct": self.correct,
                "accuracy": self.accuracy,
                "function_match_rate": self.function_match_rate,
                "argument_match_rate": self.argument_match_rate,
            },
            "per_function": {
                name: {
                    "total": metrics.total,
                    "correct": metrics.correct,
                    "accuracy": metrics.accuracy,
                    "samples": metrics.samples,
                }
                for name, metrics in self.per_function.items()
            },
            "parse_errors": {
                "gt_errors": [e for e in self.parse_errors if e.get("type") == "gt"],
                "pred_errors": [e for e in self.parse_errors if e.get("type") == "pred"],
            },
        }


class Evaluator:
    """Evaluates function calling predictions."""

    def __init__(self) -> None:
        """Initialize the evaluator."""
        self._result = EvalResult()

    def evaluate(self, predictions: list[dict[str, Any]]) -> EvalResult:
        """Evaluate a list of predictions.

        :param predictions: List of samples with 'assistant' (ground truth) and
                          'model_response' (prediction) keys
        :return: Evaluation results
        """
        self._result = EvalResult()

        for sample in predictions:
            self._evaluate_sample(sample)

        return self._result

    def _evaluate_sample(self, sample: dict[str, Any]) -> None:
        """Evaluate a single sample.

        :param sample: Sample with ground truth and prediction
        """
        # Get ground truth and prediction
        if "messages_templated" in sample:
            gt_response = sample["messages_templated"]["assistant"]
        else:
            gt_response = sample.get("assistant", "")

        pred_response = sample.get("model_response", "")
        user_command = sample.get("user", sample.get("messages_templated", {}).get("user", ""))

        # Parse function calls
        gt_parsed = parse_function_call(gt_response)
        pred_parsed = parse_function_call(pred_response)

        # Check for parse errors
        if "error" in gt_parsed:
            self._result.parse_errors.append({
                "type": "gt",
                "response": gt_response,
                "error": gt_parsed["error"],
            })
            return

        if "error" in pred_parsed:
            self._result.parse_errors.append({
                "type": "pred",
                "response": pred_response,
                "error": pred_parsed["error"],
            })
            return

        # Get function names
        gt_fn = gt_parsed["fn_name"]
        pred_fn = pred_parsed["fn_name"]

        # Handle possibly_incomplete prefix
        gt_fn_base = gt_fn.replace("possibly_incomplete_", "") if gt_fn else ""

        # Initialize function metrics if needed
        if gt_fn_base not in self._result.per_function:
            self._result.per_function[gt_fn_base] = FunctionMetrics()

        metrics = self._result.per_function[gt_fn_base]
        metrics.total += 1
        self._result.total += 1

        # Create sample result
        sample_result: dict[str, Any] = {
            "gt": gt_response,
            "pred": pred_response,
            "user_command": user_command,
            "errors": [],
        }

        # Check function match
        fn_match = self._check_function_match(gt_fn, pred_fn)
        sample_result["fn_match"] = fn_match

        if fn_match:
            self._result.function_matches += 1

            # Compare arguments
            arg_match = self._compare_arguments(
                gt_fn_base,
                gt_parsed["properties"],
                pred_parsed["properties"],
                sample_result,
            )
            sample_result["arg_match"] = arg_match

            if arg_match:
                metrics.correct += 1
                self._result.correct += 1
                self._result.argument_matches += 1
        else:
            sample_result["arg_match"] = False
            self._add_function_error(sample_result, gt_fn, pred_fn)

        metrics.samples.append(sample_result)

    def _check_function_match(self, gt_fn: str, pred_fn: str) -> bool:
        """Check if function names match.

        :param gt_fn: Ground truth function name
        :param pred_fn: Predicted function name
        :return: True if functions match
        """
        if gt_fn == pred_fn:
            return True

        # Handle possibly_incomplete prefix
        if "possibly_incomplete" in gt_fn.lower() and "possibly_incomplete" in pred_fn.lower():
            return True

        return False

    def _compare_arguments(
        self,
        fn_name: str,
        gt_props: dict[str, Any],
        pred_props: dict[str, Any],
        sample_result: dict[str, Any],
    ) -> bool:
        """Compare ground truth and predicted arguments.

        :param fn_name: Function name
        :param gt_props: Ground truth properties
        :param pred_props: Predicted properties
        :param sample_result: Sample result to add errors to
        :return: True if arguments match
        """
        if gt_props == pred_props:
            return True

        schema = get_schema(fn_name)
        if schema is None:
            return False

        param_details = schema.get("parameters", {}).get("properties", {})

        # Check for missing or incorrect parameters in prediction
        for key, gt_value in gt_props.items():
            if key not in pred_props:
                if gt_value:  # Only error if gt has a value
                    self._add_error(
                        sample_result,
                        ErrorType.MISSING_PARAMETER,
                        key,
                        gt_value,
                        None,
                    )
            elif gt_value != pred_props[key]:
                self._compare_parameter_values(
                    key,
                    gt_value,
                    pred_props[key],
                    param_details.get(key, {}),
                    sample_result,
                )

        # Check for hallucinated parameters
        for key, pred_value in pred_props.items():
            if key not in gt_props and pred_value != "":
                self._add_error(
                    sample_result,
                    ErrorType.HALLUCINATED_PARAMETER,
                    key,
                    None,
                    pred_value,
                )

        return len(sample_result.get("errors", [])) == 0

    def _compare_parameter_values(
        self,
        key: str,
        gt_value: Any,
        pred_value: Any,
        param_info: dict[str, Any],
        sample_result: dict[str, Any],
    ) -> None:
        """Compare individual parameter values.

        :param key: Parameter name
        :param gt_value: Ground truth value
        :param pred_value: Predicted value
        :param param_info: Parameter schema info
        :param sample_result: Sample result to add errors to
        """
        param_type = param_info.get("type", "")

        if "array" not in param_type:
            # Scalar parameter
            if "enum" in param_info and pred_value not in param_info["enum"]:
                self._add_error(
                    sample_result,
                    ErrorType.HALLUCINATED_PARAMETER_VALUE,
                    key,
                    gt_value,
                    pred_value,
                )
            else:
                self._add_error(
                    sample_result,
                    ErrorType.INCORRECT_PARAMETER_VALUE,
                    key,
                    gt_value,
                    pred_value,
                )
        else:
            # Array parameter
            if not isinstance(pred_value, list):
                self._add_error(
                    sample_result,
                    ErrorType.INCORRECT_PARAMETER_TYPE_ARRAY,
                    key,
                    gt_value,
                    pred_value,
                )
                return

            gt_sorted = sorted(gt_value) if isinstance(gt_value, list) else [gt_value]
            pred_sorted = sorted(pred_value)

            # Check for hallucinated elements
            for pv in pred_sorted:
                if pv not in gt_sorted:
                    if "enum" in param_info and pv not in param_info["enum"]:
                        self._add_error(
                            sample_result,
                            ErrorType.HALLUCINATED_ARRAY_ELEMENT,
                            key,
                            gt_sorted,
                            pred_sorted,
                        )
                    else:
                        self._add_error(
                            sample_result,
                            ErrorType.INCORRECT_ARRAY_ELEMENT,
                            key,
                            gt_sorted,
                            pred_sorted,
                        )

            # Check for missing elements
            for gv in gt_sorted:
                if gv not in pred_sorted:
                    self._add_error(
                        sample_result,
                        ErrorType.MISSING_ARRAY_ELEMENT,
                        key,
                        gt_sorted,
                        pred_sorted,
                    )

    def _add_error(
        self,
        sample_result: dict[str, Any],
        error_type: ErrorType,
        key: str,
        gt_value: Any,
        pred_value: Any,
    ) -> None:
        """Add an error to the sample result.

        :param sample_result: Sample result dict
        :param error_type: Type of error
        :param key: Parameter name
        :param gt_value: Ground truth value
        :param pred_value: Predicted value
        """
        sample_result.setdefault("errors", []).append({
            "error_type": error_type.value,
            "key": key,
            "gt_value": gt_value,
            "pred_value": pred_value,
        })

    def _add_function_error(
        self,
        sample_result: dict[str, Any],
        gt_fn: str,
        pred_fn: str,
    ) -> None:
        """Add a function-level error.

        :param sample_result: Sample result dict
        :param gt_fn: Ground truth function name
        :param pred_fn: Predicted function name
        """
        if pred_fn not in FUNCTION_NAMES:
            error_type = ErrorType.HALLUCINATED_FUNCTION
        else:
            error_type = ErrorType.INVALID_FUNCTION

        sample_result.setdefault("errors", []).append({
            "error_type": error_type.value,
            "key": None,
            "gt_value": gt_fn,
            "pred_value": pred_fn,
        })

    def save_results(
        self,
        results: EvalResult,
        output_path: Path | str,
        log_to_mlflow: bool = False,
    ) -> None:
        """Save evaluation results.

        :param results: Evaluation results
        :param output_path: Path to save JSON results
        :param log_to_mlflow: Whether to log to MLflow
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(output_path, "w") as f:
            json.dump(results.to_dict(), f, indent=2)

        # Log to MLflow
        if log_to_mlflow:
            mlflow.log_artifact(str(output_path))
            mlflow.log_metrics({
                "eval/accuracy": results.accuracy,
                "eval/function_match_rate": results.function_match_rate,
                "eval/argument_match_rate": results.argument_match_rate,
                "eval/total_samples": results.total,
                "eval/correct_samples": results.correct,
            })

            # Log per-function metrics
            for fn_name, metrics in results.per_function.items():
                mlflow.log_metrics({
                    f"eval/{fn_name}/total": metrics.total,
                    f"eval/{fn_name}/correct": metrics.correct,
                    f"eval/{fn_name}/accuracy": metrics.accuracy,
                })
