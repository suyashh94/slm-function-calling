"""Utility functions for parsing model outputs."""

import json
from typing import Any


def parse_function_call(response: str) -> dict[str, Any]:
    """Parse model output to extract function call.

    Parses the model's response in the format:
    <functioncall> {"name": "...", "arguments": "..."} <|im_end|>

    :param response: Raw model output string
    :return: Dict with 'fn_name' and 'properties' keys, or 'error' key if parsing fails
    """
    try:
        # Define delimiters
        start_delim = "<functioncall> "
        end_delim = "<|im_end|>"

        # Find the JSON portion between delimiters
        start_idx = response.find(start_delim)
        if start_idx == -1:
            return {"error": "Start delimiter '<functioncall> ' not found"}

        start_idx += len(start_delim)
        end_idx = response.find(end_delim, start_idx)

        if end_idx == -1:
            return {"error": "End delimiter '<|im_end|>' not found"}

        # Extract the JSON string
        json_str = response[start_idx:end_idx].strip()

        # Parse the outer JSON (contains name and arguments)
        function_call_dict = json.loads(json_str)

        # Extract function name and arguments
        fn_name = function_call_dict.get("name")
        if fn_name is None:
            return {"error": "Function name not found in response"}

        arguments_str = function_call_dict.get("arguments", "{}")

        # Handle arguments - convert Python-style to JSON-style
        if isinstance(arguments_str, str):
            # Replace Python boolean/None syntax with JSON syntax
            arguments_str = arguments_str.replace("'", '"')
            arguments_str = arguments_str.replace("True", "true")
            arguments_str = arguments_str.replace("False", "false")
            arguments_str = arguments_str.replace("None", "null")

            properties = json.loads(arguments_str)
        elif isinstance(arguments_str, dict):
            # Already a dict
            properties = arguments_str
        else:
            properties = {}

        return {"fn_name": fn_name, "properties": properties}

    except json.JSONDecodeError as e:
        return {"error": f"JSON parsing error: {e}"}
    except Exception as e:
        return {"error": str(e)}


def format_function_call(fn_name: str, arguments: dict[str, Any]) -> str:
    """Format a function call for model output.

    :param fn_name: Function name
    :param arguments: Function arguments dict
    :return: Formatted function call string
    """
    # Convert arguments to JSON string (Python-style for training data compatibility)
    args_str = str(arguments).replace('"', "'")

    function_call = {"name": fn_name, "arguments": args_str}

    return f'<functioncall> {json.dumps(function_call)} <|im_end|><|endoftext|>'
