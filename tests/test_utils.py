"""Tests for utility functions."""

import pytest

from fc_finetune.utils import format_function_call, parse_function_call


class TestParseFunctionCall:
    """Tests for parse_function_call function."""

    def test_parse_valid_function_call(self) -> None:
        """Test parsing a valid function call response."""
        response = (
            '<|im_start|>assistant\n'
            '<functioncall> {"name": "set_temperature", "arguments": '
            '"{\'temperature\': 22, \'area\': [\'driver\']}"} <|im_end|><|endoftext|>'
        )

        result = parse_function_call(response)

        assert "error" not in result
        assert result["fn_name"] == "set_temperature"
        assert result["properties"]["temperature"] == 22
        assert result["properties"]["area"] == ["driver"]

    def test_parse_simple_arguments(self) -> None:
        """Test parsing function call with simple arguments."""
        response = (
            '<functioncall> {"name": "toggle_headlights", "arguments": '
            '"{\'light_state\': \'on\'}"} <|im_end|>'
        )

        result = parse_function_call(response)

        assert result["fn_name"] == "toggle_headlights"
        assert result["properties"]["light_state"] == "on"

    def test_parse_boolean_arguments(self) -> None:
        """Test parsing function call with boolean arguments."""
        response = (
            '<functioncall> {"name": "check_battery_health", "arguments": '
            '"{\'include_history\': True}"} <|im_end|>'
        )

        result = parse_function_call(response)

        assert result["fn_name"] == "check_battery_health"
        assert result["properties"]["include_history"] is True

    def test_parse_empty_arguments(self) -> None:
        """Test parsing function call with empty arguments."""
        response = '<functioncall> {"name": "start_engine", "arguments": "{}"} <|im_end|>'

        result = parse_function_call(response)

        assert result["fn_name"] == "start_engine"
        assert result["properties"] == {}

    def test_parse_missing_start_delimiter(self) -> None:
        """Test error when start delimiter is missing."""
        response = '{"name": "set_temperature"} <|im_end|>'

        result = parse_function_call(response)

        assert "error" in result
        assert "Start delimiter" in result["error"]

    def test_parse_missing_end_delimiter(self) -> None:
        """Test error when end delimiter is missing."""
        response = '<functioncall> {"name": "set_temperature"}'

        result = parse_function_call(response)

        assert "error" in result
        assert "End delimiter" in result["error"]

    def test_parse_invalid_json(self) -> None:
        """Test error on invalid JSON."""
        response = "<functioncall> {invalid json} <|im_end|>"

        result = parse_function_call(response)

        assert "error" in result
        assert "JSON" in result["error"] or "error" in result["error"].lower()

    def test_parse_missing_function_name(self) -> None:
        """Test error when function name is missing."""
        response = '<functioncall> {"arguments": "{}"} <|im_end|>'

        result = parse_function_call(response)

        assert "error" in result
        assert "name" in result["error"].lower()

    def test_parse_dict_arguments(self) -> None:
        """Test parsing when arguments is already a dict (not string)."""
        response = (
            '<functioncall> {"name": "set_temperature", "arguments": '
            '{"temperature": 25}} <|im_end|>'
        )

        result = parse_function_call(response)

        assert result["fn_name"] == "set_temperature"
        assert result["properties"]["temperature"] == 25


class TestFormatFunctionCall:
    """Tests for format_function_call function."""

    def test_format_simple_call(self) -> None:
        """Test formatting a simple function call."""
        result = format_function_call("toggle_headlights", {"light_state": "on"})

        assert "<functioncall>" in result
        assert "toggle_headlights" in result
        assert "<|im_end|>" in result
        assert "<|endoftext|>" in result

    def test_format_with_array(self) -> None:
        """Test formatting function call with array argument."""
        result = format_function_call(
            "set_temperature",
            {"temperature": 22, "area": ["driver", "front-passenger"]},
        )

        assert "set_temperature" in result
        assert "temperature" in result
        assert "area" in result

    def test_roundtrip(self) -> None:
        """Test that format and parse are inverse operations."""
        fn_name = "set_temperature"
        arguments = {"temperature": 22, "area": ["driver"]}

        formatted = format_function_call(fn_name, arguments)
        parsed = parse_function_call(formatted)

        assert parsed["fn_name"] == fn_name
        assert parsed["properties"]["temperature"] == 22
        assert parsed["properties"]["area"] == ["driver"]
