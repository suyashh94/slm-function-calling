"""Tests for function schemas."""

import pytest

from fc_finetune.schemas import (
    FUNCTION_NAMES,
    FUNCTION_SCHEMAS,
    get_parameter_details,
    get_schema,
)


class TestFunctionSchemas:
    """Tests for function schema definitions."""

    def test_schema_count(self) -> None:
        """Test that all 18 functions are defined."""
        assert len(FUNCTION_SCHEMAS) == 18

    def test_function_names_set(self) -> None:
        """Test that FUNCTION_NAMES matches schemas."""
        schema_names = {fn["name"] for fn in FUNCTION_SCHEMAS}
        assert FUNCTION_NAMES == schema_names

    def test_all_schemas_have_required_fields(self) -> None:
        """Test that all schemas have required fields."""
        for schema in FUNCTION_SCHEMAS:
            assert "name" in schema
            assert "description" in schema
            assert "parameters" in schema
            assert "type" in schema["parameters"]
            assert "properties" in schema["parameters"]

    def test_expected_functions_exist(self) -> None:
        """Test that expected functions are defined."""
        expected = [
            "set_temperature",
            "adjust_temperature",
            "set_fan_speed",
            "adjust_fan_speed",
            "adjust_seat",
            "control_window",
            "adjust_wiper_speed",
            "set_wiper_speed",
            "activate_defroster",
            "start_engine",
            "lock_doors",
            "play_music",
            "toggle_headlights",
            "set_navigation_destination",
            "control_ambient_lighting",
            "set_cruise_control",
            "check_battery_health",
            "toggle_sport_mode",
        ]

        for fn_name in expected:
            assert fn_name in FUNCTION_NAMES, f"Missing function: {fn_name}"


class TestGetSchema:
    """Tests for get_schema function."""

    def test_get_existing_schema(self) -> None:
        """Test getting an existing schema."""
        schema = get_schema("set_temperature")

        assert schema is not None
        assert schema["name"] == "set_temperature"
        assert "temperature" in schema["parameters"]["properties"]

    def test_get_nonexistent_schema(self) -> None:
        """Test getting a non-existent schema."""
        schema = get_schema("nonexistent_function")
        assert schema is None

    def test_schema_has_required_params(self) -> None:
        """Test that schema has required parameters defined."""
        schema = get_schema("set_temperature")

        assert schema is not None
        assert "required" in schema["parameters"]
        assert "temperature" in schema["parameters"]["required"]


class TestGetParameterDetails:
    """Tests for get_parameter_details function."""

    def test_get_existing_parameter(self) -> None:
        """Test getting details for an existing parameter."""
        details = get_parameter_details("set_temperature", "temperature")

        assert details is not None
        assert details["type"] == "number"
        assert "lower_bound" in details
        assert "upper_bound" in details

    def test_get_enum_parameter(self) -> None:
        """Test getting details for an enum parameter."""
        details = get_parameter_details("toggle_headlights", "light_state")

        assert details is not None
        assert "enum" in details
        assert "on" in details["enum"]
        assert "off" in details["enum"]

    def test_get_array_parameter(self) -> None:
        """Test getting details for an array parameter."""
        details = get_parameter_details("set_temperature", "area")

        assert details is not None
        assert "array" in details["type"]
        assert "enum" in details

    def test_get_nonexistent_parameter(self) -> None:
        """Test getting details for a non-existent parameter."""
        details = get_parameter_details("set_temperature", "nonexistent")
        assert details is None

    def test_get_parameter_from_nonexistent_function(self) -> None:
        """Test getting parameter from non-existent function."""
        details = get_parameter_details("nonexistent_function", "param")
        assert details is None


class TestSchemaProperties:
    """Tests for specific schema properties."""

    def test_temperature_bounds(self) -> None:
        """Test temperature parameter bounds."""
        details = get_parameter_details("set_temperature", "temperature")

        assert details is not None
        assert details["lower_bound"] == 1
        assert details["upper_bound"] == 80

    def test_volume_bounds(self) -> None:
        """Test volume parameter bounds."""
        details = get_parameter_details("play_music", "volume")

        assert details is not None
        assert details["lower_bound"] == 1
        assert details["upper_bound"] == 10

    def test_cruise_speed_bounds(self) -> None:
        """Test cruise control speed bounds."""
        details = get_parameter_details("set_cruise_control", "speed")

        assert details is not None
        assert details["lower_bound"] == 10
        assert details["upper_bound"] == 150

    def test_seat_positions(self) -> None:
        """Test seat position enum values."""
        details = get_parameter_details("adjust_seat", "position")

        assert details is not None
        expected_positions = ["forward", "backward", "up", "down", "tilt-forward", "tilt-backward"]
        for pos in expected_positions:
            assert pos in details["enum"]

    def test_area_zones(self) -> None:
        """Test area zone enum values."""
        details = get_parameter_details("set_temperature", "area")

        assert details is not None
        expected_zones = ["driver", "front-passenger", "rear-right", "rear-left"]
        for zone in expected_zones:
            assert zone in details["enum"]
