"""
Tests for config.py - Configuration loading and management.
"""

import os
import tempfile
from unittest.mock import patch

import pytest
import yaml

from src.config import (
    _deep_merge,
    get_config,
    load_config,
    reload_config,
)


class TestDeepMerge:
    """Tests for _deep_merge function."""

    def test_deep_merge_basic(self):
        """Test basic deep merge of two dictionaries."""
        base = {"a": 1, "b": {"c": 2}}
        override = {"b": {"d": 3}, "e": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": {"c": 2, "d": 3}, "e": 4}

    def test_deep_merge_override_nested(self):
        """Test override of nested dictionary values."""
        base = {"a": {"b": {"c": 1}}}
        override = {"a": {"b": {"c": 2, "d": 3}}}
        result = _deep_merge(base, override)
        assert result == {"a": {"b": {"c": 2, "d": 3}}}

    def test_deep_merge_empty_override(self):
        """Test merge with empty override."""
        base = {"a": 1, "b": {"c": 2}}
        override = {}
        result = _deep_merge(base, override)
        assert result == base

    def test_deep_merge_empty_base(self):
        """Test merge with empty base."""
        base = {}
        override = {"a": 1}
        result = _deep_merge(base, override)
        assert result == override

    def test_deep_merge_non_dict_override(self):
        """Test override with non-dict value replaces nested dict."""
        base = {"a": {"b": 1}}
        override = {"a": 2}
        result = _deep_merge(base, override)
        assert result == {"a": 2}


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_config_file_not_found_uses_defaults(self):
        """Test that missing config file falls back to defaults."""
        # Ensure we're not using cached config
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with patch("src.config.os.path.exists", return_value=False):
            config = load_config("/nonexistent/path.yaml")
            assert config["binance"]["symbol"] == "BTCUSDT"
            assert config["trading"]["scan_interval_seconds"] == 300

    def test_load_config_valid_file(self):
        """Test loading config from a valid YAML file."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(
                {
                    "binance": {"symbol": "ETHUSDT"},
                    "trading": {"scan_interval_seconds": 600},
                },
                f,
            )
            temp_path = f.name

        try:
            config = load_config(temp_path)
            assert config["binance"]["symbol"] == "ETHUSDT"
            assert config["trading"]["scan_interval_seconds"] == 600
            # Other values should come from defaults
            assert config["binance"]["klines_interval"] == "1m"
        finally:
            os.unlink(temp_path)

    def test_load_config_invalid_yaml_uses_defaults(self):
        """Test that invalid YAML falls back to defaults."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("invalid: yaml: content: [")
            temp_path = f.name

        try:
            with patch("src.config.logger") as mock_logger:
                config = load_config(temp_path)
                mock_logger.error.assert_called()
                assert config["binance"]["symbol"] == "BTCUSDT"
        finally:
            os.unlink(temp_path)

    def test_load_config_caches_result(self):
        """Test that config is cached on subsequent calls."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with patch("src.config.os.path.exists", return_value=False):
            config1 = load_config("test.yaml")
            config2 = load_config("test.yaml")
            assert config1 is config2  # Same object reference


class TestGetConfig:
    """Tests for get_config function."""

    def test_get_config_full(self):
        """Test getting full config."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with patch("src.config.os.path.exists", return_value=False):
            config = get_config()
            assert "binance" in config
            assert "trading" in config
            assert "predictor" in config

    def test_get_config_section(self):
        """Test getting specific section."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with patch("src.config.os.path.exists", return_value=False):
            binance_config = get_config("binance")
            assert binance_config["symbol"] == "BTCUSDT"
            assert binance_config["klines_interval"] == "1m"

    def test_get_config_nonexistent_section(self):
        """Test getting nonexistent section returns empty dict."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with patch("src.config.os.path.exists", return_value=False):
            result = get_config("nonexistent")
            assert result == {}


class TestReloadConfig:
    """Tests for reload_config function."""

    def test_reload_config_forces_reload(self):
        """Test that reload_config clears cache and reloads."""
        import src.config as config_module

        config_module._config = {"test": "cached"}
        config_module._config_path = "old.yaml"

        with patch("src.config.os.path.exists", return_value=False):
            config = reload_config("new.yaml")
            assert config["binance"]["symbol"] == "BTCUSDT"
            assert config_module._config is config


class TestConfigIntegration:
    """Integration tests for config module."""

    def test_load_config_with_partial_override(self):
        """Test that partial config file merges correctly with defaults."""
        import src.config as config_module

        config_module._config = None
        config_module._config_path = None

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(
                {
                    "trading": {
                        "scan_interval_seconds": 600,
                        "min_edge_bps": 100.0,
                    }
                },
                f,
            )
            temp_path = f.name

        try:
            config = load_config(temp_path)
            # Overridden values
            assert config["trading"]["scan_interval_seconds"] == 600
            assert config["trading"]["min_edge_bps"] == 100.0
            # Non-overridden values from defaults
            assert config["trading"]["pnl_update_interval_seconds"] == 3600
            assert config["trading"]["base_trade_size"] == 100.0
            # Other sections intact
            assert config["binance"]["symbol"] == "BTCUSDT"
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
