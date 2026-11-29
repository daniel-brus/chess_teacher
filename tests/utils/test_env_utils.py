"""Unit tests for env_utils."""

import os

import pytest

from chess_teacher.utils import env_utils


class TestGetEnvVariable:
    """Tests for get_env_variable function."""

    def test_get_env_variable_returns_value(self, monkeypatch):
        """Test that get_env_variable returns value from environment."""
        monkeypatch.setenv("TEST_VAR", "test_value")
        result = env_utils.get_env_variable("TEST_VAR")
        assert result == "test_value"

    def test_get_env_variable_raises_when_missing(self):
        """Test that get_env_variable raises ValueError when variable is missing."""
        # Make sure the variable doesn't exist
        os.environ.pop("NONEXISTENT_VAR", None)

        with pytest.raises(ValueError) as exc_info:
            env_utils.get_env_variable("NONEXISTENT_VAR")

        assert "Missing required environment variable: NONEXISTENT_VAR" in str(exc_info.value)

    def test_get_env_variable_uses_default(self, monkeypatch):
        """Test that get_env_variable uses default value when variable not set."""
        monkeypatch.delenv("TEST_VAR_WITH_DEFAULT", raising=False)
        result = env_utils.get_env_variable("TEST_VAR_WITH_DEFAULT", default="default_value")
        assert result == "default_value"

    def test_get_env_variable_preserves_env_var_with_spaces(self, monkeypatch):
        """Test that environment variables with spaces are preserved."""
        monkeypatch.setenv("VAR_WITH_SPACES", "value with spaces")
        result = env_utils.get_env_variable("VAR_WITH_SPACES")
        assert result == "value with spaces"

    def test_get_env_variable_preserves_multiline_env_var(self, monkeypatch):
        """Test that environment variables with newlines are preserved."""
        multiline_value = "line1\nline2\nline3"
        monkeypatch.setenv("MULTILINE_VAR", multiline_value)
        result = env_utils.get_env_variable("MULTILINE_VAR")
        assert result == multiline_value


class TestGetHostname:
    """Tests for get_hostname function."""

    def test_get_hostname_returns_value(self, monkeypatch):
        monkeypatch.setenv("HOSTNAME", "my-pod")
        assert env_utils.get_hostname() == "my-pod"

    def test_get_hostname_returns_none_when_missing(self, monkeypatch):
        monkeypatch.delenv("HOSTNAME", raising=False)
        assert env_utils.get_hostname() is None


class TestGetAppPort:
    def test_get_app_port_raises_when_missing(self, monkeypatch):
        monkeypatch.delenv("APP_PORT", raising=False)
        with pytest.raises(ValueError, match="APP_PORT"):
            env_utils.get_app_port()

    def test_get_app_port_reads_env(self, monkeypatch):
        monkeypatch.setenv("APP_PORT", "8502")
        assert env_utils.get_app_port() == "8502"


class TestGetStockfishPath:
    def test_explicit_file_wins(self, monkeypatch, tmp_path):
        binary = tmp_path / "stockfish"
        binary.write_text("", encoding="utf-8")
        monkeypatch.setenv("STOCKFISH_PATH", str(binary))
        assert env_utils.get_stockfish_path() == str(binary)

    def test_missing_explicit_path_falls_back_to_the_name(self, monkeypatch):
        monkeypatch.setenv("STOCKFISH_PATH", "not-a-real-stockfish-binary")
        monkeypatch.setattr(env_utils.shutil, "which", lambda _name: None)
        assert env_utils.get_stockfish_path() == "stockfish"

    def test_path_lookup_is_used_when_unset(self, monkeypatch):
        monkeypatch.delenv("STOCKFISH_PATH", raising=False)
        monkeypatch.setattr(env_utils.shutil, "which", lambda _name: "/usr/games/stockfish")
        assert env_utils.get_stockfish_path() == "/usr/games/stockfish"


class TestOptionalEnvironment:
    def test_empty_optional_value_uses_the_default(self, monkeypatch):
        monkeypatch.setenv("OPTIONAL_BLANK", "   ")
        assert (
            env_utils.get_optional_env_variable("OPTIONAL_BLANK", default="fallback") == "fallback"
        )

    def test_environment_name_is_optional(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "dev_local")
        assert env_utils.get_environment() == "dev_local"
        monkeypatch.delenv("ENVIRONMENT", raising=False)
        assert env_utils.get_environment() is None
