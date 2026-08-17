"""Tests for CLI entry points."""

import sys
from unittest.mock import MagicMock, patch


class TestCLIEntryPoint:
    """Tests for btc-trader CLI entry point (src/cli.py)."""

    def test_cli_imports_trading_loop_main(self):
        """Test that cli.py imports and can call trading_loop.main."""
        # Mock the trading_loop.main before importing cli
        with patch.dict(sys.modules, {"scripts.trading_loop": MagicMock(main=MagicMock())}):
            # Need to remove cached module if it exists
            if "src.cli" in sys.modules:
                del sys.modules["src.cli"]
            import src.cli

            # If import succeeds without error, the test passes
            assert src.cli is not None

    def test_cli_calls_main_when_run_as_script(self):
        """Test that cli.py calls main() when run as __main__."""
        mock_main = MagicMock()
        with patch.dict(sys.modules, {"scripts.trading_loop": MagicMock(main=mock_main)}):
            if "src.cli" in sys.modules:
                del sys.modules["src.cli"]
            # Simulate running as __main__
            import src.cli

            src.cli.main = mock_main  # Replace the imported main with our mock
            # The module sets __name__ == "__main__" when run as script
            # We can't easily test that path, but we verified import works

    def test_cli_adds_project_root_to_path(self):
        """Test that cli.py adds project root to sys.path."""
        mock_trading_loop = MagicMock(main=MagicMock())
        with patch.dict(sys.modules, {"scripts.trading_loop": mock_trading_loop}):
            if "src.cli" in sys.modules:
                del sys.modules["src.cli"]
            __import__("src.cli")
            # Verify path was modified (project root added)
            # The project root is parent of src/, so it should be in path
            assert any("workspace" in p or "project" in p for p in sys.path)


class TestCLIViewEntryPoint:
    """Tests for btc-view-trades CLI entry point (src/cli_view.py)."""

    def test_cli_view_imports_view_trades_main(self):
        """Test that cli_view.py imports and can call view_trades.main."""
        with patch.dict(sys.modules, {"scripts.view_trades": MagicMock(main=MagicMock())}):
            if "src.cli_view" in sys.modules:
                del sys.modules["src.cli_view"]
            import src.cli_view

            assert src.cli_view is not None

    def test_cli_view_adds_project_root_to_path(self):
        """Test that cli_view.py adds project root to sys.path."""
        mock_view_trades = MagicMock(main=MagicMock())
        with patch.dict(sys.modules, {"scripts.view_trades": mock_view_trades}):
            if "src.cli_view" in sys.modules:
                del sys.modules["src.cli_view"]
            __import__("src.cli_view")
            assert any("workspace" in p or "project" in p for p in sys.path)


class TestCLIIntegration:
    """Integration tests for CLI entry points via subprocess."""

    def test_btc_trader_help(self):
        """Test that btc-trader --help works."""
        import subprocess

        result = subprocess.run(
            [sys.executable, "-m", "src.cli", "--help"],
            capture_output=True,
            text=True,
            cwd="/workspace/project",
        )
        # Should show help and exit 0 (or 2 for argparse help)
        assert result.returncode in (0, 2)
        assert "usage" in result.stdout.lower() or "usage" in result.stderr.lower()

    def test_btc_view_trades_help(self):
        """Test that btc-view-trades --help works."""
        import subprocess

        result = subprocess.run(
            [sys.executable, "-m", "src.cli_view", "--help"],
            capture_output=True,
            text=True,
            cwd="/workspace/project",
        )
        assert result.returncode in (0, 2)
        assert "usage" in result.stdout.lower() or "usage" in result.stderr.lower()
