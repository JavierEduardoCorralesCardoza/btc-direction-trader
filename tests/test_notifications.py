"""Tests for the notification system."""

import time
from unittest.mock import Mock, patch

from src.notifications import (
    NotificationEvent,
    NotificationManager,
    get_notification_manager,
    notify_cycle_complete,
    notify_pnl_update,
    notify_trade_placed,
)


class TestNotificationEvent:
    """Test NotificationEvent dataclass."""

    def test_notification_event_creation(self) -> None:
        """Test creating a NotificationEvent."""
        event = NotificationEvent(
            event_type="TEST_EVENT",
            timestamp="2026-01-01 00:00:00 UTC",
            details={"key": "value"},
        )
        assert event.event_type == "TEST_EVENT"
        assert event.timestamp == "2026-01-01 00:00:00 UTC"
        assert event.details == {"key": "value"}


class TestNotificationManager:
    """Test NotificationManager class."""

    def test_init_with_default_config(self) -> None:
        """Test initialization with default config (disabled)."""
        manager = NotificationManager(config={})
        assert manager.enabled is False
        assert manager.webhook_url == ""
        assert manager.events_config == {}
        assert manager.template == ""

    def test_init_with_enabled_config(self) -> None:
        """Test initialization with enabled config."""
        config = {
            "enabled": True,
            "webhook_url": "https://discord.com/api/webhooks/test",
            "events": {"trade_placed": True, "pnl_update": False},
            "template": "Test: {event} at {timestamp}",
        }
        manager = NotificationManager(config=config)
        assert manager.enabled is True
        assert manager.webhook_url == "https://discord.com/api/webhooks/test"
        assert manager.events_config == {"trade_placed": True, "pnl_update": False}
        assert manager.template == "Test: {event} at {timestamp}"

    def test_is_event_enabled_when_disabled(self) -> None:
        """Test is_event_enabled returns False when both webhook and console disabled."""
        manager = NotificationManager(
            config={"enabled": False, "console_enabled": False, "events": {"trade_placed": True}}
        )
        assert manager.is_event_enabled("trade_placed") is False

    def test_is_event_enabled_when_console_enabled_only(self) -> None:
        """Test is_event_enabled returns True when console enabled but webhook disabled."""
        manager = NotificationManager(
            config={"enabled": False, "console_enabled": True, "events": {"trade_placed": True}}
        )
        assert manager.is_event_enabled("trade_placed") is True

    def test_is_event_enabled_when_event_not_configured(self) -> None:
        """Test is_event_enabled returns False for unconfigured event."""
        manager = NotificationManager(config={"enabled": True, "events": {}})
        assert manager.is_event_enabled("trade_placed") is False

    def test_is_event_enabled_when_event_false(self) -> None:
        """Test is_event_enabled returns False when event explicitly disabled."""
        manager = NotificationManager(config={"enabled": True, "events": {"trade_placed": False}})
        assert manager.is_event_enabled("trade_placed") is False

    def test_is_event_enabled_when_event_true(self) -> None:
        """Test is_event_enabled returns True when event enabled."""
        manager = NotificationManager(config={"enabled": True, "events": {"trade_placed": True}})
        assert manager.is_event_enabled("trade_placed") is True

    def test_format_message(self) -> None:
        """Test message formatting with template."""
        config = {
            "enabled": True,
            "template": "Event: {event} | Time: {timestamp} | Details: {details}",
        }
        manager = NotificationManager(config=config)
        event = NotificationEvent(
            event_type="TRADE_PLACED",
            timestamp="2026-01-01 12:00:00 UTC",
            details={"market": "BTC", "side": "YES", "size": 100},
        )
        message = manager.format_message(event)
        assert "Event: TRADE_PLACED" in message
        assert "Time: 2026-01-01 12:00:00 UTC" in message
        assert "BTC" in message
        assert "YES" in message
        assert "100" in message

    def test_format_message_with_empty_template(self) -> None:
        """Test message formatting with empty template returns empty string."""
        config = {"enabled": True, "template": ""}
        manager = NotificationManager(config=config)
        event = NotificationEvent(
            event_type="TEST",
            timestamp="2026-01-01 12:00:00 UTC",
            details={"key": "value"},
        )
        message = manager.format_message(event)
        # Empty template results in empty string
        assert message == ""

    @patch("src.notifications.requests.Session.post")
    def test_send_webhook_success(self, mock_post: Mock) -> None:
        """Test successful webhook send."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        config = {
            "enabled": True,
            "webhook_url": "https://discord.com/api/webhooks/test",
        }
        manager = NotificationManager(config=config)
        result = manager.send_webhook("Test message")

        assert result is True
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[1]["json"] == {"content": "Test message"}

    @patch("src.notifications.requests.Session.post")
    def test_send_webhook_failure(self, mock_post: Mock) -> None:
        """Test webhook send failure handling."""
        import requests

        mock_post.side_effect = requests.RequestException("Connection error")

        config = {
            "enabled": True,
            "webhook_url": "https://discord.com/api/webhooks/test",
        }
        manager = NotificationManager(config=config)
        result = manager.send_webhook("Test message")

        assert result is False

    @patch("src.notifications.requests.Session.post")
    def test_send_webhook_no_url(self, mock_post: Mock) -> None:
        """Test send_webhook returns False when no URL configured."""
        config = {"enabled": True, "webhook_url": ""}
        manager = NotificationManager(config=config)
        result = manager.send_webhook("Test message")

        assert result is False
        mock_post.assert_not_called()

    @patch.object(NotificationManager, "send_webhook")
    def test_notify_trade_placed_enabled(self, mock_send_webhook: Mock) -> None:
        """Test notify_trade_placed when event enabled."""
        mock_send_webhook.return_value = True
        config = {
            "enabled": True,
            "events": {"trade_placed": True},
            "webhook_url": "https://test.com",
            "template": "Event: {event} | Details: {details}",
        }
        manager = NotificationManager(config=config)
        trade_data = {"market_id": "123", "side": "YES", "price": 0.55, "size": 100}
        result = manager.notify_trade_placed(trade_data)

        assert result is True
        mock_send_webhook.assert_called_once()
        call_args = mock_send_webhook.call_args[0][0]
        assert "TRADE_PLACED" in call_args
        assert "123" in call_args
        assert "YES" in call_args

    def test_notify_trade_placed_disabled(self) -> None:
        """Test notify_trade_placed when event disabled."""
        config = {"enabled": True, "events": {"trade_placed": False}}
        manager = NotificationManager(config=config)
        result = manager.notify_trade_placed({})

        assert result is False

    def test_notify_trade_placed_console_only(self) -> None:
        """Test notify_trade_placed when console enabled but webhook disabled."""
        config = {
            "enabled": False,
            "console_enabled": True,
            "events": {"trade_placed": True},
        }
        manager = NotificationManager(config=config)
        trade_data = {"market_id": "123", "side": "YES", "price": 0.55, "size": 100}
        result = manager.notify_trade_placed(trade_data)

        assert result is True

    def test_notify_trade_placed_webhook_only(self) -> None:
        """Test notify_trade_placed when webhook enabled but console disabled."""
        config = {
            "enabled": True,
            "console_enabled": False,
            "events": {"trade_placed": True},
            "webhook_url": "https://test.com",
        }
        manager = NotificationManager(config=config)
        with patch.object(manager, "send_webhook", return_value=True) as mock_send:
            trade_data = {"market_id": "123", "side": "YES", "price": 0.55, "size": 100}
            result = manager.notify_trade_placed(trade_data)

            assert result is True
            mock_send.assert_called_once()

    def test_log_console_returns_early_when_disabled(self) -> None:
        """Test _log_console returns early when console_enabled is False."""
        config = {"console_enabled": False}
        manager = NotificationManager(config=config)
        event = NotificationEvent(
            event_type="TEST",
            timestamp="2026-01-01 12:00:00 UTC",
            details={"key": "value"},
        )
        # Should not raise, just return early
        manager._log_console(event)

    @patch.object(NotificationManager, "send_webhook")
    def test_notify_pnl_update_enabled(self, mock_send_webhook: Mock) -> None:
        """Test notify_pnl_update when event enabled."""
        mock_send_webhook.return_value = True
        config = {
            "enabled": True,
            "events": {"pnl_update": True},
            "webhook_url": "https://test.com",
        }
        manager = NotificationManager(config=config)
        pnl_data = {"total_pnl": 150.0, "realized": 100.0, "unrealized": 50.0}
        result = manager.notify_pnl_update(pnl_data)

        assert result is True
        mock_send_webhook.assert_called_once()

    def test_notify_pnl_update_disabled(self) -> None:
        """Test notify_pnl_update when event disabled."""
        config = {"enabled": True, "events": {"pnl_update": False}}
        manager = NotificationManager(config=config)
        result = manager.notify_pnl_update({})

        assert result is False

    def test_notify_pnl_update_console_only(self) -> None:
        """Test notify_pnl_update when console enabled but webhook disabled."""
        config = {
            "enabled": False,
            "console_enabled": True,
            "events": {"pnl_update": True},
        }
        manager = NotificationManager(config=config)
        pnl_data = {"total_pnl": 150.0, "realized": 100.0, "unrealized": 50.0}
        result = manager.notify_pnl_update(pnl_data)

        assert result is True

    @patch.object(NotificationManager, "send_webhook")
    def test_notify_cycle_complete_enabled(self, mock_send_webhook: Mock) -> None:
        """Test notify_cycle_complete when event enabled."""
        mock_send_webhook.return_value = True
        config = {
            "enabled": True,
            "events": {"cycle_complete": True},
            "webhook_url": "https://test.com",
        }
        manager = NotificationManager(config=config)
        cycle_data = {"trades_placed": 2, "markets_scanned": 5}
        result = manager.notify_cycle_complete(cycle_data)

        assert result is True
        mock_send_webhook.assert_called_once()

    def test_notify_cycle_complete_disabled(self) -> None:
        """Test notify_cycle_complete when event disabled."""
        config = {"enabled": True, "events": {"cycle_complete": False}}
        manager = NotificationManager(config=config)
        result = manager.notify_cycle_complete({})

        assert result is False

    def test_notify_cycle_complete_console_only(self) -> None:
        """Test notify_cycle_complete when console enabled but webhook disabled."""
        config = {
            "enabled": False,
            "console_enabled": True,
            "events": {"cycle_complete": True},
        }
        manager = NotificationManager(config=config)
        cycle_data = {"trades_placed": 2, "markets_scanned": 5}
        result = manager.notify_cycle_complete(cycle_data)

        assert result is True


class TestGlobalNotificationManager:
    """Test global notification manager functions."""

    def test_get_notification_manager_singleton(self) -> None:
        """Test get_notification_manager returns singleton."""
        # Reset global
        import src.notifications as notifications_module

        notifications_module._notification_manager = None

        manager1 = get_notification_manager()
        manager2 = get_notification_manager()
        assert manager1 is manager2

    @patch("src.notifications.get_notification_manager")
    def test_notify_trade_placed_convenience(self, mock_get_manager: Mock) -> None:
        """Test notify_trade_placed convenience function."""
        mock_manager = Mock()
        mock_manager.notify_trade_placed.return_value = True
        mock_get_manager.return_value = mock_manager

        result = notify_trade_placed({"test": "data"})

        assert result is True
        mock_manager.notify_trade_placed.assert_called_once_with({"test": "data"})

    @patch("src.notifications.get_notification_manager")
    def test_notify_pnl_update_convenience(self, mock_get_manager: Mock) -> None:
        """Test notify_pnl_update convenience function."""
        mock_manager = Mock()
        mock_manager.notify_pnl_update.return_value = True
        mock_get_manager.return_value = mock_manager

        result = notify_pnl_update({"pnl": 100})

        assert result is True
        mock_manager.notify_pnl_update.assert_called_once_with({"pnl": 100})

    @patch("src.notifications.get_notification_manager")
    def test_notify_cycle_complete_convenience(self, mock_get_manager: Mock) -> None:
        """Test notify_cycle_complete convenience function."""
        mock_manager = Mock()
        mock_manager.notify_cycle_complete.return_value = True
        mock_get_manager.return_value = mock_manager

        result = notify_cycle_complete({"cycle": 1})

        assert result is True
        mock_manager.notify_cycle_complete.assert_called_once_with({"cycle": 1})


class TestNotificationManagerIntegration:
    """Integration tests for NotificationManager with real config."""

    def test_manager_with_config_yaml_structure(self) -> None:
        """Test manager works with config structure matching config.yaml."""
        config = {
            "enabled": True,
            "webhook_url": "https://discord.com/api/webhooks/test",
            "events": {
                "trade_placed": True,
                "pnl_update": True,
                "cycle_complete": False,
            },
            "template": "**Alert**\nEvent: {event}\nTime: {timestamp}\n{details}",
        }
        manager = NotificationManager(config=config)

        # Test all event types
        assert manager.is_event_enabled("trade_placed") is True
        assert manager.is_event_enabled("pnl_update") is True
        assert manager.is_event_enabled("cycle_complete") is False

        # Test message formatting
        event = NotificationEvent(
            event_type="TRADE_PLACED",
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            details={"market": "BTC-123", "side": "YES", "edge_bps": 75},
        )
        message = manager.format_message(event)
        assert "**Alert**" in message
        assert "TRADE_PLACED" in message
        assert "BTC-123" in message
        assert "75" in message
