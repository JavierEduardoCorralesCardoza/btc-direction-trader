"""Notification system for trade alerts and PnL updates."""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import requests

sys.path.insert(0, os.path.dirname(__file__))

from config import get_config

logger = logging.getLogger(__name__)


@dataclass
class NotificationEvent:
    """Represents a notification event."""

    event_type: str
    timestamp: str
    details: dict[str, Any]


class NotificationManager:
    """Manages sending notifications via webhook and/or console."""

    def __init__(self, config: dict | None = None):
        if config is None:
            config = get_config().get("notifications", {})
        self.enabled: bool = config.get("enabled", False)
        self.webhook_url: str = config.get("webhook_url", "")
        self.events_config: dict[str, bool] = config.get("events", {})
        self.template: str = config.get("template", "")
        self.console_enabled: bool = config.get("console_enabled", True)
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    def is_event_enabled(self, event_type: str) -> bool:
        """Check if an event type should trigger a notification (webhook or console)."""
        # Console notifications work independently of webhook enabled flag
        console_ok = self.console_enabled and bool(self.events_config.get(event_type, False))
        webhook_ok = self.enabled and bool(self.events_config.get(event_type, False))
        return console_ok or webhook_ok

    def _should_send_webhook(self, event_type: str) -> bool:
        """Check if webhook should be sent for this event type."""
        return self.enabled and bool(self.events_config.get(event_type, False))

    def _should_log_console(self, event_type: str) -> bool:
        """Check if console logging should happen for this event type."""
        return self.console_enabled and bool(self.events_config.get(event_type, False))

    def format_message(self, event: NotificationEvent) -> str:
        """Format notification message using template."""
        details_str = json.dumps(event.details, indent=2, default=str)
        return str(
            self.template.format(
                event=event.event_type,
                timestamp=event.timestamp,
                details=details_str,
            )
        )

    def send_webhook(self, message: str) -> bool:
        """Send notification to webhook URL."""
        if not self.webhook_url:
            logger.warning("Webhook URL not configured, skipping notification")
            return False

        payload = {"content": message}  # Discord/Slack compatible format

        try:
            response = self._session.post(
                self.webhook_url,
                json=payload,
                timeout=10,
            )
            response.raise_for_status()
            logger.info(f"Notification sent successfully: {response.status_code}")
            return True
        except requests.RequestException as e:
            logger.error(f"Failed to send notification: {e}")
            return False

    def _log_console(self, event: NotificationEvent) -> None:
        """Log notification to console."""
        if not self.console_enabled:
            return
        details_str = json.dumps(event.details, indent=2, default=str)
        logger.info(
            f"NOTIFICATION [{event.event_type}] {event.timestamp}\n{details_str}"
        )

    def notify_trade_placed(self, trade_data: dict[str, Any]) -> bool:
        """Send notification when a trade is placed."""
        event_type = "trade_placed"
        if not self.is_event_enabled(event_type):
            return False

        event = NotificationEvent(
            event_type="TRADE_PLACED",
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            details=trade_data,
        )
        if self._should_log_console(event_type):
            self._log_console(event)
        if self._should_send_webhook(event_type):
            return self.send_webhook(self.format_message(event))
        return True

    def notify_pnl_update(self, pnl_data: dict[str, Any]) -> bool:
        """Send notification on PnL update."""
        event_type = "pnl_update"
        if not self.is_event_enabled(event_type):
            return False

        event = NotificationEvent(
            event_type="PNL_UPDATE",
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            details=pnl_data,
        )
        if self._should_log_console(event_type):
            self._log_console(event)
        if self._should_send_webhook(event_type):
            return self.send_webhook(self.format_message(event))
        return True

    def notify_cycle_complete(self, cycle_data: dict[str, Any]) -> bool:
        """Send notification when a trading cycle completes."""
        event_type = "cycle_complete"
        if not self.is_event_enabled(event_type):
            return False

        event = NotificationEvent(
            event_type="CYCLE_COMPLETE",
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            details=cycle_data,
        )
        if self._should_log_console(event_type):
            self._log_console(event)
        if self._should_send_webhook(event_type):
            return self.send_webhook(self.format_message(event))
        return True


# Global instance for easy access
_notification_manager: NotificationManager | None = None


def get_notification_manager() -> NotificationManager:
    """Get or create the global notification manager."""
    global _notification_manager
    if _notification_manager is None:
        _notification_manager = NotificationManager()
    return _notification_manager


def notify_trade_placed(trade_data: dict[str, Any]) -> bool:
    """Convenience function to notify trade placed."""
    return get_notification_manager().notify_trade_placed(trade_data)


def notify_pnl_update(pnl_data: dict[str, Any]) -> bool:
    """Convenience function to notify PnL update."""
    return get_notification_manager().notify_pnl_update(pnl_data)


def notify_cycle_complete(cycle_data: dict[str, Any]) -> bool:
    """Convenience function to notify cycle complete."""
    return get_notification_manager().notify_cycle_complete(cycle_data)
