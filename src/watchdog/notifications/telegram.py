from __future__ import annotations

import logging
import os
from pathlib import Path

import httpx

LOGGER = logging.getLogger(__name__)


class TelegramForbiddenError(RuntimeError):
    """Telegram refused delivery; check the bot's access to the destination."""


_FORBIDDEN = (
    "Telegram summary NOT DELIVERED (HTTP 403). Verify bot membership, unblock the bot, "
    "and check TELEGRAM_CHAT_ID / TELEGRAM_BOT_TOKEN. No message was sent."
)


def send_telegram(message: str, token: str | None, chat_id: str | None) -> None:
    if not token or not chat_id:
        LOGGER.debug("Telegram disabled — TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set")
        return
    r = httpx.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message, "disable_web_page_preview": True},
        timeout=12.0,
    )
    if r.status_code == 403:
        raise TelegramForbiddenError(_FORBIDDEN)
    r.raise_for_status()


def send_report(message: str, token: str | None, chat_id: str | None) -> bool:
    """Return delivery status; scheduled report permission errors are degraded, not sent.

    Only the scheduled summary commands use this policy. Manual tests and other
    errors still fail. Never put report content or credentials in the CI warning.
    """
    if not token or not chat_id:
        LOGGER.warning("Telegram summary NOT DELIVERED: Telegram is not configured.")
        return False
    try:
        send_telegram(message, token, chat_id)
    except TelegramForbiddenError:
        if os.getenv("GITHUB_ACTIONS") != "true" or os.getenv("GITHUB_EVENT_NAME") != "schedule":
            raise
        LOGGER.warning(_FORBIDDEN)
        print(f"::warning title=Telegram delivery degraded::{_FORBIDDEN}", flush=True)
        summary_path = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_path:
            try:
                with Path(summary_path).open("a", encoding="utf-8") as summary:
                    summary.write(f"\n### Telegram delivery degraded\n\n{_FORBIDDEN}\n")
            except OSError:
                LOGGER.warning("Could not write GitHub job summary; see delivery warning.")
        return False
    return True
