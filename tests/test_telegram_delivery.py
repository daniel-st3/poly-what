import httpx
import pytest

from watchdog.notifications.telegram import TelegramForbiddenError, send_report, send_telegram


@pytest.fixture
def mock_telegram(monkeypatch):
    def configure(status):
        def post(url, **kwargs):
            return httpx.Response(status, request=httpx.Request("POST", url))

        monkeypatch.setattr(httpx, "post", post)

    return configure


def test_success(mock_telegram):
    mock_telegram(200)
    assert send_report("report", "test-token", "test-chat") is True


def test_scheduled_forbidden_is_explicit_degraded_status(mock_telegram, monkeypatch, tmp_path, capsys):
    mock_telegram(403)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert send_report("private-report", "test-token", "test-chat") is False
    output = capsys.readouterr().out + summary.read_text()
    assert "NOT DELIVERED" in output
    assert "test-token" not in output
    assert "test-chat" not in output
    assert "private-report" not in output


def test_manual_forbidden_still_fails(mock_telegram, monkeypatch):
    mock_telegram(403)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    with pytest.raises(TelegramForbiddenError, match="NOT DELIVERED"):
        send_report("report", "test-token", "test-chat")
    with pytest.raises(TelegramForbiddenError, match="NOT DELIVERED"):
        send_telegram("report", "test-token", "test-chat")


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_other_http_errors_still_fail(mock_telegram, monkeypatch, status):
    mock_telegram(status)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    with pytest.raises(httpx.HTTPStatusError):
        send_report("report", "test-token", "test-chat")


def test_missing_configuration_is_not_delivery(mock_telegram):
    mock_telegram(200)
    assert send_report("report", None, "test-chat") is False
