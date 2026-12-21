import subprocess
import sys

import pytest
import yt_dlp

from baberu import cli
from baberu.tools import ytdlp_update


def _failing_download(args):
    raise yt_dlp.utils.DownloadError("ERROR: unable to download video data: HTTP Error 403: Forbidden")


@pytest.fixture
def failed_download(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["baberu", "https://www.youtube.com/watch?v=AhfOAk6iHoM", "-y"])
    monkeypatch.setattr(cli, "_run", _failing_download)
    monkeypatch.setattr(cli.dotenv, "load_dotenv", lambda: None)
    monkeypatch.delenv(cli._YTDLP_UPDATED, raising=False)
    reruns = []

    def fake_run(command, env):
        reruns.append((command, env))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    return reruns


def test_failed_download_updates_and_runs_again(monkeypatch, failed_download):
    monkeypatch.setattr(ytdlp_update, "update", lambda: True)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    [(command, env)] = failed_download
    assert command == [sys.executable, "-m", "baberu", "https://www.youtube.com/watch?v=AhfOAk6iHoM", "-y"]
    assert env[cli._YTDLP_UPDATED] == "1"


def test_failed_download_with_nothing_newer_reports_the_error(monkeypatch, failed_download, capsys):
    monkeypatch.setattr(ytdlp_update, "update", lambda: False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert failed_download == []
    assert "HTTP Error 403" in capsys.readouterr().err


def test_failed_download_after_an_update_does_not_update_again(monkeypatch, failed_download):
    monkeypatch.setenv(cli._YTDLP_UPDATED, "1")
    monkeypatch.setattr(ytdlp_update, "update", lambda: pytest.fail("updated twice"))
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert failed_download == []


@pytest.mark.parametrize("returncode, versions, expected", [
    (0, [("1", "1"), ("2", "1")], True),
    (0, [("1", "1"), ("1", "1")], False),
    (1, [("1", "1"), ("2", "1")], False),
])
def test_update_reports_whether_a_version_changed(monkeypatch, returncode, versions, expected):
    monkeypatch.setattr(ytdlp_update, "installed_versions", lambda: versions.pop(0))
    monkeypatch.setattr(ytdlp_update.subprocess, "run",
                        lambda command, **kwargs: subprocess.CompletedProcess(command, returncode, "", "boom"))
    assert ytdlp_update.update() is expected
