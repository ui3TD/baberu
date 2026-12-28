"""Spaces new NekoCap captions apart, across every baberu process on this computer.

NekoCap refuses a new caption within 5 minutes of the account's last one. The
time of the last submission is kept in baberu's state folder, beside a lock
file held by the process whose turn it is.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
import logging
import os
import time

import platformdirs

from baberu.constants import APP_NAME
from baberu.publish.nekocap import RateLimited
from baberu.tools.file_utils import atomic_write_text

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

RETRY_SEC = 30.0  # between attempts after NekoCap refuses one for coming too soon
LOCK_POLL_SEC = 1.0


def state_dir() -> Path:
    return Path(platformdirs.user_state_dir(APP_NAME, appauthor=False))


def submit_new(send: Callable[[], str], interval_sec: float) -> str:
    """Waits for this process's turn and for the interval to pass, then sends. Returns what `send` returns."""
    folder = state_dir()
    folder.mkdir(parents=True, exist_ok=True)
    last_file = folder / "nekocap_last_submission.txt"
    with _turn(folder / "nekocap.lock"):
        remaining = _remaining(last_file, interval_sec)
        if remaining > 0:
            until = time.strftime("%H:%M:%S", time.localtime(time.time() + remaining))
            logger.info(f"nekocap: waiting until {until} to upload (NekoCap's limit between new captions)")
            time.sleep(remaining)
        result = retry_when_limited(send, interval_sec)
        atomic_write_text(last_file, str(time.time()))
        return result


def retry_when_limited(send: Callable[[], str], interval_sec: float) -> str:
    """Sends, trying again for up to one interval while NekoCap says it is too soon."""
    deadline = time.time() + interval_sec
    announced = False
    while True:
        try:
            return send()
        except RateLimited:
            if time.time() >= deadline:
                raise
        if not announced:
            logger.info(f"nekocap: too soon after your last caption; trying again every {RETRY_SEC:.0f} s")
            announced = True
        time.sleep(RETRY_SEC)


def _remaining(last_file: Path, interval_sec: float) -> float:
    """Seconds until the next new caption is allowed, from 0 to the whole interval."""
    try:
        last = float(last_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0
    return min(max(last + interval_sec - time.time(), 0.0), interval_sec)


@contextmanager
def _turn(lock_file: Path) -> Iterator[None]:
    """Holds the lock file, waiting while another process has it. The system frees it if the process dies."""
    with open(lock_file, "a+b") as file:
        announced = False
        while not _try_lock(file):
            if not announced:
                logger.info("nekocap: waiting for another baberu upload to finish")
                announced = True
            time.sleep(LOCK_POLL_SEC)
        try:
            yield
        finally:
            _unlock(file)


def _try_lock(file: BinaryIO) -> bool:
    try:
        if os.name == "nt":
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(file: BinaryIO) -> None:
    if os.name == "nt":
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(file, fcntl.LOCK_UN)
