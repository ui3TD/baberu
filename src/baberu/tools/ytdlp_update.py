"""Updates yt-dlp and its challenge solver scripts in the running Python environment."""
from importlib import metadata
import logging
import shutil
import subprocess
import sys

logger = logging.getLogger(__name__)

PACKAGES = ("yt-dlp", "yt-dlp-ejs")


def installed_versions() -> tuple[str | None, ...]:
    """The installed version of each package in PACKAGES, None for one not installed."""
    versions: list[str | None] = []
    for name in PACKAGES:
        try:
            versions.append(metadata.version(name))
        except metadata.PackageNotFoundError:
            versions.append(None)
    return tuple(versions)


def _install_command() -> list[str]:
    """uv's install command for this interpreter, or pip's when uv is not on PATH."""
    requirements = ["yt-dlp[default]", "yt-dlp-ejs"]
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", sys.executable, "--upgrade", *requirements]
    return [sys.executable, "-m", "pip", "install", "--upgrade", *requirements]


def update() -> bool:
    """Installs the newest yt-dlp and yt-dlp-ejs. Returns True when either version changed."""
    before = installed_versions()
    result = subprocess.run(_install_command(), capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"yt-dlp update failed: {(result.stderr or result.stdout).strip()}")
        return False
    after = installed_versions()
    if after != before:
        logger.info(f"yt-dlp updated: {_describe(before)} -> {_describe(after)}")
    return after != before


def _describe(versions: tuple[str | None, ...]) -> str:
    return ", ".join(f"{name} {version}" for name, version in zip(PACKAGES, versions))
