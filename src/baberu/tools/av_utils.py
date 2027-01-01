from collections.abc import Callable, Sequence
from typing import Any, Tuple
from pathlib import Path
import logging
import re
import shutil
import tempfile
from urllib.parse import parse_qs, urlparse

import yt_dlp
from yt_dlp.networking.exceptions import HTTPError
import ffmpeg

from baberu.tools.file_utils import FileKind, atomic_path, kind_of

logger = logging.getLogger(__name__)

# yt-dlp's usual naming, with the title capped at 120 bytes.
DOWNLOAD_NAME = "%(title).120B [%(id)s].%(ext)s"

# The browser whose YouTube login is used after a refusal.
LOGIN_BROWSER = "firefox"

def _download_options(directory: Path | None = None, max_height: int | None = None,
                      refused: Sequence[str] = (), browser: str | None = None) -> dict[str, Any]:
    """yt-dlp's options. With `max_height`, the best video at most that tall; with None, the smallest video.

    `refused` names YouTube clients whose streams are left out. `browser` names a browser to read cookies from.
    """
    allowed = "".join(f'[url!*="c={client}"]' for client in refused)
    video_format = (f'bestaudio{allowed}+bestvideo[height<={max_height}]{allowed}'
                    f'/best[height<={max_height}]{allowed}/best{allowed}'
                    if max_height else f'bestaudio{allowed}+worstvideo{allowed}/best{allowed}')
    options: dict[str, Any] = {
        'format': video_format,
        'outtmpl': DOWNLOAD_NAME,
        'retries': 500,
        'quiet': True,
        'no_warnings': False,
        'ignoreerrors': False,
        'logger': logger,
    }
    if directory:
        options['paths'] = {'home': str(directory)}
    if browser:
        options['cookiesfrombrowser'] = (browser,)
    return options


def _is_refusal(error: yt_dlp.utils.DownloadError) -> bool:
    """Whether YouTube asked for a sign-in to confirm something, or answered 403 for a stream."""
    return "sign in to confirm" in str(error).lower() or bool(_refused_client(error))


def _with_login_after_refusal[T](attempt: Callable[[str | None], T]) -> T:
    """Runs `attempt(None)`, then `attempt(LOGIN_BROWSER)` if YouTube refused the first.

    Raises the first refusal when the second attempt fails too.
    """
    try:
        return attempt(None)
    except yt_dlp.utils.DownloadError as error:
        if not _is_refusal(error):
            raise
        refusal = error
    logger.warning(f"download: YouTube refused; trying again with the login in {LOGIN_BROWSER.capitalize()}")
    try:
        return attempt(LOGIN_BROWSER)
    except yt_dlp.utils.YoutubeDLError as error:
        logger.warning(f"download: that failed too: {error}")
        raise refusal


def download(url: str, directory: Path, max_height: int | None = None) -> tuple[Path, dict[str, Any]]:
    """Downloads audio or video from a URL into a folder, returning the file's path and its metadata.

    `max_height` picks the best video at most that many pixels tall; None picks the smallest video.
    When YouTube answers 403 for a stream, the download is tried again without the streams of the client
    it came from, until no other client is left. When YouTube still refuses, or asks for a sign-in, all of
    that is done again with the cookies of LOGIN_BROWSER.
    """
    return _with_login_after_refusal(lambda browser: _download_from_any_client(url, directory, max_height, browser))


def _download_from_any_client(url: str, directory: Path, max_height: int | None,
                              browser: str | None) -> tuple[Path, dict[str, Any]]:
    """Downloads a URL, leaving out each YouTube client that answers 403. Raises the first error."""
    refused: list[str] = []
    partial_files: set[Path] = set()
    first_error: yt_dlp.utils.DownloadError | None = None
    while True:
        try:
            result = _download(url, _download_options(directory, max_height, refused, browser), partial_files)
        except yt_dlp.utils.DownloadError as error:
            first_error = first_error or error
            client = _refused_client(error)
            if not client or client in refused:
                raise first_error
            refused.append(client)
            logger.warning(f"download: YouTube refused a stream from its {client} client; trying the others")
        else:
            for file in partial_files:
                file.unlink(missing_ok=True)
            return result


def _refused_client(error: yt_dlp.utils.DownloadError) -> str:
    """The YouTube client of the stream that got HTTP 403, or "" for any other failure."""
    cause = error.exc_info[1] if error.exc_info else None
    if not isinstance(cause, HTTPError) or cause.status != 403:
        return ""
    return parse_qs(urlparse(cause.response.url).query).get("c", [""])[0]


def _download(url: str, options: dict[str, Any], partial_files: set[Path]) -> tuple[Path, dict[str, Any]]:
    """Runs yt-dlp once. Adds the .part files it writes to `partial_files`."""
    def note_partial_file(progress: dict[str, Any]) -> None:
        name = progress.get("tmpfilename") or ""
        if name.endswith(".part"):
            partial_files.add(Path(name))

    with yt_dlp.YoutubeDL({**options, 'progress_hooks': [note_partial_file]}) as ydl:
        info: dict[str, Any] = ydl.extract_info(url, download=True) or {}
        if not info:
            raise RuntimeError(f"Failed to download: {url}")
        downloads = info.get("requested_downloads") or []
        path = Path(downloads[0]["filepath"]) if downloads else Path(ydl.prepare_filename(info))
        return path, info


def probe_url(url: str) -> dict[str, Any]:
    """Reads a URL's title and duration without downloading it. After a refusal, uses LOGIN_BROWSER's cookies."""
    def probe(browser: str | None) -> dict[str, Any]:
        with yt_dlp.YoutubeDL(_download_options(browser=browser)) as ydl:
            return ydl.extract_info(url, download=False) or {}

    return _with_login_after_refusal(probe)


_YOUTUBE_ID = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})")


def video_id(url: str) -> str:
    """The video's id, read from a YouTube URL, or asked of yt-dlp for anything else."""
    match = _YOUTUBE_ID.search(url)
    if match:
        return match.group(1)
    return str(probe_url(url).get("id") or "")


def find_download(url: str, folder: Path) -> Path | None:
    """An earlier download of this URL in `folder`, found by the [id] that DOWNLOAD_NAME puts in its name."""
    identifier = video_id(url)
    if not identifier or not folder.is_dir():
        return None
    for entry in sorted(folder.iterdir()):
        if entry.is_file() and entry.stem.endswith(f"[{identifier}]") \
                and kind_of(entry) in (FileKind.VIDEO, FileKind.AUDIO):
            return entry
    return None


def duration_seconds(media_file: Path) -> float | None:
    """The length of a media file, or None if it can't be read."""
    try:
        return float(ffmpeg.probe(str(media_file))["format"]["duration"])
    except (ffmpeg.Error, KeyError, ValueError, OSError):
        return None


def video_height(media_file: Path) -> int | None:
    """The height in pixels of a file's first video stream, or None if it has none or can't be read."""
    try:
        streams = ffmpeg.probe(str(media_file), select_streams="v:0")["streams"]
        return int(streams[0]["height"]) if streams else None
    except (ffmpeg.Error, KeyError, ValueError, OSError):
        return None


_PTS_TIME = re.compile(r"pts_time:\s*([0-9.]+)")


def scene_cuts(video_file: Path, threshold: float) -> list[float]:
    """The times, in seconds, where a video cuts to a new scene.

    One ffmpeg pass over a 320-pixel-wide copy of the picture. A frame whose scene
    score is above `threshold` (0-1) starts a new scene.
    """
    try:
        _, err = (
            ffmpeg
            .input(str(video_file))
            .video
            .filter("scale", 320, -2)
            .filter("select", f"gt(scene,{threshold})")
            .filter("showinfo")
            .output("-", format="null")
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        logger.debug(f"Error finding scene cuts: {e.stderr.decode(errors='replace')}")
        raise
    return [float(match) for match in _PTS_TIME.findall(err.decode(errors="replace"))]


def grab_frame(video_file: Path, seconds: float, height: int, output_file: Path) -> Path:
    """Saves the frame at `seconds` as a JPEG scaled to `height` pixels tall."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with atomic_path(output_file) as temporary:
            (
                ffmpeg
                .input(str(video_file), ss=seconds)
                .filter("scale", -2, height)
                .output(str(temporary), vframes=1, format="image2", vcodec="mjpeg", **{"q:v": 3})
                .run(quiet=True, overwrite_output=True)
            )
    except ffmpeg.Error as e:
        logger.debug(f"Error grabbing a frame at {seconds:.2f}s: {e.stderr.decode(errors='replace')}")
        raise
    return output_file


def extract_audio(video_file: Path, output_file: Path) -> Path:
    """Copies the audio stream out of a video without re-encoding."""
    with atomic_path(output_file) as temporary:
        run_output: Tuple[bytes, bytes] = (
            ffmpeg
            .input(str(video_file))
            .output(str(temporary), acodec='copy', vn=None)
            .run(quiet=True, overwrite_output=True)
        )
    _, err = run_output
    if err:
        logger.debug(err.decode())
    return output_file

def get_audio_codec(media_file: Path) -> str | None:
    """Probes a media file to determine its audio codec.

    Args:
        media_file: Path to the input media file.

    Returns:
        The codec name as a string, or None if no audio stream is found.
    """
    logger.debug(f"Probing {media_file} for audio stream...")
    try:
        # Use ffmpeg.probe to get media information as a dictionary
        probe_data: dict[str, Any] = ffmpeg.probe(str(media_file), select_streams='a:0')
        logger.debug(f"Probe data for {media_file}: {probe_data}")

        # The 'streams' list should contain the first audio stream
        if probe_data and 'streams' in probe_data and len(probe_data['streams']) > 0:
            codec_name = probe_data['streams'][0].get('codec_name')
            return codec_name
        else:
            return None
    except ffmpeg.Error as e:
        logger.debug(f"Error probing audio stream for {media_file}: {e.stderr.decode('utf-8')}")
        raise

def cut_audio(audio_file: Path, 
              start_time_sec: float, 
              duration_sec: float, 
              output_path: Path) -> Path:
    """Cuts a segment from an audio file and re-encodes it to the Opus codec.

    Args:
        audio_file: Path to the input audio file.
        start_time_sec: The start time of the segment in seconds.
        duration_sec: The duration of the segment in seconds.
        output_path: The path for the output audio segment.

    Returns:
        The path to the created audio segment.
    """
    try:
        run_output: Tuple[bytes, bytes] = (
            ffmpeg
            .input(str(audio_file), ss=start_time_sec, t=duration_sec)
            .output(str(output_path), acodec="libopus", loglevel="error")
            .run(quiet=True, overwrite_output=True)
        )
        _, err = run_output
        if err:
            logger.debug(err.decode())
        return output_path
    except ffmpeg.Error as e:
        logger.debug(f"Error extracting audio segment with ffmpeg-python: {e.stderr.decode()}")
        raise

def hardcode_subtitles(video_file: Path,
                       subtitle_file: Path,
                       output_file: Path) -> Path:
    """Burns subtitles into a video, re-encoding to H.264 video and AAC audio.

    ffmpeg's subtitle filter reads a plainly named temporary copy of the
    subtitle file, under the current directory.

    Args:
        video_file: Path to the input video file.
        subtitle_file: Path to the subtitle file (e.g., .srt, .ass).
        output_file: Path for the output video.

    Returns:
        The path to the video with hardcoded subtitles.
    """
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="baberu_subs_") as temp_dir:
        temp_copy = Path(temp_dir) / f"subs{subtitle_file.suffix}"
        shutil.copy(subtitle_file, temp_copy)
        with atomic_path(output_file) as temporary:
            _burn_subtitles(video_file, temp_copy.relative_to(Path.cwd()), temporary)
    return output_file


def _burn_subtitles(video_file: Path,
                    subtitle_file: Path,
                    output_file: Path) -> Path:
    """Runs ffmpeg with a subtitle path that needs no escaping."""
    logger.debug(f"Hardcoding subtitles from {subtitle_file} into {video_file}...")

    # Hardcode subtitles using ffmpeg with h264 encoding
    try:
        in_file = ffmpeg.input(str(video_file))
        video_stream = in_file.video
        audio_stream = in_file.audio

        # Apply the filter ONLY to the video stream
        filtered_video = video_stream.filter('subtitles', subtitle_file.as_posix())

        # Output the filtered video AND the original audio
        run_output: Tuple[bytes, bytes] = (
            ffmpeg
            .output(
                filtered_video,      # Use the filtered video stream
                audio_stream,      # Use the original audio stream
                str(output_file),
                vcodec='libx264',
                crf=24,
                acodec='aac',     
                preset='veryfast'
            )
            .run(quiet=True, overwrite_output=True)
        )
        _, err = run_output
        if err:
            logger.debug(err.decode())
        return output_file
    except ffmpeg.Error as e:
        logger.debug(f"Error hardcoding subtitles: {e.stderr.decode()}")
        raise

def audio_to_video(image_file: Path,
                   audio_file: Path,
                   output_file: Path) -> Path:
    """Creates a video from a static image and an audio track.

    Args:
        image_file: Path to the input static image file.
        audio_file: Path to the input audio file.
        output_file: Path for the output video file.

    Returns:
        The path to the created video file.
    """
    logger.debug(f"Creating video '{output_file.name}' from image '{image_file.name}' and audio '{audio_file.name}'...")

    try:
        # Define the input streams
        image_stream = ffmpeg.input(str(image_file), loop=1, framerate=1)
        audio_stream = ffmpeg.input(str(audio_file))

        # Build the output command
        with atomic_path(output_file) as temporary:
            run_output: Tuple[bytes, bytes] = (
                ffmpeg
                .output(
                    image_stream,
                    audio_stream,
                    str(temporary),
                    vcodec='libx264',
                    acodec='copy',
                    shortest=None,
                    preset='ultrafast',
                    tune='stillimage'
                )
                .run(quiet=True, overwrite_output=True)
            )
        _, err = run_output
        if err:
            logger.debug(err.decode())
        return output_file
    except ffmpeg.Error as e:
        logger.debug(f"Error creating video: {e.stderr.decode()}")
        raise