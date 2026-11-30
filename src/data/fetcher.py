"""Data fetcher with snapshot archiving for Kyiv Digital and volunteer datasets."""

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Optional, Tuple
import requests

ProgressCallback = Callable[[str, int, Optional[int], bool], None]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOTS_DIR = PROJECT_ROOT / "data" / "snapshots"
DEFAULT_VOLUNTEER_CSV = PROJECT_ROOT / "data" / "raw" / "volunteer_data_uk.csv"

KYIV_DIGITAL_URL = "https://kyiv.digital/storage/air-alert/stats.html"
VOLUNTEER_CSV_URL = (
    "https://raw.githubusercontent.com/Vadimkin/ukrainian-air-raid-sirens-dataset/"
    "main/datasets/volunteer_data_uk.csv"
)
SNAPSHOT_TS_REGEX = re.compile(r"^stats_(\d{8})[T_](\d{6})Z\.html$")
DEFAULT_KEEP_SNAPSHOTS = 24


def _keep_snapshots_setting() -> int:
    raw = os.environ.get("KYIV_FORECAST_KEEP_SNAPSHOTS", "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_KEEP_SNAPSHOTS
    except ValueError:
        return DEFAULT_KEEP_SNAPSHOTS


def parse_snapshot_timestamp(snapshot_path: Path) -> datetime:
    """Parse UTC timestamp from snapshot filename, falling back to file mtime."""
    snapshot_path = Path(snapshot_path)
    match = SNAPSHOT_TS_REGEX.match(snapshot_path.name)
    if match:
        ts_raw = f"{match.group(1)}{match.group(2)}"
        return datetime.strptime(ts_raw, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    if snapshot_path.exists():
        return datetime.fromtimestamp(snapshot_path.stat().st_mtime, tz=timezone.utc)
    return datetime.min.replace(tzinfo=timezone.utc)


def get_latest_snapshot(snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR) -> Optional[Path]:
    """Return path to the most recent snapshot in snapshots_dir chronologically, or None."""
    snapshots_dir = Path(snapshots_dir)
    if not snapshots_dir.exists():
        return None
    snapshots = sorted(
        snapshots_dir.glob("stats_*.html"),
        key=lambda p: (parse_snapshot_timestamp(p), p.name),
    )
    return snapshots[-1] if snapshots else None


def prune_snapshots(snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR, keep: Optional[int] = None) -> int:
    """Delete all but the ``keep`` newest snapshots (each ~1 MB). ``keep=0`` disables pruning.

    Every snapshot contains the full alert history, so older ones are redundant for modeling;
    set KYIV_FORECAST_KEEP_SNAPSHOTS=0 to retain the full provenance archive.
    """
    keep = _keep_snapshots_setting() if keep is None else keep
    snapshots_dir = Path(snapshots_dir)
    if keep <= 0 or not snapshots_dir.exists():
        return 0
    snapshots = sorted(
        snapshots_dir.glob("stats_*.html"),
        key=lambda p: (parse_snapshot_timestamp(p), p.name),
    )
    removed = 0
    for old in snapshots[:-keep]:
        try:
            old.unlink()
            removed += 1
        except OSError as exc:
            logger.warning("Could not remove old snapshot %s: %s", old, exc)
    if removed:
        logger.info("Pruned %d old Kyiv Digital snapshots (keeping %d).", removed, keep)
    return removed


def _download_payload(
    url: str,
    stage: str,
    timeout: int,
    headers: Optional[Dict[str, str]] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Fetch an HTTP response, streaming 128 KB chunks when progress_callback is set."""
    req_kwargs: Dict[str, Any] = {"timeout": timeout}
    if headers is not None:
        req_kwargs["headers"] = headers
    if progress_callback is not None:
        req_kwargs["stream"] = True

    response = requests.get(url, **req_kwargs)
    try:
        response.raise_for_status()
        encoding = getattr(response, "encoding", None)
        if progress_callback is None:
            raw_content = getattr(response, "content", None)
            raw_text = getattr(response, "text", None)
            return raw_content, raw_text

        resp_headers = getattr(response, "headers", None) or {}
        content_enc = (resp_headers.get("Content-Encoding") or resp_headers.get("content-encoding") or "").strip().lower()
        raw_len = resp_headers.get("Content-Length") or resp_headers.get("content-length")
        try:
            # iter_content() yields decompressed bytes, so Content-Length only matches when unencoded
            total_bytes = int(raw_len) if (raw_len is not None and content_enc in {"", "identity"}) else None
        except (TypeError, ValueError):
            total_bytes = None

        if hasattr(response, "iter_content"):
            chunks = bytearray()
            progress_callback(stage, 0, total_bytes, False)
            for chunk in response.iter_content(chunk_size=131072):
                if chunk:
                    chunks.extend(chunk)
                    progress_callback(stage, len(chunks), total_bytes, False)
            raw_bytes = bytes(chunks)
            progress_callback(stage, len(raw_bytes), total_bytes, True)
            text_enc = encoding if (encoding and encoding.lower() not in {"iso-8859-1", "latin-1"}) else "utf-8"
            return raw_bytes, raw_bytes.decode(text_enc, errors="replace")

        raw_content = getattr(response, "content", None)
        raw_text = getattr(response, "text", None)
        if raw_content is None and raw_text is not None:
            raw_content = raw_text.encode(encoding or "utf-8")
        size = len(raw_content) if raw_content is not None else 0
        progress_callback(stage, size, total_bytes, True)
        return raw_content, raw_text
    finally:
        if hasattr(response, "close"):
            response.close()


def fetch_kyiv_digital_snapshot(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    force_fetch: bool = False,
    timeout: int = 30,
    max_age_seconds: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Fetch Kyiv Digital alerts HTML page, archiving a timestamped snapshot.

    If force_fetch is False and an existing snapshot exists within max_age_seconds
    (or max_age_seconds is None), returns the newest snapshot.
    Otherwise fetches from the live URL, validates the content, writes atomically,
    and returns the new snapshot path.
    """
    snapshots_dir = Path(snapshots_dir)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    now_utc = datetime.now(timezone.utc)
    if not force_fetch:
        latest = get_latest_snapshot(snapshots_dir)
        if latest is not None:
            if max_age_seconds is None:
                logger.info("Using cached Kyiv Digital snapshot: %s", latest)
                return latest
            age_seconds = (now_utc - parse_snapshot_timestamp(latest)).total_seconds()
            if age_seconds <= max_age_seconds:
                logger.info(
                    "Using cached Kyiv Digital snapshot (%0.fs old): %s",
                    age_seconds,
                    latest,
                )
                return latest

    logger.info("Fetching fresh Kyiv Digital snapshot from %s", KYIV_DIGITAL_URL)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        )
    }
    raw_bytes, text = _download_payload(
        KYIV_DIGITAL_URL,
        stage="kyiv_digital",
        timeout=timeout,
        headers=headers,
        progress_callback=progress_callback,
    )
    content = text if text is not None else (raw_bytes or b"").decode("utf-8", errors="replace")
    if "<table" not in content or "Повітряна тривога" not in content:
        raise ValueError("Response does not appear to be a valid Kyiv Digital alert page.")

    fetch_utc = datetime.now(timezone.utc)
    filename = f"stats_{fetch_utc.strftime('%Y%m%dT%H%M%SZ')}.html"
    snapshot_path = snapshots_dir / filename

    # Atomic write via temporary file
    temp_path = snapshots_dir / f".tmp_{filename}"
    temp_path.write_text(content, encoding="utf-8")
    temp_path.replace(snapshot_path)

    logger.info("Saved fresh Kyiv Digital snapshot to %s", snapshot_path)
    prune_snapshots(snapshots_dir)
    return snapshot_path


def fetch_volunteer_dataset(
    cache_path: Path = DEFAULT_VOLUNTEER_CSV,
    force_fetch: bool = False,
    timeout: int = 60,
    max_age_seconds: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Path:
    """Download volunteer dataset from GitHub repository or return cached path."""
    cache_path = Path(cache_path)
    now_utc = datetime.now(timezone.utc)
    if cache_path.exists() and not force_fetch:
        if max_age_seconds is None:
            logger.info("Using cached volunteer dataset at %s", cache_path)
            return cache_path
        mtime_utc = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc)
        age_seconds = (now_utc - mtime_utc).total_seconds()
        if age_seconds <= max_age_seconds:
            logger.info(
                "Using cached volunteer dataset (%0.fs old) at %s",
                age_seconds,
                cache_path,
            )
            return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading volunteer dataset from %s", VOLUNTEER_CSV_URL)
    raw_bytes, _ = _download_payload(
        VOLUNTEER_CSV_URL,
        stage="volunteer_csv",
        timeout=timeout,
        headers=None,
        progress_callback=progress_callback,
    )
    content_bytes = raw_bytes if raw_bytes is not None else b""

    first_line = content_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    if "region" not in first_line or "started_at" not in first_line:
        raise ValueError("Downloaded volunteer dataset does not have expected CSV headers.")

    temp_path = cache_path.parent / f".tmp_{cache_path.name}"
    temp_path.write_bytes(content_bytes)
    temp_path.replace(cache_path)

    logger.info("Saved volunteer dataset to %s", cache_path)
    return cache_path


def sync_datasets(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
    force_fetch: bool = False,
    kyiv_max_age_seconds: Optional[float] = None,
    volunteer_max_age_seconds: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Tuple[Path, Path]:
    """Ensure both Kyiv Digital snapshot and volunteer neighbor CSV are available and synced."""
    snapshot_path = fetch_kyiv_digital_snapshot(
        snapshots_dir=snapshots_dir,
        force_fetch=force_fetch,
        max_age_seconds=kyiv_max_age_seconds,
        progress_callback=progress_callback,
    )
    csv_path = fetch_volunteer_dataset(
        cache_path=volunteer_path,
        force_fetch=force_fetch,
        max_age_seconds=volunteer_max_age_seconds,
        progress_callback=progress_callback,
    )
    return snapshot_path, csv_path
