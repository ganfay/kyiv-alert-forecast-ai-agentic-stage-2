"""Data fetcher with snapshot archiving for Kyiv Digital and volunteer datasets."""

from datetime import datetime, timezone
import logging
from pathlib import Path
import re
from typing import Optional, Tuple
import requests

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


def fetch_kyiv_digital_snapshot(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    force_fetch: bool = False,
    timeout: int = 30,
    max_age_seconds: Optional[float] = None,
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
    response = requests.get(KYIV_DIGITAL_URL, headers=headers, timeout=timeout)
    response.raise_for_status()

    content = response.text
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
    return snapshot_path


def fetch_volunteer_dataset(
    cache_path: Path = DEFAULT_VOLUNTEER_CSV,
    force_fetch: bool = False,
    timeout: int = 60,
    max_age_seconds: Optional[float] = None,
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
    response = requests.get(VOLUNTEER_CSV_URL, timeout=timeout)
    response.raise_for_status()

    first_line = response.content.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    if "region" not in first_line or "started_at" not in first_line:
        raise ValueError("Downloaded volunteer dataset does not have expected CSV headers.")

    temp_path = cache_path.parent / f".tmp_{cache_path.name}"
    temp_path.write_bytes(response.content)
    temp_path.replace(cache_path)

    logger.info("Saved volunteer dataset to %s", cache_path)
    return cache_path


def sync_datasets(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
    force_fetch: bool = False,
    kyiv_max_age_seconds: Optional[float] = None,
    volunteer_max_age_seconds: Optional[float] = None,
) -> Tuple[Path, Path]:
    """Ensure both Kyiv Digital snapshot and volunteer neighbor CSV are available and synced."""
    snapshot_path = fetch_kyiv_digital_snapshot(
        snapshots_dir=snapshots_dir,
        force_fetch=force_fetch,
        max_age_seconds=kyiv_max_age_seconds,
    )
    csv_path = fetch_volunteer_dataset(
        cache_path=volunteer_path,
        force_fetch=force_fetch,
        max_age_seconds=volunteer_max_age_seconds,
    )
    return snapshot_path, csv_path
