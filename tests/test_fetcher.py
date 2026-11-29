"""Unit tests for data fetcher caching, atomic writes, max_age, and validation."""

from pathlib import Path
import pytest

from src.data.fetcher import (
    fetch_kyiv_digital_snapshot,
    fetch_volunteer_dataset,
    get_latest_snapshot,
    sync_datasets,
)


class _DummyResponse:
    def __init__(self, text: str, status_code: int = 200):
        self.text = text
        self.content = text.encode("utf-8")
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_fetch_kyiv_digital_snapshot_caching_max_age_and_validation(tmp_path: Path, monkeypatch):
    """Verify atomic write, cache hit, max_age expiry, and invalid HTML rejection."""
    valid_html = (
        "<html><body><table>"
        "<tr><td>12:00 12.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>"
        "</table></body></html>"
    )
    calls = {"count": 0}
    payload = {"html": valid_html}

    def fake_get(url, headers=None, timeout=30):
        calls["count"] += 1
        return _DummyResponse(payload["html"])

    monkeypatch.setattr("src.data.fetcher.requests.get", fake_get)

    snap1 = fetch_kyiv_digital_snapshot(snapshots_dir=tmp_path, force_fetch=False)
    assert snap1.exists()
    assert calls["count"] == 1
    assert list(tmp_path.glob(".tmp_*")) == []

    # Second call uses cache without calling requests.get
    snap2 = fetch_kyiv_digital_snapshot(snapshots_dir=tmp_path, force_fetch=False)
    assert snap2 == snap1
    assert calls["count"] == 1

    # Expired max_age forces refresh
    snap3 = fetch_kyiv_digital_snapshot(
        snapshots_dir=tmp_path, force_fetch=False, max_age_seconds=-1.0
    )
    assert snap3.exists()
    assert calls["count"] == 2

    # Malformed response raises ValueError without leaving tmp files or deleting existing cache
    payload["html"] = "<html><body>Error page</body></html>"
    with pytest.raises(ValueError, match="valid Kyiv Digital"):
        fetch_kyiv_digital_snapshot(snapshots_dir=tmp_path, force_fetch=True)
    assert list(tmp_path.glob(".tmp_*")) == []
    assert get_latest_snapshot(tmp_path) == snap3


def test_fetch_volunteer_dataset_and_sync_datasets(tmp_path: Path, monkeypatch):
    """Verify volunteer CSV header validation, caching, and sync_datasets orchestration."""
    valid_html = "<table><tr><td>12:00 12.10.26</td><td>🔴 Повітряна тривога!</td></tr></table>"
    valid_csv = (
        "region,started_at,finished_at,naive\n"
        "Сумська область,2026-10-12 10:00:00+00:00,2026-10-12 10:30:00+00:00,True\n"
    )
    urls_called = []

    def fake_get(url, headers=None, timeout=30):
        urls_called.append(url)
        if "kyiv.digital" in url:
            return _DummyResponse(valid_html)
        return _DummyResponse(valid_csv)

    monkeypatch.setattr("src.data.fetcher.requests.get", fake_get)

    snaps_dir = tmp_path / "snaps"
    csv_path = tmp_path / "raw" / "vol.csv"
    snap_out, csv_out = sync_datasets(snapshots_dir=snaps_dir, volunteer_path=csv_path)
    assert snap_out.exists()
    assert csv_out.exists()
    assert len(urls_called) == 2

    # Second sync with defaults uses both caches (0 extra HTTP calls)
    sync_datasets(snapshots_dir=snaps_dir, volunteer_path=csv_path)
    assert len(urls_called) == 2

    # Bad volunteer CSV header raises ValueError
    monkeypatch.setattr(
        "src.data.fetcher.requests.get",
        lambda *a, **kw: _DummyResponse("<html>Not CSV</html>"),
    )
    with pytest.raises(ValueError, match="CSV headers"):
        fetch_volunteer_dataset(cache_path=tmp_path / "bad.csv", force_fetch=True)
