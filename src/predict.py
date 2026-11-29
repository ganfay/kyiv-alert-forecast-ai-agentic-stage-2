"""CLI inference interface for Kyiv air alert probability forecasting [T, T+1h)."""

from datetime import datetime
from pathlib import Path
import sys
from typing import List, Optional, Union
import pandas as pd

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import main as cli_main
from src.service import parse_user_timestamp


def parse_input_timestamp(
    ts_str: Union[None, str, datetime, pd.Timestamp],
    now_utc: Optional[datetime] = None,
) -> pd.Timestamp:
    """Parse user-provided timestamp string, handling UTC, relative offsets, and Kyiv local time."""
    return parse_user_timestamp(ts_str, now_utc=now_utc)


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["predict", *args])


if __name__ == "__main__":
    raise SystemExit(main())
