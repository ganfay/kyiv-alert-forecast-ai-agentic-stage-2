"""User-friendly CLI interface for Kyiv Air Alert Forecast."""

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fetcher import ProgressCallback, get_latest_snapshot
from src.models.registry import ONSET_FILE
from src.service import (
    AlertForecastService,
    DataStaleError,
    ForecastError,
    ForecastResult,
    SystemStatus,
    resolve_timezone,
)
from src.train_and_evaluate import run_backtest, run_training


# `train` re-downloads data older than this, so "run it daily" really means new data.
TRAIN_DATA_MAX_AGE_SECONDS = 6 * 3600.0


class _Palette:
    """Minimal ANSI color palette with automatic TTY / NO_COLOR handling."""

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def red(self, text: str) -> str:
        return self.wrap(text, "31;1")

    def green(self, text: str) -> str:
        return self.wrap(text, "32;1")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33;1")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36;1")


def _format_duration_uk(minutes: Optional[float]) -> str:
    if minutes is None:
        return "триває"
    total_min = max(0, int(round(minutes)))
    if total_min < 1:
        return "< 1 хв"
    if total_min < 60:
        return f"{total_min} хв"
    hours, rem_min = divmod(total_min, 60)
    if rem_min == 0:
        return f"{hours} год"
    return f"{hours} год {rem_min} хв"


def _format_age_uk(minutes: Optional[float]) -> str:
    if minutes is None:
        return "невідомо"
    if minutes < 2.0:
        return "щойно"
    if minutes < 60.0:
        return f"{int(round(minutes))} хв тому"
    if minutes < 48.0 * 60.0:
        return f"{minutes / 60.0:.1f} год тому"
    return f"{minutes / 1440.0:.1f} д тому"


def _render_gauge(prob: float, width: int = 20) -> str:
    filled = max(0, min(width, int(round(prob * width))))
    return "█" * filled + "░" * (width - filled)


def _color_risk(pal: _Palette, risk_code: str, text: str) -> str:
    if risk_code in {"ACTIVE_NOW", "HIGH"}:
        return pal.red(text)
    if risk_code in {"MODERATE", "ELEVATED"}:
        return pal.yellow(text)
    return pal.green(text)


def render_forecast(res: ForecastResult, pal: _Palette) -> str:
    lines: List[str] = []
    sep = "━" * 74
    thin = "─" * 74

    lines.append(pal.dim(sep))
    lines.append(pal.bold("🚨 KYIV AIR ALERT FORECAST  [T, T+1h)"))
    lines.append(pal.dim(sep))

    disp_t = res.moment_t_display if res.moment_t_display is not None else res.moment_t_kyiv
    disp_end = res.window_end_display if res.window_end_display is not None else res.window_end_kyiv
    win_kyiv = (
        f"{res.moment_t_kyiv.strftime('%Y-%m-%d')}  "
        f"{res.moment_t_kyiv.strftime('%H:%M')} -> {res.window_end_kyiv.strftime('%H:%M')} "
        f"{res.moment_t_kyiv.strftime('%Z')}"
    )
    if res.display_tz != "Europe/Kyiv":
        disp_abbr = f" {disp_t.strftime('%Z')}" if disp_t.strftime("%Z") else ""
        win_disp = f"{disp_t.strftime('%Y-%m-%d')}  {disp_t.strftime('%H:%M')} -> {disp_end.strftime('%H:%M')}{disp_abbr}"
        lines.append(f"  Вікно ({res.display_tz}): {pal.cyan(win_disp)}")
        lines.append(f"  Вікно (Київ):   {win_kyiv}")
        if res.display_tz != "UTC":
            lines.append(f"  Момент T (UTC): {res.moment_t_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    else:
        lines.append(f"  Вікно (Київ):   {pal.cyan(win_kyiv)}")
        lines.append(f"  Момент T (UTC): {res.moment_t_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lag_h = res.freshness.neighbor_data_lag_hours
    lag_str = (
        "сусіди: актуальні"
        if lag_h is not None and lag_h <= 1.0
        else f"сусіди: відстають на {_format_duration_uk(lag_h * 60.0)}" if lag_h is not None else "сусіди: невідомо"
    )
    lines.append(
        f"  Свіжість даних: знімок Київ Цифровий ({_format_age_uk(res.freshness.snapshot_age_minutes)}) · {lag_str}"
    )

    if res.kyiv_status.is_active:
        started_disp = (
            res.kyiv_status.active_started_at_display or res.kyiv_status.active_started_at_kyiv
        )
        started_str = f" з {started_disp}" if started_disp else ""
        status_str = pal.red(
            f"🔴 ПОВІТРЯНА ТРИВОГА ТРИВАЄ вже {_format_duration_uk(res.kyiv_status.active_duration_min)}{started_str}"
        )
    else:
        since_str = _format_duration_uk(res.kyiv_status.hours_since_last_end * 60.0)
        prev_str = (
            f" · попередня тривала {_format_duration_uk(res.kyiv_status.last_closed_duration_min)}"
            if res.kyiv_status.last_closed_duration_min > 0
            else ""
        )
        status_str = pal.green(f"🟢 ТИХО (відбій {since_str} тому{prev_str})")

    lines.append(f"  Стан у Києві:   {status_str}")
    lines.append(pal.dim(thin))

    bar = _render_gauge(res.prob_calibrated)
    pct = f"{res.prob_calibrated * 100:5.1f}%"
    badge_text = (
        f"[{res.risk_label}]" if res.risk_code == "ACTIVE_NOW" else f"[{res.risk_label} РИЗИК]"
    )
    badge = _color_risk(pal, res.risk_code, badge_text)
    colored_bar = _color_risk(pal, res.risk_code, f"[{bar}]")

    lines.append(f"  Прогноз [T, T+1h):  {colored_bar} {pal.bold(pct)}  {badge}")
    if res.kyiv_status.is_active:
        lines.append(
            pal.dim("  Пояснення:          тривога вже лунає в момент T, тому [T, T+1h) гарантовано перетинається.")
        )
        if res.continuation_prob_1h is not None and res.all_clear_prob_1h is not None:
            cont_bar = _render_gauge(res.continuation_prob_1h)
            cont_pct = f"{res.continuation_prob_1h * 100:5.1f}%"
            clear_pct = f"{res.all_clear_prob_1h * 100:.1f}%"
            end_hhmm = disp_end.strftime("%H:%M")
            lines.append(
                f"  ⏳ Ще триватиме о {end_hhmm}: [{cont_bar}] {pal.bold(cont_pct)}  "
                f"(шанс відбою за 1 год: {clear_pct})"
            )
    else:
        title = "Калібрована (власна модель):" if res.custom_model else "Калібрована (лог. регресія):"
        lines.append(f"    ├─ {title:<34}{res.prob_calibrated * 100:5.1f}%")
        lines.append(f"    ├─ Сира оцінка (без калібрування):  {res.prob_raw * 100:5.1f}%")
        lines.append(f"    ├─ Кліматологія 14д (Rolling):      {res.prob_rolling_climatology * 100:5.1f}%")
        lines.append(f"    ├─ Інерція (Persistence):           {res.prob_persistence * 100:5.1f}%")
        lines.append(f"    └─ Історична база (Climatology):    {res.prob_climatology * 100:5.1f}%")

    lines.append(pal.dim(thin))
    lines.append(
        "  🛰️  Сусідні області (Київська, Чернігівська, Сумська, Полтавська, Черкаська, Житомирська):"
    )
    if res.neighbor_activity.active_neighbors_now:
        act_desc = ", ".join(
            f"{item.region} (з {item.started_at_display or item.started_at_kyiv}, {_format_duration_uk(item.minutes_ago)})"
            for item in res.neighbor_activity.active_neighbors_now
        )
        lines.append(pal.red(f"     🔴 Активні зараз (підтверджені): {act_desc}"))
    lines.append(
        f"     Стартів за [T-1h, T): {res.neighbor_activity.starts_last_1h} "
        f"(Київська обл.: {res.neighbor_activity.kyiv_oblast_starts_last_1h})  |  "
        f"за [T-3h, T): {res.neighbor_activity.starts_last_3h}  |  "
        f"за [T-6h, T): {res.neighbor_activity.starts_last_6h}"
    )

    if res.neighbor_activity.recent_starts_3h:
        for item in res.neighbor_activity.recent_starts_3h[:6]:
            item_time = item.started_at_display or item.started_at_kyiv
            lines.append(
                f"       • {item.region} — {_format_duration_uk(item.minutes_ago)} тому ({item_time})"
            )
        extra = len(res.neighbor_activity.recent_starts_3h) - 6
        if extra > 0:
            lines.append(pal.dim(f"       ... ще {extra} подій за останні 3 год"))
    else:
        lines.append(pal.dim("       • За останні 3 год стартів у сусідніх областях не зафіксовано."))
    lag_h = res.freshness.neighbor_data_lag_hours
    if lag_h is None or lag_h > 0.5:
        lines.append(
            pal.dim("       ℹ️  Ці дані публікують із запізненням: «0» може означати «ще не опубліковано»."
                    + ("" if res.custom_model else " На прогноз вони не впливають."))
        )

    if res.warnings:
        lines.append(pal.dim(thin))
        for w in res.warnings:
            lines.append(pal.yellow(f"  ⚠️  {w}"))

    lines.append(pal.dim(sep))
    return "\n".join(lines)


def render_status(st: SystemStatus, pal: _Palette) -> str:
    lines: List[str] = []
    sep = "━" * 74
    lines.append(pal.dim(sep))
    lines.append(pal.bold("📊 KYIV AIR ALERT FORECAST — СТАН СИСТЕМИ"))
    lines.append(pal.dim(sep))

    if st.snapshot_exists:
        snap_name = Path(st.snapshot_file).name if st.snapshot_file else "-"
        lines.append(
            f"  📦 Kyiv Digital HTML:  {pal.green('ГОТОВО')} ({snap_name}, {_format_age_uk(st.snapshot_age_minutes)})"
        )
        state_str = (
            pal.red("🔴 ТРИВОГА ТРИВАЄ")
            if st.kyiv_active_now
            else pal.green("🟢 ТИХО")
        )
        latest_ev = st.kyiv_latest_event_display or st.kyiv_latest_event_kyiv
        lines.append(
            f"     Записів тривог:     {st.kyiv_alerts_count}  |  Останній стан: {state_str} ({latest_ev})"
        )
    else:
        lines.append(f"  📦 Kyiv Digital HTML:  {pal.red('ВІДСУТНІЙ')} (запустіть `./kyiv-forecast sync`)")

    if st.volunteer_exists:
        vol_age = f"{st.volunteer_age_hours:.1f} год тому" if st.volunteer_age_hours is not None else "-"
        lines.append(
            f"  🛰️  eTryvoga CSV:       {pal.green('ГОТОВО')} ({st.volunteer_rows_count} стартів сусідів, кеш {vol_age})"
        )
        lines.append(f"     Остання подія CSV:  {st.volunteer_latest_event_utc or 'невідомо'}")
    else:
        lines.append(f"  🛰️  eTryvoga CSV:       {pal.red('ВІДСУТНІЙ')} (запустіть `./kyiv-forecast sync`)")

    if st.models_ready:
        lines.append(f"  🤖 Моделі:             {pal.green('ГОТОВІ')}")
        if st.metadata:
            lines.append(
                f"     Навчання:           {st.metadata.get('trained_at_utc', '-')[:19]} UTC "
                f"({st.metadata.get('n_features', '?')} фічей)"
            )
            lines.append(
                f"     Тестове вікно:      {st.metadata.get('test_start', '')[:16]} -> "
                f"{st.metadata.get('test_end', '')[:16]}"
            )
            lines.append(
                f"     Test метрики:       Overall Brier={st.metadata.get('brier_test')}, "
                f"AUC={st.metadata.get('roc_auc_test')}  |  "
                f"Onset Brier={st.metadata.get('onset_brier_test')}, AUC={st.metadata.get('onset_roc_auc_test')}"
            )
            if st.metadata.get("served_trained_until"):
                lines.append(
                    f"     Робочі моделі:      навчені на даних до {st.metadata['served_trained_until'][:16]} UTC"
                    f"{'' if st.metadata.get('production_refit') else ' (без production refit)'}"
                )
            if st.metadata.get("continuation_roc_auc_test") is not None:
                lines.append(
                    f"     Continuation (T+1h): Brier={st.metadata.get('continuation_brier_test')}, "
                    f"AUC={st.metadata.get('continuation_roc_auc_test')}"
                )
    else:
        lines.append(
            f"  🤖 Моделі:             {pal.red('НЕ НАВЧЕНІ')} (відсутні: {', '.join(st.missing_models)})"
        )
        lines.append(pal.dim("     Підказка: запустіть `./kyiv-forecast train`"))

    lines.append(pal.dim(sep))
    return "\n".join(lines)


def render_history(hist: dict, pal: _Palette) -> str:
    lines: List[str] = []
    sep = "━" * 74
    lines.append(pal.dim(sep))
    lines.append(pal.bold("📜 ОСТАННІ ПОДІЇ — КИЇВ ТА СУСІДНІ ОБЛАСТІ"))
    lines.append(pal.dim(sep))
    lines.append(f"  Знімок Kyiv Digital: {Path(hist['snapshot_file']).name} ({hist['snapshot_time_utc'][:19]}Z)")
    disp_tz = hist.get("display_timezone", "Europe/Kyiv")
    if disp_tz != "Europe/Kyiv":
        lines.append(f"  Часова зона:        {disp_tz}")
    lines.append("")
    lines.append(pal.bold("  🔴 Тривоги в Києві:"))
    for item in hist["kyiv_alerts"]:
        st_disp = item.get("started_at_display") or item["started_at_kyiv"]
        if item["is_ongoing"]:
            lines.append(pal.red(f"    • {st_disp}  ->  ТРИВАЄ ЗАРАЗ"))
        else:
            fin_disp = item.get("finished_at_display") or item["finished_at_kyiv"]
            dur = _format_duration_uk(item["duration_minutes"])
            lines.append(
                f"    • {st_disp}  ->  {fin_disp}  ({dur})"
            )

    lines.append("")
    lines.append(pal.bold("  🛰️  Останні старти в сусідніх областях:"))
    if hist["neighbor_starts"]:
        for item in hist["neighbor_starts"]:
            st_disp = item.get("started_at_display") or item["started_at_kyiv"]
            lines.append(
                f"    • {st_disp}  |  {item['region']:<22} ({_format_age_uk(item['minutes_ago'])})"
            )
    else:
        lines.append(pal.dim("    • Дані сусідніх областей відсутні."))
    lines.append(pal.dim(sep))
    return "\n".join(lines)


def _make_stderr_progress(pal: _Palette) -> ProgressCallback:
    """Create a throttled stderr progress renderer for streaming dataset downloads."""
    stage_labels = {
        "kyiv_digital": "Kyiv Digital HTML",
        "volunteer_csv": "eTryvoga CSV",
    }
    last_draw: Dict[str, float] = {}

    def _callback(stage: str, downloaded: int, total: Optional[int], done: bool) -> None:
        label = stage_labels.get(stage, stage)
        mb_done = downloaded / (1024 * 1024)
        is_tty = sys.stderr.isatty()
        now = time.monotonic()

        if not done:
            if not is_tty:
                return
            if downloaded > 0 and now - last_draw.get(stage, 0.0) < 0.08:
                return
            last_draw[stage] = now
            if total and total > 0 and downloaded <= total:
                pct = min(100.0, 100.0 * downloaded / total)
                mb_total = total / (1024 * 1024)
                filled = int(20 * pct / 100.0)
                bar = "█" * filled + "░" * (20 - filled)
                msg = f"\r  ↓ {label}: [{bar}] {pct:5.1f}% ({mb_done:.2f}/{mb_total:.2f} МБ)"
            else:
                msg = f"\r  ↓ {label}: {mb_done:.2f} МБ..."
            sys.stderr.write(msg)
            sys.stderr.flush()
            return

        if total and total > 0 and downloaded <= total:
            mb_total = total / (1024 * 1024)
            raw_done = f"  ✓ {label}: завантажено {mb_total:.2f} МБ"
        else:
            raw_done = f"  ✓ {label}: завантажено {mb_done:.2f} МБ"
        done_msg = pal.green(raw_done) if (pal.enabled and is_tty) else raw_done
        if is_tty:
            sys.stderr.write(f"\r{done_msg:<72}\n")
        else:
            sys.stderr.write(f"{done_msg}\n")
        sys.stderr.flush()

    return _callback


def _make_common_parser(suppress_defaults: bool = False) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--tz",
        "--timezone",
        dest="timezone",
        type=str,
        default=argparse.SUPPRESS if suppress_defaults else None,
        help="Часова зона для -t і відображення (напр. Europe/Warsaw, UTC, system, +01:00).",
    )
    common.add_argument(
        "--no-color",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="Disable ANSI terminal colors.",
    )
    common.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="Show info logs on stderr.",
    )
    common.add_argument(
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="Print full tracebacks on errors.",
    )
    return common


def _build_parser() -> argparse.ArgumentParser:
    common_top = _make_common_parser(suppress_defaults=False)
    common_sub = _make_common_parser(suppress_defaults=True)

    parser = argparse.ArgumentParser(
        prog="kyiv-forecast",
        parents=[common_top],
        description=(
            "Kyiv Air Alert Forecast [T, T+1h) — каузальний прогноз повітряної тривоги в Києві.\n"
            "Без підкоманди автоматично запускається `predict` (при першому запуску дані й моделі підтягуються самі)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Приклади використання:\n"
            "  ./kyiv-forecast                          Прогноз на зараз (автозапуск з нуля або з кешу)\n"
            "  ./kyiv-forecast -t '18:30'               Прогноз на сьогодні 18:30 за Києвом\n"
            "  ./kyiv-forecast --tz Europe/Warsaw -t '17:30'  Ввід і вивід у вибраній часовій зоні\n"
            "  ./kyiv-forecast -t '-2h' --offline       Офлайн-прогноз 2 години тому з кешу\n"
            "  ./kyiv-forecast -t '2026-10-12 18:00' --json\n"
            "  ./kyiv-forecast status                   Стан локального кешу та моделей\n"
            "  ./kyiv-forecast sync -f                  Примусово оновити обидва датасети\n"
            "  ./kyiv-forecast history -n 10            Останні 10 тривог у Києві та сусідах\n"
            "  ./kyiv-forecast train [--latest]         Оцінка на Test + перенавчання робочих моделей на всіх даних\n"
            "  ./kyiv-forecast backtest -n 10           Walk-forward бектест на 10 вікнах по 28 діб\n"
            "  ./kyiv-forecast reset                    Очистити кеш даних і моделі (старт з нуля)"
        ),
    )

    subparsers = parser.add_subparsers(dest="command")

    # predict
    p_pred = subparsers.add_parser(
        "predict",
        parents=[common_sub],
        help="Прогноз ймовірності тривоги у вікні [T, T+1h) (за замовчуванням).",
    )
    p_pred.add_argument(
        "-t",
        "--timestamp",
        type=str,
        default=None,
        help="Момент T ('now', '18:30', '-2h', '2026-10-12 18:00:00' або ISO UTC).",
    )
    p_pred.add_argument(
        "-r",
        "--refresh",
        "--force-refresh",
        dest="force_refresh",
        action="store_true",
        help="Примусово завантажити свіжі дані Kyiv Digital та eTryvoga.",
    )
    p_pred.add_argument(
        "--offline",
        action="store_true",
        help="Працювати лише з локальним кешем (без мережевих запитів).",
    )
    p_pred.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Шлях до власного файлу навченої моделі (.joblib).",
    )
    p_pred.add_argument("--json", action="store_true", help="Вивести результат у форматі JSON.")

    # status
    p_status = subparsers.add_parser(
        "status",
        parents=[common_sub],
        help="Перевірити стан локальних даних і готовність моделей.",
    )
    p_status.add_argument("--json", action="store_true", help="Вивести статус у форматі JSON.")

    # sync
    p_sync = subparsers.add_parser(
        "sync",
        parents=[common_sub],
        help="Синхронізувати знімки Kyiv Digital та датасет сусідніх областей.",
    )
    p_sync.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Примусово перезавантажити файли, навіть якщо кеш вже існує.",
    )
    p_sync.add_argument("--json", action="store_true", help="Вивести результат у форматі JSON.")

    # history
    p_hist = subparsers.add_parser(
        "history",
        parents=[common_sub],
        help="Показати останні тривоги в Києві та старти у сусідніх областях.",
    )
    p_hist.add_argument(
        "-n",
        "--limit",
        type=int,
        default=10,
        help="Скільки останніх записів показати (за замовчуванням 10).",
    )
    p_hist.add_argument(
        "-r",
        "--refresh",
        action="store_true",
        help="Оновити дані перед показом історії.",
    )
    p_hist.add_argument("--offline", action="store_true", help="Тільки локальний кеш.")
    p_hist.add_argument("--json", action="store_true", help="Вивести у форматі JSON.")

    # train
    p_train = subparsers.add_parser(
        "train",
        parents=[common_sub],
        help="Навчити всі моделі, оцінити на Test та оновити звіти й графіки.",
    )
    p_train.add_argument(
        "-r",
        "--refresh",
        action="store_true",
        help="Оновити обидва датасети перед навчанням, навіть якщо вони свіжі.",
    )
    p_train.add_argument(
        "--offline",
        action="store_true",
        help="Навчати на локальному кеші, навіть якщо він старий (без мережі).",
    )
    p_train.add_argument(
        "--latest",
        action="store_true",
        help="Використати найсвіжіші 28 діб до знімка як Test спліт.",
    )
    p_train.add_argument(
        "--no-production-refit",
        action="store_true",
        help="Не перенавчати робочі моделі на всіх даних (використати моделі з оцінки).",
    )
    p_train.add_argument(
        "--split-end",
        type=str,
        default=None,
        help="Власна UTC-межа кінця Test спліту (наприклад '2026-10-12 14:00:00').",
    )

    # backtest
    p_bt = subparsers.add_parser(
        "backtest",
        parents=[common_sub],
        help="Walk-forward бектест: перенавчання й оцінка на кількох послідовних вікнах.",
    )
    p_bt.add_argument("-n", "--windows", type=int, default=10, help="Кількість тестових вікон (за замовчуванням 10).")
    p_bt.add_argument("--window-days", type=int, default=28, help="Довжина вікна в добах (за замовчуванням 28).")
    p_bt.add_argument("-r", "--refresh", action="store_true", help="Оновити обидва датасети перед бектестом.")
    p_bt.add_argument("--json", action="store_true", help="Вивести підсумок у форматі JSON.")

    # reset
    p_reset = subparsers.add_parser(
        "reset",
        parents=[common_sub],
        help="Видалити локальний кеш даних і навчені моделі (чистий старт з нуля).",
    )
    p_reset.add_argument("--json", action="store_true", help="Вивести результат у форматі JSON.")

    return parser


def _normalize_argv(argv: List[str]) -> List[str]:
    known_cmds = {"predict", "status", "sync", "history", "train", "backtest", "reset"}
    value_flags = {
        "-t",
        "--timestamp",
        "--tz",
        "--timezone",
        "--model-path",
        "--split-end",
        "-n",
        "--limit",
        "--windows",
        "--window-days",
    }
    if not argv:
        return ["predict"]
    first = argv[0]
    if first in known_cmds or first in {"-h", "--help"}:
        return argv

    skip_next = False
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        if tok in value_flags:
            skip_next = True
            continue
        if tok in known_cmds:
            return argv

    if first.startswith("-"):
        return ["predict", *argv]
    return argv


def main(argv: Optional[List[str]] = None, service: Optional[AlertForecastService] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    norm_argv = _normalize_argv(raw_argv)

    parser = _build_parser()
    args = parser.parse_args(norm_argv)

    cmd = args.command or "predict"
    log_level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
        force=True,
    )

    color_enabled = (
        sys.stdout.isatty()
        and os.environ.get("NO_COLOR") is None
        and not getattr(args, "no_color", False)
    )
    pal = _Palette(enabled=color_enabled)
    svc = service or AlertForecastService()

    try:
        resolve_timezone(args.timezone)

        if cmd == "predict":
            progress_cb = _make_stderr_progress(pal)
            bootstrapped = False
            if (
                not args.offline
                and args.model_path is None
                and not (svc.models_dir / ONSET_FILE).exists()
            ):
                print(
                    "⚡ Перший запуск з нуля: завантажую свіжі дані та навчаю моделі...",
                    file=sys.stderr,
                    flush=True,
                )
                run_training(
                    refresh=args.force_refresh,
                    snapshots_dir=svc.snapshots_dir,
                    volunteer_path=svc.volunteer_path,
                    reports_dir=svc.models_dir.parent,
                    progress_callback=progress_cb,
                    max_age_seconds=TRAIN_DATA_MAX_AGE_SECONDS,
                    quiet=True,
                )
                bootstrapped = True

            res = svc.predict(
                timestamp=args.timestamp,
                auto_refresh=not args.offline,
                force_refresh=False if bootstrapped else args.force_refresh,
                offline=args.offline,
                model_path=args.model_path,
                tz=args.timezone,
            )
            if args.json:
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(render_forecast(res, pal))
            return 0

        if cmd == "status":
            st = svc.status(tz=args.timezone)
            if args.json:
                print(json.dumps(st.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(render_status(st, pal))
            return 0

        if cmd == "sync":
            print("⏳ Синхронізація Kyiv Digital та eTryvoga...", file=sys.stderr, flush=True)
            st = svc.sync(
                force=args.force,
                progress_callback=_make_stderr_progress(pal),
                tz=args.timezone,
            )
            if args.json:
                print(json.dumps(st.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(render_status(st, pal))
            return 0

        if cmd == "history":
            hist = svc.history(
                limit=args.limit,
                refresh=args.refresh,
                offline=args.offline,
                tz=args.timezone,
            )
            if args.json:
                print(json.dumps(hist, indent=2, ensure_ascii=False))
            else:
                print(render_history(hist, pal))
            return 0

        if cmd == "train":
            if args.offline and not (get_latest_snapshot(svc.snapshots_dir) and svc.volunteer_path.exists()):
                raise DataStaleError(
                    "Локального кешу даних немає, тому навчити моделі без мережі не вийде.",
                    hint="Запустіть `./kyiv-forecast train` без `--offline`.",
                )
            run_training(
                refresh=args.refresh,
                latest=args.latest,
                split_end=args.split_end,
                snapshots_dir=svc.snapshots_dir,
                volunteer_path=svc.volunteer_path,
                reports_dir=svc.models_dir.parent,
                progress_callback=_make_stderr_progress(pal),
                production_refit=not args.no_production_refit,
                max_age_seconds=None if args.offline else TRAIN_DATA_MAX_AGE_SECONDS,
            )
            return 0

        if cmd == "backtest":
            summary = run_backtest(
                n_windows=args.windows,
                window_days=args.window_days,
                refresh=args.refresh,
                snapshots_dir=svc.snapshots_dir,
                volunteer_path=svc.volunteer_path,
                reports_dir=svc.models_dir.parent,
                progress_callback=_make_stderr_progress(pal),
                quiet=args.json,
            )
            if args.json:
                print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if cmd == "reset":
            removed = svc.reset_cache()
            if args.json:
                print(json.dumps(removed, indent=2, ensure_ascii=False))
            else:
                print(
                    f"🧹 Кеш очищено (знімків: {removed['snapshots_removed']}, "
                    f"CSV сусідів: {removed['volunteer_removed']}, "
                    f"артефактів моделей: {removed['models_removed']}).\n"
                    "💡 Запустіть `./kyiv-forecast` для завантаження даних та навчання з нуля."
                )
            return 0

        parser.print_help()
        return 2

    except ForecastError as err:
        print(f"\n❌ Помилка: {err.message}", file=sys.stderr)
        if err.hint:
            print(f"💡 Підказка: {err.hint}", file=sys.stderr)
        return 1
    except requests.RequestException as exc:
        print(f"\n❌ Помилка: не вдалося завантажити дані ({type(exc).__name__}).", file=sys.stderr)
        print("💡 Підказка: перевірте інтернет або додайте `--offline`, щоб взяти локальний кеш.", file=sys.stderr)
        return 1
    except Exception as exc:
        if getattr(args, "debug", False):
            raise
        print(f"\n❌ Непередбачена помилка: {exc}", file=sys.stderr)
        print("💡 Запустіть з `--debug`, щоб побачити повний стек виклику.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
