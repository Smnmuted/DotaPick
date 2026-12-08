"""Data Science & Statistical Research Engine for DotaPick telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dotapick.storage import TelemetryStore


def _normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Compute Welch's two-sample t-statistic and two-sided normal-approx p-value."""
    if len(a) < 2 or len(b) < 2:
        return 0.0, 1.0
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    se = math.sqrt(var_a / len(a) + var_b / len(b))
    if se <= 1e-12:
        return 0.0, 1.0
    t_stat = (float(np.mean(a)) - float(np.mean(b))) / se
    return round(t_stat, 4), round(_normal_two_sided_p(t_stat), 5)


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Two-proportion Z-test for comparing winrates across two cohorts."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z = (p1 - p2) / se
    return round(z, 4), round(_normal_two_sided_p(z), 5)


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric bootstrap confidence interval for the mean."""
    if len(values) == 0:
        return (0.0, 0.0)
    if len(values) == 1:
        v = float(values[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return round(low, 2), round(high, 2)


@dataclass
class HypothesisResult:
    id: str
    title: str
    metric_a: str
    metric_b: str
    statistic_name: str
    statistic_value: float
    p_value: float
    significant: bool
    interpretation: str


@dataclass
class ResearchSummary:
    total_events: int = 0
    completed_matches: int = 0
    dodge_rate_pct: float = 0.0
    overall_winrate_pct: float = 0.0
    avg_queue_sec: float = 0.0
    median_queue_sec: float = 0.0
    p90_queue_sec: float = 0.0
    queue_ci_95: tuple[float, float] = (0.0, 0.0)
    avg_accept_latency_ms: float = 0.0
    avg_cv_confidence: float = 0.0
    best_hour_winrate: dict[str, Any] = field(default_factory=dict)
    fastest_hour_queue: dict[str, Any] = field(default_factory=dict)
    hourly_stats: list[dict[str, Any]] = field(default_factory=list)
    role_stats: list[dict[str, Any]] = field(default_factory=list)
    fatigue_curve: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[HypothesisResult] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


class AnalyticsEngine:
    """Computes operational KPIs, EDA breakdowns, and statistical hypothesis tests."""

    def __init__(self, store: TelemetryStore) -> None:
        self.store = store

    def analyze(self) -> ResearchSummary:
        df = self.store.load_joined_df()
        summary = ResearchSummary()
        if df.empty:
            summary.recommendations.append(
                "Нет собранных данных. Запустите сбор телеметрии или сгенерируйте демо-датасет: `dotapick demo`."
            )
            return summary

        summary.total_events = int(len(df))
        summary.dodge_rate_pct = round(float(df["was_dodged"].mean() * 100.0), 2)

        q_vals = df["queue_wait_sec"].dropna().to_numpy(dtype=float)
        summary.avg_queue_sec = round(float(np.mean(q_vals)), 1)
        summary.median_queue_sec = round(float(np.median(q_vals)), 1)
        summary.p90_queue_sec = round(float(np.quantile(q_vals, 0.90)), 1)
        summary.queue_ci_95 = bootstrap_ci(q_vals)

        lat_vals = df["accept_latency_ms"].dropna().to_numpy(dtype=float)
        summary.avg_accept_latency_ms = round(float(np.mean(lat_vals)), 1) if len(lat_vals) else 0.0

        conf_vals = df["confidence_score"].dropna().to_numpy(dtype=float)
        summary.avg_cv_confidence = round(float(np.mean(conf_vals)), 3) if len(conf_vals) else 0.0

        # Completed matches with known win/loss
        completed = df[df["result"].isin(["win", "loss"])].copy()
        summary.completed_matches = int(len(completed))
        if not completed.empty:
            completed["is_win"] = (completed["result"] == "win").astype(int)
            completed["kda"] = (completed["kills"] + completed["assists"]) / np.maximum(
                completed["deaths"], 1
            )
            summary.overall_winrate_pct = round(float(completed["is_win"].mean() * 100.0), 2)

        # 1. Hourly profile
        for hour, grp in df.groupby("hour_of_day"):
            comp_h = grp[grp["result"].isin(["win", "loss"])]
            wr = (
                round(float((comp_h["result"] == "win").mean() * 100.0), 1)
                if len(comp_h) > 0
                else None
            )
            summary.hourly_stats.append(
                {
                    "hour": int(hour),
                    "events": int(len(grp)),
                    "avg_queue_sec": round(float(grp["queue_wait_sec"].mean()), 1),
                    "dodge_rate_pct": round(float(grp["was_dodged"].mean() * 100.0), 1),
                    "completed": int(len(comp_h)),
                    "winrate_pct": wr,
                }
            )
        summary.hourly_stats.sort(key=lambda r: r["hour"])

        viable_hours = [h for h in summary.hourly_stats if h["events"] >= 3]
        if viable_hours:
            summary.fastest_hour_queue = min(viable_hours, key=lambda h: h["avg_queue_sec"])
        viable_wr = [h for h in summary.hourly_stats if h["completed"] >= 5 and h["winrate_pct"] is not None]
        if viable_wr:
            summary.best_hour_winrate = max(viable_wr, key=lambda h: float(h["winrate_pct"]))

        # 2. Role queue breakdown
        if "role_queue" in df.columns:
            for role, grp in df.groupby("role_queue"):
                comp_r = grp[grp["result"].isin(["win", "loss"])]
                wr = (
                    round(float((comp_r["result"] == "win").mean() * 100.0), 1)
                    if len(comp_r) > 0
                    else 0.0
                )
                avg_gpm = round(float(comp_r["gpm"].mean()), 0) if len(comp_r) > 0 else 0.0
                summary.role_stats.append(
                    {
                        "role": str(role),
                        "events": int(len(grp)),
                        "avg_queue_sec": round(float(grp["queue_wait_sec"].mean()), 1),
                        "median_queue_sec": round(float(grp["queue_wait_sec"].median()), 1),
                        "dodge_rate_pct": round(float(grp["was_dodged"].mean() * 100.0), 1),
                        "winrate_pct": wr,
                        "avg_gpm": avg_gpm,
                    }
                )

        # 3. Session fatigue curve (game #1, #2, #3, #4, #5+)
        if not completed.empty:
            completed["game_bucket"] = completed["game_index_in_session"].clip(upper=5)
            for idx_val, grp in completed.groupby("game_bucket"):
                label = f"{int(idx_val)}+" if int(idx_val) == 5 else str(int(idx_val))
                summary.fatigue_curve.append(
                    {
                        "game_index": label,
                        "matches": int(len(grp)),
                        "winrate_pct": round(float(grp["is_win"].mean() * 100.0), 1),
                        "avg_kda": round(float(grp["kda"].mean()), 2),
                        "avg_gpm": round(float(grp["gpm"].mean()), 0),
                    }
                )

        # 4. Statistical Hypothesis Tests
        # H1: Queue Wait Time vs Winrate
        if len(completed) >= 12:
            med_q = float(completed["queue_wait_sec"].median())
            short_q = completed[completed["queue_wait_sec"] <= med_q]
            long_q = completed[completed["queue_wait_sec"] > med_q]
            z_q, p_q = two_proportion_z_test(
                int(short_q["is_win"].sum()),
                len(short_q),
                int(long_q["is_win"].sum()),
                len(long_q),
            )
            wr_short = short_q["is_win"].mean() * 100.0 if len(short_q) else 0.0
            wr_long = long_q["is_win"].mean() * 100.0 if len(long_q) else 0.0
            summary.hypotheses.append(
                HypothesisResult(
                    id="H1",
                    title="Влияние долгого поиска на винрейт (Short vs Long Queue)",
                    metric_a=f"Короткий поиск (≤{med_q:.0f}с): {wr_short:.1f}% WR (n={len(short_q)})",
                    metric_b=f"Долгий поиск (>{med_q:.0f}с): {wr_long:.1f}% WR (n={len(long_q)})",
                    statistic_name="Z-stat",
                    statistic_value=z_q,
                    p_value=p_q,
                    significant=p_q < 0.05,
                    interpretation=(
                        "Статистически значимая разница: долгий поиск коррелирует со снижением винрейта."
                        if p_q < 0.05 and wr_long < wr_short
                        else "Статистически значимого влияния длительности поиска на исход не выявлено (p ≥ 0.05)."
                    ),
                )
            )

        # H2: Session Fatigue (Games 1-2 vs Games 3+)
        if len(completed) >= 12:
            fresh = completed[completed["game_index_in_session"] <= 2]
            tired = completed[completed["game_index_in_session"] >= 3]
            if len(fresh) >= 5 and len(tired) >= 5:
                z_f, p_f = two_proportion_z_test(
                    int(fresh["is_win"].sum()),
                    len(fresh),
                    int(tired["is_win"].sum()),
                    len(tired),
                )
                wr_fresh = fresh["is_win"].mean() * 100.0
                wr_tired = tired["is_win"].mean() * 100.0
                summary.hypotheses.append(
                    HypothesisResult(
                        id="H2",
                        title="Эффект усталости в сессии (Игры 1–2 vs Игры 3+)",
                        metric_a=f"Свежие игры (1–2): {wr_fresh:.1f}% WR (n={len(fresh)})",
                        metric_b=f"Поздние игры (3+): {wr_tired:.1f}% WR (n={len(tired)})",
                        statistic_name="Z-stat",
                        statistic_value=z_f,
                        p_value=p_f,
                        significant=p_f < 0.05,
                        interpretation=(
                            f"Подтверждён эффект усталости: винрейт падает на {wr_fresh - wr_tired:.1f} п.п. после 2-й игры."
                            if p_f < 0.05 and wr_tired < wr_fresh
                            else "Выраженного статистически значимого падения винрейта в длинных сессиях нет."
                        ),
                    )
                )

        # H3: Prime Time (18-23) vs Off-Peak Queue Time
        prime = df[df["hour_of_day"].between(18, 23)]["queue_wait_sec"].to_numpy(dtype=float)
        offpeak = df[~df["hour_of_day"].between(18, 23)]["queue_wait_sec"].to_numpy(dtype=float)
        if len(prime) >= 5 and len(offpeak) >= 5:
            t_p, p_p = welch_t_test(prime, offpeak)
            summary.hypotheses.append(
                HypothesisResult(
                    id="H3",
                    title="Скорость поиска: Прайм-тайм (18–23ч) vs Остальное время",
                    metric_a=f"Прайм-тайм: {np.mean(prime):.1f}с (n={len(prime)})",
                    metric_b=f"Не прайм-тайм: {np.mean(offpeak):.1f}с (n={len(offpeak)})",
                    statistic_name="Welch t",
                    statistic_value=t_p,
                    p_value=p_p,
                    significant=p_p < 0.05,
                    interpretation=(
                        "В прайм-тайм игры находятся статистически быстрее благодаря высокому онлайну."
                        if p_p < 0.05 and np.mean(prime) < np.mean(offpeak)
                        else "Разница во времени поиска между прайм-таймом и остальным временем статистически незначима."
                    ),
                )
            )

        # Actionable Recommendations
        if summary.fastest_hour_queue:
            summary.recommendations.append(
                f"Самый быстрый поиск: в {summary.fastest_hour_queue['hour']:02d}:00 "
                f"(среднее {summary.fastest_hour_queue['avg_queue_sec']} сек)."
            )
        if summary.best_hour_winrate:
            summary.recommendations.append(
                f"Пик продуктивности: в {summary.best_hour_winrate['hour']:02d}:00 "
                f"(винрейт {summary.best_hour_winrate['winrate_pct']}% на {summary.best_hour_winrate['completed']} играх)."
            )
        for h in summary.hypotheses:
            if h.id == "H2" and h.significant:
                summary.recommendations.append(
                    "Рекомендация по дисциплине: ограничивать рейтинговую сессию 2–3 играми с перерывом — "
                    "статистика подтверждает просадку винрейта на 3+ игре."
                )

        return summary

    def telegram_summary(self) -> str:
        """Compact HTML summary formatted for the /stats Telegram command."""
        s = self.analyze()
        if s.total_events == 0:
            return "📉 Пока нет данных телеметрии. Сыграйте хотя бы 1 матч с DotaPick."

        lines = [
            "📈 <b>Аналитика DotaPick</b>",
            f"• Принято матчей: <b>{s.total_events}</b> (доджей 9/10: <b>{s.dodge_rate_pct}%</b>)",
            f"• Завершено игр: <b>{s.completed_matches}</b> | Винрейт: <b>{s.overall_winrate_pct}%</b>",
            f"• Поиск: средн. <b>{s.avg_queue_sec}с</b> | медиана <b>{s.median_queue_sec}с</b> | P90 <b>{s.p90_queue_sec}с</b>",
            f"• Реакция автопринятия: <b>{s.avg_accept_latency_ms} мс</b> (CV: {s.avg_cv_confidence:.0%})",
        ]
        if s.recommendations:
            lines.append("\n💡 <b>Инсайты:</b>")
            for rec in s.recommendations[:3]:
                lines.append(f"  – {rec}")
        return "\n".join(lines)
