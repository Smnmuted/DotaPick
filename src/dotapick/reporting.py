"""Markdown & interactive self-contained HTML+SVG research report generator."""

from __future__ import annotations

from html import escape
from pathlib import Path

from dotapick.analytics import AnalyticsEngine, ResearchSummary
from dotapick.storage import TelemetryStore


def _svg_bar_chart(
    items: list[tuple[str, float]],
    title: str,
    unit: str = "",
    bar_color: str = "#38bdf8",
    width: int = 760,
    height: int = 260,
) -> str:
    if not items:
        return "<p>Недостаточно данных для графика.</p>"

    pad_l, pad_r, pad_t, pad_b = 52, 20, 38, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_val = max(v for _, v in items) or 1.0
    bar_w = max(8.0, (plot_w / len(items)) * 0.72)
    step = plot_w / len(items)

    bars = []
    for i, (label, val) in enumerate(items):
        bh = (val / max_val) * plot_h
        x = pad_l + i * step + (step - bar_w) / 2.0
        y = pad_t + (plot_h - bh)
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'rx="4" fill="{bar_color}"><title>{escape(label)}: {val:.1f}{unit}</title></rect>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{escape(label)}</text>'
        )
        if len(items) <= 10 or i % 2 == 0:
            bars.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{max(pad_t - 4, y - 5):.1f}" '
                f'text-anchor="middle" fill="#e2e8f0" font-size="10">{val:.0f}{unit}</text>'
            )

    return f"""
    <svg viewBox="0 0 {width} {height}" width="100%" style="background:#0f172a;border-radius:12px;">
      <text x="{pad_l}" y="22" fill="#f8fafc" font-size="14" font-weight="600">{escape(title)}</text>
      <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155" />
      {"".join(bars)}
    </svg>
    """


def render_markdown_report(summary: ResearchSummary) -> str:
    lines = [
        "# DotaPick — Аналитический отчёт и исследование данных",
        "",
        "## 1. Ключевые метрики (KPI)",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Всего найденных/принятых матчей | **{summary.total_events}** |",
        f"| Завершённых матчей с исходом (GSI) | **{summary.completed_matches}** |",
        f"| Общий винрейт | **{summary.overall_winrate_pct}%** |",
        f"| Доля доджей (9/10 не загрузились) | **{summary.dodge_rate_pct}%** |",
        f"| Среднее время поиска (95% Bootstrap CI) | **{summary.avg_queue_sec}с** ({summary.queue_ci_95[0]}с – {summary.queue_ci_95[1]}с) |",
        f"| Медиана / P90 времени поиска | **{summary.median_queue_sec}с / {summary.p90_queue_sec}с** |",
        f"| Средняя задержка автопринятия | **{summary.avg_accept_latency_ms} мс** |",
        f"| Средняя уверенность CV-детектора | **{summary.avg_cv_confidence:.1%}** |",
        "",
        "## 2. Проверка статистических гипотез",
        "",
        "| ID | Гипотеза | Группа A | Группа B | Тест | p-value | Значимо (α=0.05) |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in summary.hypotheses:
        sig = "✅ Да" if h.significant else "➖ Нет"
        lines.append(
            f"| {h.id} | {h.title} | {h.metric_a} | {h.metric_b} | "
            f"{h.statistic_name}={h.statistic_value} | {h.p_value:.4f} | {sig} |"
        )

    lines.extend(
        [
            "",
            "## 3. Кривая усталости в сессии (Session Fatigue Curve)",
            "",
            "| Игра в сессии | Матчей | Винрейт | Средний KDA | Средний GPM |",
            "|---|---|---|---|---|",
        ]
    )
    for row in summary.fatigue_curve:
        lines.append(
            f"| #{row['game_index']} | {row['matches']} | **{row['winrate_pct']}%** | "
            f"{row['avg_kda']} | {row['avg_gpm']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Сравнение очередей по ролям (Role Queue)",
            "",
            "| Роль | Событий | Средний поиск | Медиана | Доджи 9/10 | Винрейт | Средний GPM |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for row in summary.role_stats:
        lines.append(
            f"| {row['role']} | {row['events']} | {row['avg_queue_sec']}с | "
            f"{row['median_queue_sec']}с | {row['dodge_rate_pct']}% | "
            f"**{row['winrate_pct']}%** | {row['avg_gpm']:.0f} |"
        )

    lines.extend(["", "## 5. Выводы и рекомендации", ""])
    for rec in summary.recommendations:
        lines.append(f"- {rec}")

    return "\n".join(lines) + "\n"


def render_html_dashboard(summary: ResearchSummary) -> str:
    hourly_chart = _svg_bar_chart(
        [(f"{h['hour']:02d}", float(h["avg_queue_sec"])) for h in summary.hourly_stats],
        title="Среднее время поиска матча по часам суток (сек)",
        unit="с",
        bar_color="#38bdf8",
    )
    fatigue_chart = _svg_bar_chart(
        [(f"Игра #{r['game_index']}", float(r["winrate_pct"])) for r in summary.fatigue_curve],
        title="Кривая усталости: Винрейт по номеру игры в сессии (%)",
        unit="%",
        bar_color="#22c55e",
    )

    hyp_rows = []
    for h in summary.hypotheses:
        badge = (
            '<span class="badge sig">Значимо (p &lt; 0.05)</span>'
            if h.significant
            else '<span class="badge nosig">Незначимо</span>'
        )
        hyp_rows.append(
            f"<tr><td><b>{escape(h.id)}</b></td><td>{escape(h.title)}</td>"
            f"<td>{escape(h.metric_a)}<br/>{escape(h.metric_b)}</td>"
            f"<td>{escape(h.statistic_name)} = {h.statistic_value}<br/>p = {h.p_value:.4f}</td>"
            f"<td>{badge}<div class='note'>{escape(h.interpretation)}</div></td></tr>"
        )

    rec_items = "".join(f"<li>{escape(r)}</li>" for r in summary.recommendations)

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DotaPick Analytics &amp; Research Dashboard</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; background: #020617; color: #e2e8f0; margin: 0; padding: 28px; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 28px; color: #f8fafc; }}
    .sub {{ color: #94a3b8; margin-bottom: 24px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 24px; }}
    .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 16px; }}
    .card .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: .04em; }}
    .card .val {{ font-size: 26px; font-weight: 700; margin-top: 6px; color: #38bdf8; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
    @media (max-width: 860px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
    table {{ width: 100%; border-collapse: collapse; background: #0f172a; border-radius: 12px; overflow: hidden; }}
    th, td {{ padding: 12px 14px; border-bottom: 1px solid #1e293b; text-align: left; font-size: 13px; vertical-align: top; }}
    th {{ background: #1e293b; color: #cbd5e1; }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .sig {{ background: #14532d; color: #86efac; }}
    .nosig {{ background: #1e293b; color: #94a3b8; }}
    .note {{ color: #94a3b8; font-size: 12px; margin-top: 4px; }}
    ul {{ line-height: 1.7; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>DotaPick — Аналитика матчей и исследование данных</h1>
    <div class="sub">Автопринятие матчей Dota 2 • Game State Integration • Статистический анализ сессий</div>
    <div class="kpis">
      <div class="card"><div class="label">Принято матчей</div><div class="val">{summary.total_events}</div></div>
      <div class="card"><div class="label">Общий винрейт</div><div class="val" style="color:#22c55e">{summary.overall_winrate_pct}%</div></div>
      <div class="card"><div class="label">Средний поиск</div><div class="val">{summary.avg_queue_sec}с</div></div>
      <div class="card"><div class="label">Доджи 9/10</div><div class="val" style="color:#f59e0b">{summary.dodge_rate_pct}%</div></div>
      <div class="card"><div class="label">Реакция CV</div><div class="val">{summary.avg_accept_latency_ms} мс</div></div>
    </div>
    <div class="grid2">
      <div class="card">{hourly_chart}</div>
      <div class="card">{fatigue_chart}</div>
    </div>
    <div class="card" style="margin-bottom:24px;">
      <h2 style="margin-top:0;font-size:18px;">Проверка статистических гипотез</h2>
      <table>
        <thead><tr><th>ID</th><th>Гипотеза</th><th>Сравнение групп</th><th>Статистика</th><th>Вывод</th></tr></thead>
        <tbody>{"".join(hyp_rows)}</tbody>
      </table>
    </div>
    <div class="card">
      <h2 style="margin-top:0;font-size:18px;">Ключевые рекомендации</h2>
      <ul>{rec_items}</ul>
    </div>
  </div>
</body>
</html>
"""


def generate_full_report(store: TelemetryStore, output_dir: str | Path) -> dict[str, Path]:
    """Run analytics and write Markdown report, HTML dashboard, and CSV datasets."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    engine = AnalyticsEngine(store)
    summary = engine.analyze()

    md_path = out / "research_report.md"
    html_path = out / "dashboard.html"
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    html_path.write_text(render_html_dashboard(summary), encoding="utf-8")

    csv_paths = store.export_csv(out)
    return {
        "markdown": md_path,
        "html": html_path,
        **csv_paths,
    }
