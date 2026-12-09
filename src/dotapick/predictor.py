"""Live Win-Probability Predictor & Session Tilt/Fatigue Guard.

Closes the loop between collected DotaPick telemetry and real-time decisions:
- Trains an L2-regularized Logistic Regression model (pure NumPy) on the
  player's completed match history when >= 15 matches are available.
- Falls back to an interpretable heuristic baseline on small datasets.
- Evaluates current session fatigue / tilt risk (LOW, MEDIUM, HIGH) from
  losing streak, game number in session, time of day, and queue wait time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from dotapick.models import utc_now
from dotapick.storage import TelemetryStore


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


@dataclass
class ReadinessAssessment:
    predicted_win_prob: float  # 0.0 .. 1.0
    model_type: str  # "logistic_regression" or "heuristic_baseline"
    training_samples: int
    tilt_risk: str  # "LOW", "MEDIUM", "HIGH"
    current_streak: int  # positive = win streak, negative = lose streak
    game_index_in_session: int
    reasons: list[str] = field(default_factory=list)
    recommendation: str = ""

    def format_telegram(self) -> str:
        risk_badge = {
            "LOW": "🟢 Низкий",
            "MEDIUM": "🟡 Средний",
            "HIGH": "🔴 Высокий",
        }.get(self.tilt_risk, self.tilt_risk)

        streak_str = (
            f"+{self.current_streak} побед подряд"
            if self.current_streak > 0
            else f"{abs(self.current_streak)} пораж. подряд"
            if self.current_streak < 0
            else "нейтральная"
        )
        lines = [
            "🧠 <b>Прогноз и Tilt Guard</b>",
            f"• Ожидаемый винрейт следующей игры: <b>{self.predicted_win_prob:.1%}</b>",
            f"• Риск тильта/усталости: <b>{risk_badge}</b>",
            f"• Серия: {streak_str} | Игра в сессии: #{self.game_index_in_session}",
            f"• Модель: <code>{self.model_type}</code> (n={self.training_samples})",
        ]
        if self.reasons:
            lines.append("\n<b>Факторы:</b>")
            for r in self.reasons:
                lines.append(f"  – {r}")
        if self.recommendation:
            lines.append(f"\n💡 {self.recommendation}")
        return "\n".join(lines)


class SessionPredictor:
    """Pure-NumPy L2 logistic regression + Tilt/Fatigue Guard."""

    MIN_SAMPLES_FOR_ML = 15

    def __init__(self, store: TelemetryStore) -> None:
        self.store = store

    @staticmethod
    def _build_features(
        queue_wait_sec: np.ndarray,
        hour_of_day: np.ndarray,
        game_index: np.ndarray,
        is_core: np.ndarray,
    ) -> np.ndarray:
        is_prime = ((hour_of_day >= 18) & (hour_of_day <= 23)).astype(float)
        is_late_night = ((hour_of_day >= 1) & (hour_of_day <= 6)).astype(float)
        q_norm = np.clip(queue_wait_sec / 300.0, 0.0, 3.0)
        g_norm = np.clip((game_index - 1.0) / 4.0, 0.0, 2.0)
        return np.column_stack(
            [
                np.ones(len(queue_wait_sec), dtype=float),  # bias
                q_norm,
                is_prime,
                is_late_night,
                g_norm,
                is_core.astype(float),
            ]
        )

    @staticmethod
    def _fit_logistic(
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 0.25,
        l2: float = 0.05,
        steps: int = 400,
    ) -> np.ndarray:
        w = np.zeros(X.shape[1], dtype=float)
        n = float(len(y))
        for _ in range(steps):
            preds = _sigmoid(X @ w)
            grad = (X.T @ (preds - y)) / n
            # Regularize weights except bias term
            reg = l2 * w
            reg[0] = 0.0
            w -= lr * (grad + reg)
        return w

    def _compute_recent_streak(self, completed_results: list[str]) -> int:
        if not completed_results:
            return 0
        last = completed_results[-1]
        count = 0
        for res in reversed(completed_results):
            if res == last:
                count += 1
            else:
                break
        return count if last == "win" else -count

    def assess(
        self,
        game_index_in_session: int = 1,
        role_queue: str = "Core",
        expected_queue_sec: float = 120.0,
        now: Optional[datetime] = None,
    ) -> ReadinessAssessment:
        now = now or utc_now()
        df = self.store.load_joined_df()
        completed = df[df["result"].isin(["win", "loss"])].copy() if not df.empty else df

        n_samples = int(len(completed))
        streak = (
            self._compute_recent_streak(completed["result"].tolist())
            if n_samples > 0
            else 0
        )

        x_next = self._build_features(
            queue_wait_sec=np.array([expected_queue_sec], dtype=float),
            hour_of_day=np.array([now.hour], dtype=float),
            game_index=np.array([game_index_in_session], dtype=float),
            is_core=np.array([1.0 if role_queue == "Core" else 0.0], dtype=float),
        )

        if n_samples >= self.MIN_SAMPLES_FOR_ML and completed["result"].nunique() == 2:
            y = (completed["result"] == "win").astype(float).to_numpy()
            role_col = completed.get("role_queue", completed.get("outcome_role", "Core"))
            X = self._build_features(
                queue_wait_sec=completed["queue_wait_sec"].fillna(120.0).to_numpy(dtype=float),
                hour_of_day=completed["hour_of_day"].fillna(20).to_numpy(dtype=float),
                game_index=completed["game_index_in_session"].fillna(1).to_numpy(dtype=float),
                is_core=(role_col == "Core").to_numpy(dtype=float),
            )
            weights = self._fit_logistic(X, y)
            win_prob = float(_sigmoid(x_next @ weights)[0])
            model_type = "logistic_regression"
        else:
            # Interpretable baseline before enough personal data is accumulated
            base = 0.52
            if 18 <= now.hour <= 23:
                base += 0.03
            elif 1 <= now.hour <= 6:
                base -= 0.05
            base -= max(0, game_index_in_session - 2) * 0.04
            if expected_queue_sec > 240:
                base -= 0.03
            win_prob = float(np.clip(base, 0.25, 0.78))
            model_type = "heuristic_baseline"

        # Tilt & Fatigue Risk Scoring
        risk_points = 0
        reasons: list[str] = []

        if streak <= -2:
            risk_points += 2
            reasons.append(f"Лузстрик: {abs(streak)} поражений подряд")
        elif streak == -1:
            risk_points += 1
            reasons.append("Предыдущая игра была проиграна")

        if game_index_in_session >= 4:
            risk_points += 2
            reasons.append(f"Длинная сессия (уже игра #{game_index_in_session})")
        elif game_index_in_session == 3:
            risk_points += 1
            reasons.append("3-я игра подряд — возможен спад концентрации")

        if 1 <= now.hour <= 6:
            risk_points += 1
            reasons.append(f"Ночное время ({now.hour:02d}:00) снижает точность решений")

        if win_prob < 0.45:
            risk_points += 1
            reasons.append(f"Низкий прогноз винрейта ({win_prob:.0%}) по вашей статистике")

        if risk_points >= 3:
            tilt_risk = "HIGH"
            recommendation = (
                "Рекомендуется сделать перерыв 20–30 минут и поставить автопринятие на паузу."
            )
        elif risk_points >= 1:
            tilt_risk = "MEDIUM"
            recommendation = "Умеренная нагрузка: лучше сыграть ещё максимум 1 игру и оценить состояние."
        else:
            tilt_risk = "LOW"
            recommendation = "Отличное время и форма для следующей игры!"

        return ReadinessAssessment(
            predicted_win_prob=round(win_prob, 4),
            model_type=model_type,
            training_samples=n_samples,
            tilt_risk=tilt_risk,
            current_streak=streak,
            game_index_in_session=game_index_in_session,
            reasons=reasons,
            recommendation=recommendation,
        )
