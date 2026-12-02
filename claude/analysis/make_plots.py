#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Графики по замерам Claude (отдельная прямая для каждой сессии):
  plots/regression.png — точки, прямые, 95% доверительные полосы
  plots/residuals.png  — остатки

Запуск (из папки claude/):  python analysis/make_plots.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import CSV_PATH, ROOT, fit, load

try:
    from scipy import stats
except ImportError:  # без scipy — t-критическое для 1 степени свободы
    stats = None

PLOTS = os.path.join(ROOT, "plots")
COLORS = ["#7b4fb3", "#d1495b", "#00798c", "#2e8540", "#edae49"]
CHARS_PER_TOKEN = 4.0  # для подписи легенды; английская проза


def t_crit(dof):
    return stats.t.ppf(0.975, dof) if stats else 12.706


def main():
    os.makedirs(PLOTS, exist_ok=True)
    sessions = load(CSV_PATH)

    fig, ax = plt.subplots(figsize=(9.5, 6))
    fig_r, ax_r = plt.subplots(figsize=(9.5, 4))
    for color, ((session, model), rows) in zip(COLORS, sessions.items()):
        x = np.array([r["chars"] for r in rows])
        y = np.array([r["dt"] for r in rows])
        a, b, _, r2, res = fit(x, y)
        x_line = np.linspace(0, x.max() * 1.15, 200)
        label = f"{model}, {session}"
        ax.scatter(x, y, s=95, color=color, zorder=3,
                   label=f"{label}: {1 / b:.1f} симв/с ≈ {1 / b / CHARS_PER_TOKEN:.0f} ток/с")
        ax.plot(x_line, a + b * x_line, color=color, lw=2, alpha=0.85,
                label=f"  dt = {a:.1f} + {b * 1000:.2f}·L   (R² = {r2:.4f})")
        n = len(x)
        if n > 2:
            s = np.sqrt((res ** 2).sum() / (n - 2))
            band = t_crit(n - 2) * s * np.sqrt(
                1 / n + (x_line - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
            ax.fill_between(x_line, a + b * x_line - band, a + b * x_line + band,
                            color=color, alpha=0.12)
        for r in rows:
            ax.annotate(r["point"], (r["chars"], r["dt"]), textcoords="offset points",
                        xytext=(8, -14), fontsize=9, color=color)
        ax_r.scatter(x, res, s=95, color=color, label=label, zorder=3)

    ax.set_xlabel("Длина нагрузки L, символов")
    ax.set_ylabel("Время окна dt, секунды")
    ax.set_title("Claude: время генерации против длины нагрузки")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "regression.png"), dpi=150)

    ax_r.axhline(0, color="#555555", lw=1.2)
    ax_r.set_xlabel("Длина нагрузки L, символов")
    ax_r.set_ylabel("Остаток, секунды")
    ax_r.set_title("Claude: остатки регрессий")
    ax_r.legend(loc="upper right", fontsize=9)
    ax_r.grid(alpha=0.3)
    fig_r.tight_layout()
    fig_r.savefig(os.path.join(PLOTS, "residuals.png"), dpi=150)
    print("Сохранено: plots/regression.png, plots/residuals.png")


if __name__ == "__main__":
    main()
