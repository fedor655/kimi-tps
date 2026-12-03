#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сводный график: скорость генерации всех моделей в токенах/с.

Полоса — диапазон пересчёта символов в токены (у каждой модели свой язык
нагрузок, поэтому свой диапазон символов на токен), точка — центральная оценка.
Числа в символах/с взяты из README папок моделей (их считает analyze.py).

Запуск из корня репозитория:  python analysis/overview.py
Результат: plots/overview-light.png и plots/overview-dark.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "plots")

# (подпись, модель-семейство, симв/с, (мин, центр, макс) симв/токен)
RU = (3.5, 3.0, 2.8)   # русская проза: 2,8 измерено прокси-токенизатором
EN = (4.3, 4.0, 3.5)   # английская проза
ROWS = [
    ("Claude Opus 5.5 · 02.12.2026",            "Claude", 255.3, EN),
    ("Kimi · сессия C, чистые окна · 05.11",    "Kimi",   285.4, RU),
    ("Kimi · сессия C, вся серия · 05.11",      "Kimi",    82.9, RU),
    ("Kimi K2.8 · сессия B · 01.11",            "Kimi",    66.2, RU),
    ("Kimi · сессия A · 31.10",                 "Kimi",    56.5, RU),
]

THEMES = {
    "light": dict(bg="#ffffff", text="#191919", text2="#666666", grid="#e5e5e5",
                  Kimi="#257de0", Claude="#f47230"),
    "dark":  dict(bg="#0d1117", text="#efefef", text2="#9c9c9c", grid="#30363d",
                  Kimi="#338ced", Claude="#e76624"),
}


def draw(theme):
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])

    for i, (label, fam, cps, (lo_cpt, mid_cpt, hi_cpt)) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        lo, mid, hi = cps / lo_cpt, cps / mid_cpt, cps / hi_cpt
        ax.plot([lo, hi], [y, y], color=t[fam], lw=6, solid_capstyle="round", alpha=0.35)
        ax.plot([mid], [y], "o", ms=8, color=t[fam], mec=t["bg"], mew=2)
        ax.text(hi + 2.5, y, f"≈ {mid:.0f} ток/с", va="center", fontsize=9, color=t["text"])

    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([r[0] for r in ROWS][::-1], fontsize=9, color=t["text"])
    ax.set_xlim(0, 120)
    ax.set_xlabel("токенов в секунду (полоса — диапазон пересчёта символов в токены)",
                  fontsize=8.5, color=t["text2"])
    ax.tick_params(axis="x", colors=t["text2"], labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("LLM-TPS: скорость генерации, измеренная моделью изнутри диалога",
                 loc="left", fontsize=11, color=t["text"], pad=10)

    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"overview-{theme}.png")
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    for th in THEMES:
        draw(th)
