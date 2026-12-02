#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Анализ замеров скорости генерации Claude.

Читает data/measurements.csv и для каждой сессии (столбец `session`)
строит отдельную линейную регрессию
    dt = a + b * chars
где a — накладные расходы окна (свободный член), b — цена символа (наклон).
Разные заходы в одну прямую не смешиваются.

Запуск (из папки claude/):  python analysis/analyze.py
"""
import csv
import os
from collections import OrderedDict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "data", "measurements.csv")

# Нагрузки — английская проза: для неё типично 3.5..4.3 символа на токен.
# Токенизатора Claude изнутри нет, поэтому это эвристика.
CHARS_PER_TOKEN = (3.5, 4.0, 4.3)


def load(path):
    sessions = OrderedDict()
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["session"], row["model"])
            sessions.setdefault(key, []).append({
                "point": row["point"],
                "chars": float(row["chars"]),
                "dt": float(row["dt_seconds"]),
            })
    return sessions


def fit(x, y):
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    ss_res = float((res ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    s_err = (np.sqrt(ss_res / (n - 2)) / np.sqrt(((x - x.mean()) ** 2).sum())
             if n > 2 else float("nan"))
    return a, b, s_err, r2, res


def main():
    for (session, model), rows in load(CSV_PATH).items():
        x = np.array([r["chars"] for r in rows])
        y = np.array([r["dt"] for r in rows])
        a, b, s_err, r2, res = fit(x, y)
        cps, cps_err = 1.0 / b, s_err / b ** 2
        print(f"{'=' * 66}\n{model}, сессия {session} — {len(rows)} точек")
        for r, e in zip(rows, res):
            print(f"  точка {r['point']:3s} {int(r['chars']):5d} симв  {r['dt']:7.2f} с   "
                  f"остаток {e:+.2f} с")
        print(f"  наклон b        = {b * 1000:.2f} ± {s_err * 1000:.2f} мс/символ")
        print(f"  свободный член  = {a:.2f} с (накладные расходы окна)")
        print(f"  R^2             = {r2:.4f}")
        print(f"  скорость потока = {cps:.1f} ± {cps_err:.1f} символов/с")
        for cpt in CHARS_PER_TOKEN:
            print(f"    при {cpt} симв/токен: {cps / cpt:.1f} ± {cps_err / cpt:.1f} ток/с")


if __name__ == "__main__":
    main()
