"""Vẽ lại các biểu đồ tháng 6 từ tệp đã chấm."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "Ket_qua/Test_thang_6"
INK, GRAY, GRID = "#162C42", "#667890", "#DFE6EB"
COLORS = {"yellow": "#B76504", "green": "#00816B"}


def canvas(title):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    fig.subplots_adjust(left=.073, right=.97, top=.80, bottom=.105, hspace=.58, wspace=.18)
    fig.text(.073, .94, title, fontsize=19, color=INK, weight="bold")
    fig.text(.073, .89, "NYC Taxi   /   Tháng 6 năm 2023   /   Giờ New York",
             fontsize=11, color=GRAY)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.tick_params(length=0, pad=6, colors=INK)
    return fig, axes


def legend(fig, ref):
    handles = [Line2D([], [], color=c, lw=2.5, linestyle=ls, label=label)
               for c, ls, label in [(GRAY, "--", ref), (COLORS["yellow"], "-", "RF Yellow"),
                                    (COLORS["green"], "-", "RF Green")]]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98, .93),
               ncol=3, frameon=False, labelcolor=INK)


def main():
    errors = pd.read_csv(OUT / "errors.csv")
    fig, axes = canvas("Sai số tuyệt đối trung bình theo giờ và vùng")
    legend(fig, "Cùng giờ tuần trước")
    series, rows = canvas("Dự báo và thực tế trong 72 giờ đầu tháng")
    legend(series, "Thực tế")
    for i, (s, color) in enumerate(COLORS.items()):
        subset = errors[errors.service == s]
        for ax, group, title in zip(axes[i], ["hour", "zone"], ["Theo giờ", "Theo mã vùng"]):
            part = subset[subset.group == group]
            x = np.arange(len(part))
            step = 2 if group == "hour" else 1
            ax.set_xticks(x[::step], part.value.iloc[::step])
            ax.set_title(f"{s.title()}   /   {title}", loc="left", color=INK, weight="bold", pad=11)
            ax.set_ylabel("MAE (lượt)", color=INK)
            if group == "hour":
                ax.plot(x, part.baseline_MAE, "--", color=GRAY, lw=2)
                ax.plot(x, part.MAE, color=color, lw=2.5)
            else:
                ax.bar(x, part.MAE, color=color, width=.6)
                ax.hlines(part.baseline_MAE, x-.36, x+.36, color=GRAY, ls="--", lw=2.5)
            ax.set_ylim(0, part.baseline_MAE.max() * 1.15)
        t = pd.read_parquet(OUT / f"{s}_test.parquet")
        # Hai vùng có MAE cao nhất tháng, dùng cùng một khoảng thời gian.
        zones = subset[subset.group == "zone"].nlargest(2, "MAE")
        for ax, zone in zip(rows[i], zones.value):
            part = t[t.zone_id == int(zone)].iloc[:72]
            ax.plot(part.y_true.to_numpy(), color=GRAY, lw=1.8, ls="--")
            ax.plot(part.y_pred.to_numpy(), color=color, lw=2.1)
            ax.set_xticks(np.arange(0, 72, 12), ["01/06", "12h", "02/06", "12h", "03/06", "12h"])
            ax.set_xlim(0, 71)
            ax.set_ylim(bottom=0)
            ax.set_ylabel("Lượt đón", color=INK)
            ax.set_title(f"{s.title()}   /   Vùng {zone}", loc="left", color=INK, weight="bold", pad=11)
    for chart, filename in [(fig, "mae"), (series, "forecast")]:
        chart.savefig(OUT / f"{filename}.png", dpi=160)
        plt.close(chart)


if __name__ == "__main__":
    main()
