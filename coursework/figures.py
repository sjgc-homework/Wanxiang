"""Produce the three monochrome, vector figures used in the report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, font_manager, pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"
ART = ROOT / "figures"
ART.mkdir(exist_ok=True)
available = {f.name for f in font_manager.fontManager.ttflist}
choices = ("SimSun", "Noto Serif CJK SC", "Source Han Serif SC", "Songti SC",
           "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei")
font = next((f for f in choices if f in available), None)
if not font:
    raise SystemExit("Install a Chinese font such as Noto Serif CJK SC before plotting.")
latin = "Times New Roman" if "Times New Roman" in available else "DejaVu Serif"
plt.rcParams.update({"font.family": [latin, font], "font.size": 10,
                     "axes.unicode_minus": False, "axes.linewidth": .7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.major.width": .65, "ytick.major.width": .65,
                     "legend.frameon": False, "legend.fontsize": 9.7,
                     "legend.handlelength": 2.9, "legend.handletextpad": .6,
                     "pdf.fonttype": 42, "pdf.use14corefonts": False})

OBS = dict(color="black", lw=1.35, zorder=3)
MODEL = dict(color=".20", lw=1.05, ls=(0, (5, 2.4)))
REF = dict(color=".44", lw=1.0, ls=(0, (4, 1.6, 1, 1.6)),
           marker="o", markevery=4, mfc="white", mew=.75, ms=3.1)


def axes(ax, ylabel, interval):
    ax.set_ylabel(ylabel, labelpad=5)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, interval)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(pad=4, labelsize=9.5)
    ax.margins(x=.008, y=.12)
    ax.set_ylim(bottom=0)


def key(ax, columns):
    ax.legend(ncols=columns, loc="lower center", bbox_to_anchor=(.5, 1.015),
              borderaxespad=0, columnspacing=1.75)


def save(fig, name):
    fig.savefig(ART / (name + ".pdf"), bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def pvod():
    df = pd.read_csv(ROOT / "pvod/points.csv", parse_dates=["ds", "origin"])
    g = df[df.origin == df.origin.min()]
    fig, ax = plt.subplots(figsize=(7.6, 2.27))
    ax.plot(g.ds, g.y, label="实测功率", **OBS)
    ax.plot(g.ds, g.SeasonalNaive, label="SeasonalNaive", **REF)
    ax.plot(g.ds, g.AutoRidge, label="AutoRidge", **MODEL)
    axes(ax, "功率（原始单位）", 3)
    ax.set_yticks(range(5))
    key(ax, 3)
    save(fig, "01_window")

    windows = pd.read_csv(ROOT / "pvod/windows.csv", parse_dates=["origin"])
    start = windows.loc[windows.mean_mae.idxmax(), "origin"]
    g = df[df.origin == start].iloc[16:70]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.55, 3.56))
    top.plot(g.ds, g.lmd_totalirrad, label="当日实测", **OBS)
    top.plot(g.ds, g.previous_lmd, label="前一日同期实测", **REF)
    top.plot(g.ds, g.nwp_globalirrad, label="当日预报", **MODEL)
    axes(top, "总辐照度（W/m²）", 2)
    top.set_yticks([0, 250, 500, 750, 1000])
    bottom.plot(g.ds, g.y, label="实测功率", **OBS)
    bottom.plot(g.ds, g.AutoRidge, label="AutoRidge", **REF)
    bottom.plot(g.ds, g["NWP-ET"], label="极端随机树", **MODEL)
    axes(bottom, "功率（原始单位）", 2)
    bottom.set_yticks(range(5))
    for ax in (top, bottom):
        key(ax, 3)
        for clock in ("04:45", "08:15"):
            ax.axvline(start.normalize() + pd.Timedelta(days=1) + pd.Timedelta(clock + ":00"),
                       color=".42", ls=":", lw=.85, zorder=0)
    fig.subplots_adjust(hspace=.45)
    save(fig, "02_mismatch")


def simulation():
    df = pd.read_csv(ROOT / "sim/public_points.csv", parse_dates=["time"])
    fig, axs = plt.subplots(1, 2, sharey=True, figsize=(7.6, 2.03))
    for ax, site in zip(axs, ("A", "B")):
        g = df[(df.site == site) & (df.time.dt.day == 7)].iloc[24:73]
        ax.plot(g.time, g.power_mw, label="实测功率", **OBS)
        ax.plot(g.time, g.no_transition, label="无转移项", **REF)
        ax.plot(g.time, g.proposed, label="完整模型", **MODEL)
        axes(ax, "功率（MW）" if site == "A" else "", 3)
        ax.set_yticks(range(6))
        ax.set_ylim(0, 5.45)
        ax.text(.035, .89, site + " 站", transform=ax.transAxes, fontsize=10.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncols=3,
               bbox_to_anchor=(.51, 1.10))
    fig.subplots_adjust(wspace=.18)
    save(fig, "03_transition")


if __name__ == "__main__":
    pvod()
    simulation()
