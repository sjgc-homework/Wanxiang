"""Regenerate the report figures from the two experiments' CSV files."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import dates as mdates, font_manager, pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"
ART = ROOT / "figures"
ART.mkdir(exist_ok=True)
available = {f.name for f in font_manager.fontManager.ttflist}
choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
           "PingFang SC", "SimHei", "WenQuanYi Micro Hei")
font = next((f for f in choices if f in available), None)
if not font:
    raise SystemExit("Install a Chinese font such as Noto Sans CJK SC before plotting.")
plt.rcParams.update({"font.family": font, "font.size": 10, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#a8b5bf",
                     "axes.labelcolor": "#142F43", "text.color": "#142F43",
                     "xtick.color": "#3F586C", "ytick.color": "#3F586C",
                     "xtick.major.size": 0, "ytick.major.size": 0})
ink, gold, blue, teal = "#142F43", "#C4671B", "#3B6BA5", "#007D73"


def axes(ax, ylabel, interval, clock=True):
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e7", lw=.65)
    if clock:
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, interval)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylim(bottom=0)
    ax.margins(x=.01, y=.13)


def key(ax, columns):
    ax.legend(ncols=columns, loc="lower center", bbox_to_anchor=(.5, 1.005),
              borderaxespad=0, handlelength=2.5, frameon=False, fontsize=9.5)


def save(fig, name):
    fig.savefig(ART / name, dpi=240, bbox_inches="tight", pad_inches=.05, facecolor="white")
    plt.close(fig)


def power(ax, g, tree=False):
    ax.plot(g.ds, g.SeasonalNaive, "--", lw=1.7, color=gold, label="SeasonalNaive")
    ax.plot(g.ds, g.AutoRidge, lw=1.6, color=blue, label="AutoRidge")
    if tree:
        ax.plot(g.ds, g["NWP-ET"], lw=1.9, color=teal, label="NWP-ET")
    ax.plot(g.ds, g.y, lw=2.1, color=ink, label="实测功率")
    axes(ax, "功率（原始单位）", 2 if tree else 3)
    key(ax, 4 if tree else 3)


def pvod():
    df = pd.read_csv(ROOT / "pvod/points.csv", parse_dates=["ds", "origin"])
    fig, ax = plt.subplots(figsize=(8.4, 2.52))
    power(ax, df[df.origin == df.origin.min()])
    save(fig, "01_window.png")
    windows = pd.read_csv(ROOT / "pvod/windows.csv", parse_dates=["origin"])
    start = windows.loc[windows.mean_mae.idxmax(), "origin"]
    g = df[df.origin == start].iloc[16:70]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8.4, 4.1))
    top.plot(g.ds, g.nwp_globalirrad, color=teal, lw=1.8, label="总辐照度预报")
    top.plot(g.ds, g.previous_lmd, "--", color=gold, lw=1.5, label="前一日实测")
    top.plot(g.ds, g.lmd_totalirrad, color=ink, lw=2, label="当日实测")
    axes(top, "总辐照度（W/m²）", 2)
    key(top, 3)
    power(bottom, g, tree=True)
    for ax in (top, bottom):
        for clock in ("04:45", "08:15"):
            ax.axvline(start.normalize() + pd.Timedelta(days=1) + pd.Timedelta(clock + ":00"),
                       color="#7f909a", ls=":", lw=1)
    fig.subplots_adjust(hspace=.40)
    save(fig, "02_mismatch.png")


def simulation():
    df = pd.read_csv(ROOT / "sim/public_points.csv", parse_dates=["time"])
    fig, axs = plt.subplots(1, 2, sharey=False, figsize=(8.6, 2.82))
    for ax, site in zip(axs, ("A", "B")):
        g = df[(df.site == site) & (df.time.dt.day == 7)].iloc[24:73]
        ax.plot(g.time, g.no_transition, "--", color=gold, lw=1.7, label="去掉转移项")
        ax.plot(g.time, g.proposed, color=teal, lw=2, label="完整方法")
        ax.plot(g.time, g.power_mw, color=ink, lw=1.9, label="实测功率")
        axes(ax, "功率（MW）", 3)
        ax.set_title(site+" 站", loc="left", fontsize=11, fontweight="bold")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncols=3,
               bbox_to_anchor=(.5, 1.13), frameon=False)
    fig.subplots_adjust(wspace=.26)
    save(fig, "03_transition.png")


if __name__ == "__main__":
    pvod()
    simulation()
