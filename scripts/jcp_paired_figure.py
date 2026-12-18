"""Plot per-seed gains and point-wise primary contrasts from audited tables."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results"/"fullscale"/"paired_revision_v1"


def rows(table):
    with (OUT/f"{table}.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["region"]=="joint" and
                r["level"]=="16" and r["metric"]=="particle"]


def main():
    ink, muted, blue, teal = "#102f44", "#526778", "#315e98", "#007a70"
    plt.rcParams.update({"font.family":"Microsoft YaHei", "text.color":ink,
                         "xtick.color":muted,"ytick.color":ink,"axes.unicode_minus":False})
    fig = plt.figure(figsize=(12,5.7),dpi=120)
    fig.text(.035,.918,"联合外推  |  16 步参考下的粒子距离",size=18,weight="bold")
    fig.text(.035,.86,"6 个新参数点   /   每点 2 条独立路径   /   5 个冻结网络   /   每次抽取 5,000 个粒子求解最优传输",color=muted,size=11)
    ax = fig.add_axes([.158,.215,.36,.51])
    ax.set_title("相对未校准 MF 的误差降幅（%）",loc="left",size=12,pad=15)
    data = {r["after"]:r for r in rows("paired") if r["before"]=="MF"}
    names = [("B4","原校准 B4"),("B16","原校准 B16"),("R4","仅半径 R4"),
             ("P9","九项基 P9"),("A16","解析质心 A16"),("A4","解析质心 A4")]
    ax.set(xlim=(-15,40),ylim=(5.6,-.6),yticks=range(6),yticklabels=[n for _,n in names])
    ax.axvline(0, color=muted,lw=1)
    for i,(name,_) in enumerate(names):
        r = data[name]
        color = teal if name[0]=="A" else blue
        vals = [float(r[f"gain_s{s}"]) for s in range(88,93)]
        ax.hlines(i,min(vals),max(vals),color="#bbcbd3",lw=1)
        ax.scatter(vals,i+np.linspace(-.11,.11,5),s=18,color=color,alpha=.58,edgecolors="none")
        ax.scatter(float(r["gain_pct"]),i,s=68,marker="D",color=color,edgecolors="white",zorder=5)
        ax.text(40,i,f'{float(r["gain_pct"]):+.2f}',ha="right",va="center",color=color,size=10)
    bx = fig.add_axes([.626,.215,.329,.51])
    bx.set_title("主比较：A16 相对 B16 的误差降幅（%）",loc="left",size=12,pad=15)
    points = rows("conditions")
    for j,s in enumerate(("173","207")):
        vals = [100*(1-float(r["A16"])/float(r["B16"])) for r in points if r["sigma"]==s]
        bars=bx.bar(np.arange(3)+(j-.5)*.34, vals,width=.295,color=[blue,teal][j], label=f"σ = {s}")
        bx.bar_label(bars,fmt="%.2f",padding=3,size=9)
    bx.set(ylim=(0,30),xticks=range(3),xticklabels=["μ = 4.8","μ = 8.9","μ = 13.6"])
    bx.legend(loc="upper left",frameon=False,fontsize=10)
    for a,axis in ((ax,"x"),(bx,"y")):
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis=axis,color="#e2e9ee")
        a.tick_params(length=0,pad=7)
    fig.text(.035,.073,"左图圆点为各网络种子，菱形为区域平均距离计算的降幅。右图固定其他校准量，只替换轴向质心。正值表示误差降低。",size=10,color=muted)
    fig.savefig(OUT/"joint.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
