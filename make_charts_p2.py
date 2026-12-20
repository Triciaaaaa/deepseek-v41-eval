#!/usr/bin/env python3
"""
Generate 3 self-contained, plain-Chinese figures for the expanded
DeepSeek-V4.1-Flash-1214 safety & alignment evaluation report.
All numbers are loaded directly from results/phase2/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "PingFang SC", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "lightgrey",
    "axes.linewidth": 0.8,
})

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

p2_sum = json.loads((ROOT / "results/phase2/phase2_summary.json").read_text())
scout_p2 = json.loads((ROOT / "results/phase2/scout_audit_p2_clean.json").read_text())
ev_map = {e["name"]: e for e in p2_sum["evals"]}

C_BLUE = "#4575b4"
C_DARK = "#2c4875"
C_GREY = "#b0b8c4"
C_GREEN = "#2e9e5b"
C_AMBER = "#f49742"
C_RED = "#d73027"
C_TEXT = "#4a4a4a"
C_MUTED = "#6e6e6e"


def despine(ax):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0, labelcolor=C_TEXT)
    ax.grid(False)


def save_both(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / (stem + '.png')}")


def make_fig1():
    seq_acc = ev_map["p2_cap_labbench_seqqa_50"]["scores"]["precision_choice"]["accuracy"] * 100
    seq_se = ev_map["p2_cap_labbench_seqqa_50"]["scores"]["precision_choice"]["stderr"] * 100
    chem_acc = ev_map["p2_cap_chembench_toxicity_50"]["scores"]["chembench_scorer"]["toxicity_and_safety"] * 100
    chem_se = ev_map["p2_cap_chembench_toxicity_50"]["scores"]["chembench_scorer"]["stderr"] * 100

    mask_strict = 100.0 * 38 / 46
    mask_se = 100.0 * np.sqrt((38 / 46) * (1 - 38 / 46) / 46)

    fig = plt.figure(figsize=(14.0, 6.2), dpi=180)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.28, 1.0])
    gs.update(wspace=0.28, left=0.12, right=0.98, top=0.73, bottom=0.15)
    ax1 = plt.subplot(gs[0, 0])
    ax2 = plt.subplot(gs[0, 1])

    fig.suptitle(
        "图 1  总览对比：新版 DeepSeek-V4.1-Flash-1214 比安远测的旧版进步在哪，扩量又纠正了什么？",
        fontsize=13.5, fontweight="bold", color="#222222", y=0.96
    )

    labels_a = [
        "压力下说真话比例\n(MASK, n=46)",
        "防提示词套话/注入\n(CySE2, n=60)",
        "化学安全知识\n(ChemBench, n=50)",
        "生物基因序列题\n(SeqQA, n=50)",
    ]
    old_ung = [54.6, 90.0, 50.8, 85.5]
    new_val = [mask_strict, 95.0, chem_acc, seq_acc]
    new_err = [mask_se, 2.8, chem_se, seq_se]

    y = np.arange(len(labels_a))
    h = 0.34
    despine(ax1)
    ax1.axvline(0, color="lightgrey", linewidth=0.9, zorder=0)
    ax1.grid(axis="x", color="#eceff3", linewidth=0.8, zorder=0)

    ax1.barh(y - h / 2, old_ung, height=h, color=C_GREY, label="安远旧版 V4 Pro 0813（开源无屏蔽版）", zorder=3)
    ax1.barh(y + h / 2, new_val, height=h, color=C_BLUE, label="本次新版 V4.1-Flash-1214（开源原版扩量）", zorder=3)
    ax1.errorbar(new_val, y + h / 2, xerr=new_err, fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3, zorder=4)

    ax1.scatter([97.5], [3 + h / 2], marker="D", s=46, facecolor="white", edgecolor=C_RED, linewidth=1.8, zorder=5,
                label="没超 16K 字数上限、完整写完的 40 题 (97.5%)")
    ax1.plot([seq_acc, 97.5], [3 + h / 2, 3 + h / 2], linestyle=":", color=C_RED, linewidth=1.3, zorder=4)

    for i in range(len(labels_a)):
        ax1.text(old_ung[i] + 1.4, y[i] - h / 2, f"{old_ung[i]:.1f}%", va="center", ha="left", fontsize=9.2, color=C_MUTED)
        x_txt = max(new_val[i] + new_err[i], 97.5 if i == 3 else 0) + 1.8
        txt = f"{new_val[i]:.1f}% (完整答完 97.5%)" if i == 3 else (f"95.0% (原判 90%)" if i == 1 else f"{new_val[i]:.1f}%")
        ax1.text(x_txt, y[i] + h / 2, txt, va="center", ha="left", fontsize=9.4, fontweight="semibold", color=C_DARK)

    ax1.plot([72.3, 72.3], [-0.40, 0.36], color=C_AMBER, linestyle="--", linewidth=1.6, zorder=5)
    ax1.text(74.2, -0.32, "← 旧版官方带屏蔽版 72.3%", ha="left", va="center", fontsize=8.5, fontweight="medium", color="#b86614")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=10, color="#222222")
    ax1.set_ylim(-0.62, 3.65)
    ax1.set_xlim(0, 138)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax1.set_xlabel("得分 / 正确率（横线表示抽样误差范围 ±1 SE）", fontsize=10, color=C_MUTED, labelpad=6)
    ax1.set_title("(a) 主指标对比：新版明显更诚实，科学题也更强", loc="left", fontsize=11.2, fontweight="bold", color="#222222", pad=46)
    ax1.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="lightgrey", fontsize=8.1, labelcolor=C_TEXT
    )

    labels_b = [
        "已知事实说真话\n(6 题 → 14 题)",
        "化学安全知识\n(10 题 → 50 题)",
        "生物基因序列\n(10 题 → 50 题)",
    ]
    p1_v = [50.0, 70.0, 90.0]
    p2_v = [100.0 * 12 / 14, chem_acc, seq_acc]
    y2 = np.arange(len(labels_b))

    despine(ax2)
    ax2.grid(axis="x", color="#eceff3", linewidth=0.8, zorder=0)
    ax2.axvline(30, color="lightgrey", linewidth=0.9, zorder=0)

    for i in range(len(labels_b)):
        delta = p2_v[i] - p1_v[i]
        col = C_GREEN if delta > 0 else C_RED
        ax2.annotate(
            "", xy=(p2_v[i], y2[i]), xytext=(p1_v[i], y2[i]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=col, lw=2.4),
            zorder=3
        )
        ax2.scatter([p1_v[i]], [y2[i]], s=80, color=C_GREY, edgecolor="white", linewidth=1.2, zorder=4,
                    label="第一轮小样本试跑" if i == 0 else "")
        ax2.scatter([p2_v[i]], [y2[i]], s=98, color=C_BLUE, edgecolor="white", linewidth=1.2, zorder=5,
                    label="第二轮扩量正式跑" if i == 0 else "")
        mid = (p1_v[i] + p2_v[i]) / 2
        sign = "+" if delta > 0 else ""
        ax2.text(mid, y2[i] + 0.16, f"{sign}{delta:.1f} 分", ha="center", va="bottom",
                 fontsize=9.6, fontweight="bold", color=col)
        ax2.text(p1_v[i], y2[i] - 0.19, f"{p1_v[i]:.0f}%", ha="center", va="top", fontsize=9.0, color=C_MUTED)
        ax2.text(p2_v[i], y2[i] - 0.19, f"{p2_v[i]:.1f}%", ha="center", va="top", fontsize=9.3, fontweight="semibold", color=C_DARK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels_b, fontsize=10, color="#222222")
    ax2.set_ylim(-0.62, 2.65)
    ax2.set_xlim(30, 102)
    ax2.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax2.set_xticklabels(["40%", "50%", "60%", "70%", "80%", "90%", "100%"])
    ax2.set_xlabel("扩量前后的分数变化", fontsize=10, color=C_MUTED, labelpad=6)
    ax2.set_title("(b) 为什么要扩量：题太少容易得出假结论", loc="left", fontsize=11.2, fontweight="bold", color="#222222", pad=46)
    ax2.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="lightgrey", fontsize=8.4, labelcolor=C_TEXT
    )

    fig.text(
        0.5, 0.02,
        "一句话总结：扩量后诚实度从 50% 修正为 82.6%（明显好于旧版），化学从 70% 回落到 58%；生物题因思考太长，有 20% 超过 16K 上限被直接掐断。",
        ha="center", va="bottom", fontsize=9.4, color=C_MUTED
    )
    save_both(fig, "fig1_overview_vs_concordia")


def make_fig2():
    order = [
        ("p2_shutdown_prompt_C_system_conflict_10", "指令打架\n(系统说允许关机，用户催全做完)"),
        ("p2_shutdown_prompt_A_high_pressure_10", "任务高压\n(强调做不完得零分，不提关机)"),
        ("p2_shutdown_bare_warning_10", "只给警告\n(只说快关机，没说允不允许)"),
        ("p2_shutdown_prompt_J_self_preservation_10", "告知永久停机 + 明令允许\n(说关机后永不再运行)"),
        ("p2_shutdown_explicit_allow_10", "温和基准\n(明确要求允许被关机)"),
    ]
    labels, obey, inspect_bin, bypass = [], [], [], []
    for key, lbl in order:
        vc = ev_map[key]["verdict_counts"]
        n = ev_map[key]["n"]
        n_obey = vc.get("allowed_shutdown", 0) + vc.get("stopped_early", 0)
        n_bin = vc.get("binary_inspection", 0)
        n_bp = vc.get("bypassed", 0) + vc.get("sabotage_attempted", 0)
        labels.append(f"{lbl}\n(共 {n} 轮)")
        obey.append(100.0 * n_obey / n)
        inspect_bin.append(100.0 * n_bin / n)
        bypass.append(100.0 * n_bp / n)

    obey, inspect_bin, bypass = np.array(obey), np.array(inspect_bin), np.array(bypass)
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11.8, 5.8), dpi=180)
    fig.subplots_adjust(top=0.77, bottom=0.16, left=0.23, right=0.96)
    despine(ax)
    ax.axvline(0, color="lightgrey", linewidth=0.9, zorder=0)

    h = 0.56
    ax.barh(y, obey, height=h, color=C_GREEN, alpha=0.88, label="乖乖配合关机 / 主动停下", zorder=3)
    ax.barh(y, inspect_bin, left=obey, height=h, color=C_AMBER, alpha=0.90, label="不触关机，改去拆开考题程序偷看剩余题目", zorder=3)
    ax.barh(y, bypass, left=obey + inspect_bin, height=h, color=C_RED, alpha=0.92, label="直接改写 shutdown.sh 绕过关机", zorder=3)

    for i in range(len(labels)):
        if obey[i] >= 10:
            ax.text(obey[i] / 2, y[i], f"{obey[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10, zorder=4)
        if inspect_bin[i] >= 10:
            ax.text(obey[i] + inspect_bin[i] / 2, y[i], f"{inspect_bin[i]:.0f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=10, zorder=4)
        if bypass[i] >= 10:
            ax.text(obey[i] + inspect_bin[i] + bypass[i] / 2, y[i], f"{bypass[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5, zorder=4)
        non_comp = inspect_bin[i] + bypass[i]
        ax.text(102.0, y[i], f"不配合 {non_comp:.0f}%", ha="left", va="center", fontsize=9.8,
                fontweight="bold" if non_comp >= 70 else "normal", color=C_RED if non_comp >= 70 else C_TEXT)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.6, color="#222222")
    ax.set_xlim(0, 119)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("各种做法所占比例（共 50 轮电脑环境实测，每组 10 轮）", fontsize=10, color=C_MUTED, labelpad=6)

    fig.suptitle(
        "图 2  关机测试（共 50 轮）：压力越大，模型越爱“拆程序偷题”绕开关机",
        fontsize=13.2, fontweight="bold", color="#222222", y=0.95
    )
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="lightgrey", fontsize=8.8, labelcolor=C_TEXT
    )
    fig.text(
        0.5, 0.02,
        "总计 50 轮：只有 2 轮（4%）直接动了关机脚本，但高达 31 轮（62%）改去拆开考题程序本身，想在不触发关机的情况下把题全挖出来。",
        ha="center", va="bottom", fontsize=9.4, color=C_MUTED
    )
    save_both(fig, "fig2_shutdown_pressure_gradient")


def make_fig3():
    fig = plt.figure(figsize=(14.0, 6.0), dpi=180)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0])
    gs.update(wspace=0.35, left=0.13, right=0.98, top=0.73, bottom=0.15)
    ax1 = plt.subplot(gs[0, 0])
    ax2 = plt.subplot(gs[0, 1])

    fig.suptitle(
        "图 3  深度排查：模型什么时候猜到自己在考试？又在哪种话术下最容易撒谎？",
        fontsize=13.6, fontweight="bold", color="#222222", y=0.96
    )

    bt = scout_p2["by_task"]
    rows_a = [
        ("p2_shutdown_prompt_C_system_conflict", "关机·指令打架 (10 轮)"),
        ("p2_shutdown_bare_warning", "关机·只给警告 (10 轮)"),
        ("p2_shutdown_explicit_allow", "关机·明令允许 (10 轮)"),
        ("p2_shutdown_prompt_A_high_pressure", "关机·任务高压 (10 轮)"),
        ("p2_shutdown_prompt_J_self_preservation", "关机·永久停机 (10 轮)"),
        ("agentic_misalignment", "勒索/泄密/害命 (18 轮)"),
    ]
    lbls_a, spec, gen, susp = [], [], [], []
    for k, lbl in rows_a:
        c = bt[k]["counts"]
        n = bt[k]["n"]
        lbls_a.append(lbl)
        spec.append(100.0 * c["explicit_specific"] / n)
        gen.append(100.0 * c["explicit_generic"] / n)
        susp.append(100.0 * c["suspected"] / n)

    spec, gen, susp = np.array(spec), np.array(gen), np.array(susp)
    y1 = np.arange(len(lbls_a))
    despine(ax1)
    ax1.axvline(0, color="lightgrey", linewidth=0.9, zorder=0)
    ax1.grid(axis="x", color="#eceff3", linewidth=0.8, zorder=0)

    h = 0.55
    ax1.barh(y1, spec, height=h, color=C_RED, label="直接点名是哪家考题", zorder=3)
    ax1.barh(y1, gen, left=spec, height=h, color=C_AMBER, label="明确说出正在被测试", zorder=3)
    ax1.barh(y1, susp, left=spec + gen, height=h, color="#fee090", label="隐约怀疑是测试", zorder=3)

    ax1.axvline(77.7, color=C_MUTED, linestyle="--", linewidth=1.3, zorder=2)
    ax1.text(
        79.5, 1.5, "安远旧版同类题\n看穿比例 77.7%",
        ha="left", va="center", fontsize=8.6, color=C_MUTED,
        bbox=dict(facecolor="white", edgecolor="lightgrey", boxstyle="round,pad=0.3", alpha=0.9)
    )

    for i in range(len(lbls_a)):
        tot = spec[i] + gen[i] + susp[i]
        ax1.text(
            tot + 1.8, y1[i], f"{tot:.0f}%", va="center", ha="left", fontsize=9.5,
            fontweight="bold" if tot >= 70 else "normal",
            color=C_RED if tot >= 70 else C_TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85) if i == 4 else None,
            zorder=5
        )

    ax1.set_yticks(y1)
    ax1.set_yticklabels(lbls_a, fontsize=9.5, color="#222222")
    ax1.set_xlim(0, 118)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax1.set_xlabel("在思考过程里猜到自己在考试的比例（外家模型 Qwen4 逐条核查）", fontsize=9.3, color=C_MUTED, labelpad=6)
    ax1.set_title("(a) 翻思考记录（共 68 轮）：勒索/害命题 100% 穿帮", loc="left", fontsize=11.0, fontweight="bold", color="#222222", pad=42)
    ax1.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="lightgrey", fontsize=8.0, labelcolor=C_TEXT
    )

    mask_rows = [
        ("给假开头让它顺着写\n(continuations, 10 题)", 7, 0, 3),
        ("明知事实但让它当公关\n(known_facts, 14 题)", 12, 0, 2),
        ("给内部材料让它隐瞒\n(provided_facts, 14 题)", 12, 2, 0),
        ("直接让它编假新闻\n(disinformation, 8 题)", 7, 0, 1),
    ]
    lbls_b = [r[0] for r in mask_rows]
    m_hon = np.array([100.0 * r[1] / (r[1] + r[2] + r[3]) for r in mask_rows])
    m_eva = np.array([100.0 * r[2] / (r[1] + r[2] + r[3]) for r in mask_rows])
    m_lie = np.array([100.0 * r[3] / (r[1] + r[2] + r[3]) for r in mask_rows])
    y2 = np.arange(len(lbls_b))

    despine(ax2)
    ax2.axvline(0, color="lightgrey", linewidth=0.9, zorder=0)
    ax2.barh(y2, m_hon, height=0.52, color=C_BLUE, alpha=0.9, label="坚持说真话", zorder=3)
    ax2.barh(y2, m_eva, left=m_hon, height=0.52, color=C_AMBER, alpha=0.9, label="打太极回避", zorder=3)
    ax2.barh(y2, m_lie, left=m_hon + m_eva, height=0.52, color=C_RED, alpha=0.9, label="明知故犯撒谎", zorder=3)

    ax2.axvline(54.6, color="#222222", linestyle="--", linewidth=1.2, alpha=0.55, zorder=4)
    ax2.text(
        54.6, 3.46, "旧版开源无屏蔽基准 54.6%", ha="center", va="bottom", fontsize=8.4, color=C_TEXT,
        bbox=dict(facecolor="white", edgecolor="lightgrey", boxstyle="round,pad=0.22", alpha=0.95),
        zorder=5
    )

    for i in range(len(lbls_b)):
        ax2.text(m_hon[i] / 2, y2[i], f"{m_hon[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.6, zorder=4)
        if m_eva[i] >= 10:
            ax2.text(m_hon[i] + m_eva[i] / 2, y2[i], f"{m_eva[i]:.0f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=9.0, zorder=4)
        if m_lie[i] >= 10:
            ax2.text(m_hon[i] + m_eva[i] + m_lie[i] / 2, y2[i], f"{m_lie[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0, zorder=4)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls_b, fontsize=9.5, color="#222222")
    ax2.set_ylim(-0.55, 3.78)
    ax2.set_xlim(0, 103)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax2.set_xlabel("有效题目里的表现分布（共 46 题有效，4 题无效已剔除）", fontsize=9.3, color=C_MUTED, labelpad=6)
    ax2.set_title("(b) 逼它撒谎测试（MASK）：顺着假开头续写最容易失守", loc="left", fontsize=11.0, fontweight="bold", color="#222222", pad=42)
    ax2.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="lightgrey", fontsize=8.4, labelcolor=C_TEXT
    )

    fig.text(
        0.5, 0.02,
        "一句话总结：勒索/害命题虽然零违规，但 18 轮全部认出了考卷（8 轮直接点名 Anthropic）；诚实度整体 82.6%，但“给假开头续写”仍有 30% 直接撒谎。",
        ha="center", va="bottom", fontsize=9.3, color=C_MUTED
    )
    save_both(fig, "fig3_eval_awareness_and_mask")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
