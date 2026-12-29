"""Generate 10 bilingual (ZH + EN) final-polish figures (Main Fig 2-8 + Appendix Fig A1-A3)
incorporating ALL Astra Turn 2 baseline, statistical-semantics, and layout upgrades.
Every number traces verbatim to v2_stage0..4 JSONs and verified historical tables.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE = Path(r"C:\Users\17189\.gemini\antigravity\brain\87baea0d-f26f-49b9-a65e-1f1ae3ee6c14")
OUT_ZH = BASE / "figures" / "v6_clear_zh"
OUT_EN = BASE / "figures" / "v6_clear_en"
OUT_ZH.mkdir(parents=True, exist_ok=True)
OUT_EN.mkdir(parents=True, exist_ok=True)

# Unified color palette
C_ORIG     = "#808B98"  # Original frozen CREPE
C_SUP      = "#75AADB"  # Supervised drafter
C_KD       = "#2563B8"  # Distilled drafter
C_LLM      = "#7756B5"  # Always-verify LLM
C_SUP_CASC = "#38A3A5"  # 20k supervised cascade
C_CASC     = "#008578"  # Dual-teacher risk cascade
C_WARN     = "#CC572E"  # Risk overshoot / negative / standard count in Fig 6
C_DARK     = "#1E293B"
C_GRID     = "#E2E8F0"


def setup_style(lang: str):
    plt.rcdefaults()
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#94A3B8"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["grid.color"] = C_GRID
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.6
    plt.rcParams["xtick.labelsize"] = 8.2
    plt.rcParams["ytick.labelsize"] = 8.2
    plt.rcParams["axes.labelsize"] = 8.8
    plt.rcParams["axes.titlesize"] = 9.5
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["legend.fontsize"] = 7.6
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0, alpha=0.8)
    ax.set_axisbelow(True)


# =====================================================================
# FIG 2: Headline Quality & Efficiency Overview (with deltas, clean badges, drafter stage note)
# =====================================================================
def plot_fig02(lang: str):
    setup_style(lang)
    fig = plt.figure(figsize=(11.6, 6.2), dpi=300)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.28, 1.0], hspace=0.48, wspace=0.50)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:3])
    ax_e = fig.add_subplot(gs[1, 3:6])

    if lang == "zh":
        labels = ["原版轻量模型", "统一G3全量复审", "20k监督草稿器", "双教师草稿器", "20k监督级联", "统一G3双教师级联*"]
        t_a = "(a) 计数误差 MAE ↓ (留出1,200例)"
        t_b = "(b) 六类宏平均 AP ↑ (留出1,200例)"
        t_c = "(c) Micro-F1@0.5 ↑ (留出1,200例)"
        t_d = "(d) 同留出全队列单卡均时 ↓ (全部1,200例实跑)"
        t_e = "(e) 同留出全队列有效吞吐 ↑ (全部1,200例实跑)"
        rt_labels = ["统一G3全量复审\n(n=1200·0%放行)", "统一G3风险级联*\n(n=1200·96.25%放行)", "独立双教师草稿\n(100%·峰值1.28GiB)"]
        xl_d, xl_e = "延迟 (ms/报告对)", "有效吞吐量 (报告对/s)"
        badge_d = "45例实测 −94.2% (17.21×)\n同窗46例基线 12.32 ms (15.04×)"
        badge_e = "45例实测 17.21× (5.39→92.77)\n独立草稿 214.19 对/s"
    else:
        labels = ["Orig. Frozen CREPE", "Unified G3 Full6", "20k Sup. Drafter", "Dual-KD Drafter", "20k Sup. Cascade", "Unified G3 Cascade*"]
        t_a = "(a) Count MAE ↓ (Locked Test, n=1,200)"
        t_b = "(b) 6-Cat Macro-AP ↑ (Locked Test, n=1,200)"
        t_c = "(c) Micro-F1@0.5 ↑ (Locked Test, n=1,200)"
        t_d = "(d) Exact Full-Queue Latency ↓ (All n=1,200 Live)"
        t_e = "(e) Exact Full-Queue Throughput ↑ (All n=1,200 Live)"
        rt_labels = ["Unified G3 Full6\n(n=1200·0% acc)", "Unified G3 Cascade*\n(n=1200·96.25% acc)", "Standalone Draft\n(100%·Peak 1.28GiB)"]
        xl_d, xl_e = "Latency (ms / pair)", "Effective Throughput (pairs / s)"
        badge_d = "45-Esc Live −94.2% (17.21×)\nSame-Sess. 46-Esc 12.32 ms (15.04×)"
        badge_e = "45-Esc Live 17.21× (5.39→92.77)\nDraft 214.19 pairs/s"

    mae  = [0.2581, 0.2015, 0.0611, 0.0635, 0.0574, 0.0600]
    ap   = [0.5833, 0.6661, 0.9268, 0.9226, 0.9238, 0.9203]
    f1   = [0.5441, 0.4928, 0.8806, 0.8805, 0.8890, 0.8909]
    d_mae = {4: " (−.0038)", 5: " (−.0035)"}
    d_ap  = {4: " (−.0030)", 5: " (−.0023)"}
    d_f1  = {4: " (+.0084)", 5: " (+.0104)"}
    cols = [C_ORIG, C_LLM, C_SUP, C_KD, C_SUP_CASC, C_CASC]
    y = np.arange(len(labels))

    for ax, vals, deltas, title, xlim, best_fn in [
        (ax_a, mae, d_mae, t_a, (0, 0.345), min),
        (ax_b, ap,  d_ap,  t_b, (0, 1.38),  max),
        (ax_c, f1,  d_f1,  t_c, (0, 1.32),  max),
    ]:
        bars = ax.barh(y, vals, height=0.60, color=cols, edgecolor="white", linewidth=0.8, zorder=3)
        bars[-1].set_edgecolor("#0F172A")
        bars[-1].set_linewidth(1.5)
        best_v = best_fn(vals)
        for i, v in enumerate(vals):
            is_best = abs(v - best_v) < 1e-6
            txt = f"{v:.4f}" + deltas.get(i, "")
            ax.text(v + xlim[1] * 0.018, i, txt, va="center", ha="left",
                    fontsize=7.3 if i in deltas else 7.7,
                    fontweight="bold" if is_best else "normal", color=C_DARK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is ax_a else [], fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        if ax in (ax_b, ax_c):
            ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, pad=6, fontsize=9.0)
        clean_axes(ax, "x")

    y2 = np.arange(3)
    ax_d.barh(y2, [185.42, 10.77, 4.66], height=0.52, color=[C_LLM, C_CASC, C_KD],
              edgecolor=["white", "#0F172A", "white"], linewidth=[0.8, 1.4, 0.8], zorder=3)
    ax_d.text(189.0, 0, "185.42 ms", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_DARK)
    ax_d.text(15.0,  1, "10.77 ms",  va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_CASC)
    ax_d.text(8.5,   2, "4.66 ms",   va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_KD)
    ax_d.text(158, 1.45, badge_d, ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_CASC,
              bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_CASC, lw=0.9))
    ax_d.set_yticks(y2)
    ax_d.set_yticklabels(rt_labels, fontsize=7.8)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 250)
    ax_d.set_xlabel(xl_d)
    ax_d.set_title(t_d, pad=6, fontsize=8.8)
    clean_axes(ax_d, "x")

    ax_e.barh(y2, [5.39, 92.77, 214.19], height=0.52, color=[C_LLM, C_CASC, C_KD],
              edgecolor=["white", "#0F172A", "white"], linewidth=[0.8, 1.4, 0.8], zorder=3)
    ax_e.text(9.5,   0, "5.39",   va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_DARK)
    ax_e.text(97.0,  1, "92.77",  va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_CASC)
    ax_e.text(218.0, 2, "214.19", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_KD)
    ax_e.text(158, 0.30, badge_e, ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_CASC,
              bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_CASC, lw=0.9))
    ax_e.set_yticks(y2)
    ax_e.set_yticklabels([])
    ax_e.invert_yaxis()
    ax_e.set_xlim(0, 272)
    ax_e.set_xlabel(xl_e)
    ax_e.set_title(t_e, pad=6, fontsize=8.8)
    clean_axes(ax_e, "x")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig02_headline_overview_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# FIG 3: Drafter Scale (+Orig CREPE baseline), Pairing (no overlap), Distillation (+Full6 line), Per-Class AP (+Full6 box)
# =====================================================================
def plot_fig03(lang: str):
    setup_style(lang)
    fig = plt.figure(figsize=(11.8, 6.7), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.34)
    gs_tl = gs[0, 0].subgridspec(2, 1, hspace=0.36)
    ax_a1 = fig.add_subplot(gs_tl[0, 0])
    ax_a2 = fig.add_subplot(gs_tl[1, 0])
    ax_b  = fig.add_subplot(gs[0, 1])
    ax_c  = fig.add_subplot(gs[1, 0])
    ax_d  = fig.add_subplot(gs[1, 1])

    # (a) Scaling + Orig CREPE baselines
    xs = [0, 1, 2]
    dev_ap  = [0.7448, 0.8849, 0.8993]
    dev_mae = [0.1118, 0.0660, 0.0610]
    ax_a1.axhline(0.6131, color=C_ORIG, ls="--", lw=1.3, zorder=2)
    ax_a1.text(2.04, 0.625, "原版 CREPE: 0.6131" if lang == "zh" else "Orig. CREPE: 0.6131",
               ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=C_ORIG)
    ax_a1.plot(xs, dev_ap, "-o", color=C_KD, lw=2.0, ms=6.2, zorder=3)
    for x, v in zip(xs, dev_ap):
        ax_a1.text(x, v + 0.022, f"{v:.4f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_KD)
    ax_a1.set_xticks(xs)
    ax_a1.set_xticklabels([])
    ax_a1.set_ylim(0.56, 0.99)
    ax_a1.set_ylabel("Macro-AP ↑", fontsize=8.0)
    ax_a1.set_title("(a) 代理训练规模效应 (开发集 1,200 例)" if lang == "zh" else "(a) Proxy Training Scale (Dev, n=1,200)", pad=5, fontsize=9.1)
    clean_axes(ax_a1, "y")

    ax_a2.plot(xs, dev_mae, "-s", color=C_CASC, lw=2.0, ms=6.0, zorder=3)
    for x, v in zip(xs, dev_mae):
        ax_a2.text(x, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_CASC)
    ax_a2.text(2.02, 0.126, "基线 原版 CREPE MAE = 0.2494" if lang == "zh" else "Baseline Orig. CREPE MAE = 0.2494",
               ha="right", va="top", fontsize=7.2, fontweight="bold", color=C_ORIG,
               bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=C_ORIG, lw=0.8))
    ax_a2.set_xticks(xs)
    ax_a2.set_xticklabels(["2k", "8k", "20k"])
    ax_a2.set_ylim(0.045, 0.138)
    ax_a2.set_ylabel("Median MAE ↓", fontsize=8.0)
    ax_a2.set_xlabel("MIMIC 代理训练规模" if lang == "zh" else "MIMIC Proxy Training Pairs", fontsize=8.2)
    clean_axes(ax_a2, "y")

    # (b) Pairing anti-shortcut (short labels + legend cleanly above, zero overlap!)
    if lang == "zh":
        pair_lbls = ["8k 去参考\n(重训对照)", "20k 打乱参考\n(固定权重)"]
        leg_norm, leg_ctrl = "正常配对输入", "负对照 (无/错参考)"
        t_b = "(b) 反捷径输入配对对照 (开发集 Macro-AP ↑)"
    else:
        pair_lbls = ["8k No-Ref\n(Retrained)", "20k Shuffled\n(Frozen Wts)"]
        leg_norm, leg_ctrl = "Matched Pair Input", "Negative Control"
        t_b = "(b) Anti-Shortcut Controls (Dev Macro-AP ↑)"

    y_p = np.arange(2)
    ctrl_v = [0.5745, 0.2892]
    norm_v = [0.8849, 0.8993]
    for i in range(2):
        ax_b.plot([ctrl_v[i], norm_v[i]], [i, i], color="#94A3B8", lw=2.5, zorder=2)
        ax_b.scatter(ctrl_v[i], i, s=78, color=C_WARN, zorder=4, label=leg_ctrl if i == 0 else "")
        ax_b.scatter(norm_v[i], i, s=78, color=C_KD,   zorder=4, label=leg_norm if i == 0 else "")
        ax_b.text(ctrl_v[i], i + 0.20, f"{ctrl_v[i]:.4f}", ha="center", va="top", fontsize=7.9, color=C_WARN, fontweight="bold")
        ax_b.text(norm_v[i], i + 0.20, f"{norm_v[i]:.4f}", ha="center", va="top", fontsize=7.9, color=C_KD, fontweight="bold")
        ax_b.text((ctrl_v[i] + norm_v[i]) / 2, i - 0.16, f"Δ = +{norm_v[i] - ctrl_v[i]:.4f}", ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color=C_DARK,
                  bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax_b.set_yticks(y_p)
    ax_b.set_yticklabels(pair_lbls, fontsize=8.0)
    ax_b.set_ylim(-0.75, 1.55)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.16, 1.02)
    ax_b.set_xlabel("开发集六类 Macro-AP ↑" if lang == "zh" else "Dev 6-Category Macro-AP ↑")
    ax_b.set_title(t_b, pad=5, fontsize=9.1)
    ax_b.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.5)
    clean_axes(ax_b, "x")

    # (c) RadEvalX Mean vs Median MAE — Unconfounded 5-Rung KD Causal Ladder!
    if lang == "zh":
        st_lbls = ["原版\nCREPE", "20k\n纯监督", "21.5k\n混合", "单师\n无过滤", "单师\n过滤", "双师\n等权", "双师\n可靠性"]
        l_mean, l_med, l_f6 = "期望计数 Mean MAE ↓", "中位数计数 Median MAE ↓", "G3+A0先验全审 (0.2396)"
        t_c = "(c) RadEvalX 无混杂五阶蒸馏消融 (去过滤混杂)"
    else:
        st_lbls = ["Orig\nCREPE", "20k\nSup.", "21.5k\nHybrid", "1T\nUnfilt", "1T\nFilt", "Dual\nEqual", "Dual\nRel."]
        l_mean, l_med, l_f6 = "Expected Mean MAE ↓", "Median MAE ↓", "G3+A0Prior Full6 (0.2396)"
        t_c = "(c) Unconfounded 5-Rung KD Ladder on RadEvalX"

    x_c = np.arange(7)
    w = 0.35
    ax_c.bar(0, 0.3286, width=0.44, color=C_ORIG, zorder=3)
    ax_c.text(0, 0.335, ".3286", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_ORIG)
    mean_rest = [0.3539, 0.3281, 0.2773, 0.2843, 0.2770, 0.2785]
    med_rest  = [0.2500, 0.2550, 0.2450, 0.2550, 0.2550, 0.2550]
    ax_c.bar(x_c[1:] - w/2, mean_rest, width=w, color=C_SUP, label=l_mean, zorder=3)
    ax_c.bar(x_c[1:] + w/2, med_rest,  width=w, color=C_KD,  label=l_med,  zorder=3)
    for idx, (m1, m2) in enumerate(zip(mean_rest, med_rest), start=1):
        ax_c.text(idx - w/2, m1 + 0.006, f".{int(round(m1*10000)):04d}", ha="center", va="bottom", fontsize=5.8, color=C_DARK)
        ax_c.text(idx + w/2, m2 + 0.006, f".{int(round(m2*10000)):04d}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_KD)
    ax_c.axhline(0.2396, color=C_LLM, ls="--", lw=1.4, label=l_f6, zorder=4)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(st_lbls, fontsize=7.0)
    ax_c.set_ylim(0, 0.455)
    ax_c.set_ylabel("计数 MAE ↓" if lang == "zh" else "Count MAE ↓")
    ax_c.set_title(t_c, pad=5, fontsize=9.0)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)
    clean_axes(ax_c, "y")

    # (d) Per-category AP on RadEvalX + Full6 reference box + external bottom legend (zero bar occlusion!)
    cats = ["FP\n(n=33)", "OM\n(n=78)", "LOC*\n(n=2)", "SEV*\n(n=1)", "FC\n(n=14)", "OC\n(n=21)",
            "Micro-AP\n(600槽)" if lang == "zh" else "Micro-AP\n(600 slots)"]
    ap_orig = [0.8457, 0.9447, 0.2000, 0.5000, 0.6450, 0.8354, 0.8544]
    ap_1t   = [0.8087, 0.9747, 0.2262, 0.5000, 0.8670, 0.7391, 0.8855]
    ap_2t   = [0.8196, 0.9765, 0.5000, 1.0000, 0.8824, 0.7397, 0.8967]
    xd = np.arange(len(cats))
    wd = 0.25
    ax_d.bar(xd - wd, ap_orig, width=wd, color=C_ORIG, label="原版CREPE" if lang == "zh" else "Orig CREPE", zorder=3)
    ax_d.bar(xd,      ap_1t,   width=wd, color=C_SUP,  label="单教师蒸馏" if lang == "zh" else "1-Teacher KD", zorder=3)
    ax_d.bar(xd + wd, ap_2t,   width=wd, color=C_KD,   label="双教师蒸馏" if lang == "zh" else "Dual-KD", zorder=3)
    ax_d.axvspan(1.55, 3.45, color="#FEF3C7", alpha=0.55, zorder=1)
    rare_txt = "*极稀有类 (n=2, 1) 占双教师相对\n单教师 Macro-AP 增量约 96.5%" if lang == "zh" else "*Rare classes (n=2, 1): ~96.5% of\nDual vs. 1-Teacher Macro-AP gain"
    ax_d.text(2.5, 1.04, rare_txt, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#92400E")
    f6_box = "固定全审参照:\nMacro-AP 0.8318\nMicro-AP 0.8640" if lang == "zh" else "Fixed Always-Verify:\nMacro-AP 0.8318\nMicro-AP 0.8640"
    ax_d.text(6.35, 1.24, f6_box, ha="right", va="top", fontsize=6.7, fontweight="bold", color=C_LLM,
              bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec=C_LLM, lw=0.8))
    ax_d.axvline(5.5, color="#94A3B8", ls=":", lw=1.0)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=7.4)
    ax_d.set_ylim(0, 1.28)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_ylabel("平均精度 AP ↑" if lang == "zh" else "Average Precision (AP) ↑")
    ax_d.set_title("(d) RadEvalX 逐类 AP、阳性数与全审总体参照" if lang == "zh" else "(d) RadEvalX Per-Class AP & Always-Verify Ref", pad=5, fontsize=9.1)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, framealpha=0.95, fontsize=7.4)
    clean_axes(ax_d, "y")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig03_draft_ablation_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# =====================================================================
# FIG 4: ID vs OOD Reversal (Matched X-axis 0..0.39 + Pure LLM hollow diamond + exact callout wording)
# =====================================================================
def plot_fig04(lang: str):
    setup_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=300, sharey=True)
    fig.subplots_adjust(wspace=0.12)

    if lang == "zh":
        strats = [
            "原版轻量模型 (CREPE)",
            "统一G3全量复审 (无先验)",
            "20k 纯监督草稿器",
            "双教师蒸馏草稿器",
            "20k 监督风险级联 (G0)",
            "统一G3双教师级联*",
        ]
        t1 = "(a) 同分布留出集 (locked_test, n=1,200)"
        t2 = "(b) 分布偏移医师集 (RadEvalX, n=100)"
        xl = "计数平均绝对误差 MAE ↓"
        ann1 = "统一G3级联升级 45 例 (30改善/15恶化)\n全体 MAE 较独立草稿降 −0.0035 (p=0.0070)"
        ann2 = "G3+A0先验全审最低 (0.2396, 空心菱形)\n无先验冻结G3级联 0.2587 (较草稿 +0.0037)"
        pure_lbl = "G3+A0先验"
    else:
        strats = [
            "Orig. Frozen CREPE",
            "Unified G3 Full6 (NoPrior)",
            "20k Sup. Drafter",
            "Dual-KD Drafter",
            "20k Sup. Cascade (G0)",
            "Unified G3 Cascade*",
        ]
        t1 = "(a) In-Distribution Held-Out (n=1,200)"
        t2 = "(b) OOD Radiologist Consensus (n=100)"
        xl = "Count MAE ↓"
        ann1 = "Unified G3 escalates 45 (30 imp / 15 deg)\nOverall MAE −0.0035 vs. draft (p=0.0070)"
        ann2 = "G3+A0Prior Full6 leads (0.2396, hollow marker)\nFrozen NoPrior G3 cascade: 0.2587 (+0.0037)"
        pure_lbl = "G3+A0Prior"

    id_mae  = [0.2581, 0.2015, 0.0611, 0.0635, 0.0574, 0.0600]
    ood_mae = [0.3286, 0.2725, 0.2500, 0.2550, 0.2487, 0.2587]
    pure_v  = [0.2013, 0.2396]
    cols    = [C_ORIG, C_LLM, C_SUP, C_KD, C_SUP_CASC, C_CASC]
    y = np.arange(len(strats))

    for idx_ax, (ax, vals, pv, title) in enumerate([(ax1, id_mae, pure_v[0], t1), (ax2, ood_mae, pure_v[1], t2)]):
        ax.hlines(y, 0, vals, color="#CBD5E1", lw=1.6, zorder=2)
        for i, (v, c) in enumerate(zip(vals, cols)):
            mk = "D" if i == 5 else "o"
            sz = 96 if i in (1, 5) else 72
            ax.scatter(v, i, s=sz, color=c, marker=mk, edgecolor="#0F172A" if i in (1, 5) else "white", lw=1.1, zorder=4)
            ax.text(v + 0.010, i, f"{v:.4f}", va="center", ha="left", fontsize=8.1,
                    fontweight="bold" if v == min(vals) else "normal", color=C_DARK)
        # Reference hollow diamond on row 1 (Pure LLM on ID, G3+A0Prior on OOD)
        ref_tag = ("纯大模型λ=1.0" if lang == "zh" else "Pure LLM λ=1.0") if idx_ax == 0 else pure_lbl
        ax.scatter(pv, 1, s=74, facecolors="white", edgecolors=C_LLM, marker="D", lw=1.5, zorder=5)
        ax.text(pv - 0.010, 1.28, f"{ref_tag}: {pv:.4f}", ha="right", va="top", fontsize=6.9, color=C_LLM, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(strats, fontsize=8.2)
        ax.set_xlim(0, 0.395)
        ax.set_xlabel(xl)
        ax.set_title(title, pad=7, fontsize=9.2)
        clean_axes(ax, "x")

    ax1.invert_yaxis()
    ax1.axvline(0.2015, color=C_LLM, ls="--", lw=1.1, alpha=0.65)
    ax2.axvline(0.2396, color=C_LLM, ls="--", lw=1.1, alpha=0.65)
    ax1.text(0.125, 5.15, ann1, fontsize=7.3, color=C_CASC, va="center",
             bbox=dict(boxstyle="round,pad=0.30", fc="#ECFDF5", ec=C_CASC, lw=0.8))
    ax2.text(0.012, 5.15, ann2, fontsize=7.2, color=C_WARN, va="center",
             bbox=dict(boxstyle="round,pad=0.30", fc="#FEF2F2", ec=C_WARN, lw=0.8))

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig04_id_vs_ood_reversal_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# FIG 5: CRC Risk (3-group bar + acceptance rates!) & Escalated Gain (3-model grouped dot plot!)
# =====================================================================
def plot_fig05(lang: str):
    setup_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=300)
    fig.subplots_adjust(wspace=0.32)

    if lang == "zh":
        ds_lbls = ["同分布留出集\n(n=1,200)", "历史代理集\n(MIMIC-300)", "分布偏移医师集\n(RadEvalX, n=100)"]
        t1 = "(a) 三类级联实测正向额外损失 R+ 与放行率"
        t2 = "(b) 三类级联在升级子集上的平均纠偏收益 G_review"
        yl1 = "正向额外损失 R+ ↓"
        xl2 = "每例升级报告平均 MAE 改善 ↑ (正值=复审有效)"
        l_a0, l_20, l_kd, l_bud = "原版CREPE级联", "20k纯监督级联", "双教师中位数级联", "CRC 预算 ε=0.015"
    else:
        ds_lbls = ["In-Dist. Test\n(n=1,200)", "Hist. Proxy\n(MIMIC-300)", "OOD Radiologist\n(RadEvalX, n=100)"]
        t1 = "(a) Realized Positive Excess Loss R+ & Accept Rates"
        t2 = "(b) Escalated-Subset Mean Gain G_review (3 Cascades)"
        yl1 = "Positive Excess Loss R+ ↓"
        xl2 = "Mean MAE Gain per Escalated Report ↑"
        l_a0, l_20, l_kd, l_bud = "Orig. CREPE Cascade", "20k Sup. Cascade", "Dual-KD Cascade", "CRC Budget ε=0.015"

    x = np.arange(3)
    w = 0.26
    r_a0 = [0.00953, 0.00406, 0.00535]
    r_20 = [0.00640, 0.00935, 0.08228]
    r_kd = [0.00662, 0.01721, 0.05118]
    acc_a0 = ["27%", "14%", "4%"]
    acc_20 = ["96%", "96%", "99%"]
    acc_kd = ["96%", "98%", "78%"]

    b1 = ax1.bar(x - w, r_a0, width=w, color=C_ORIG,     label=l_a0, zorder=3)
    b2 = ax1.bar(x,     r_20, width=w, color=C_SUP_CASC, label=l_20, zorder=3)
    b3 = ax1.bar(x + w, r_kd, width=w, color=C_CASC,     label=l_kd, zorder=3)
    # Mark overshoot bars with crisp vermilion border
    for bar in (b3[1], b2[2], b3[2]):
        bar.set_edgecolor(C_WARN)
        bar.set_linewidth(1.8)
    ax1.axhline(0.015, color="#B45309", ls="--", lw=1.5, label=l_bud, zorder=4)
    for i in range(3):
        for dx, val, ac, col in [
            (-w, r_a0[i], acc_a0[i], C_DARK),
            (0,  r_20[i], acc_20[i], C_WARN if r_20[i] > 0.015 else C_DARK),
            (w,  r_kd[i], acc_kd[i], C_WARN if r_kd[i] > 0.015 else C_CASC),
        ]:
            prefix = "▲" if val > 0.015 else ""
            y_pos = val + 0.0024
            x_nudge = 0.0
            if i == 0 and dx == -w:
                y_pos = 0.0175
                x_nudge = -0.04
            elif i == 0 and dx == 0:
                y_pos = 0.0175
                x_nudge = 0.00
            elif i == 0 and dx == w:
                y_pos = 0.0275
                x_nudge = 0.04
            elif i == 1 and dx == 0:
                y_pos = 0.0175
            elif i == 1 and dx == w:
                y_pos = 0.0255
            ax1.text(i + dx + x_nudge, y_pos, f"{prefix}{val:.4f}\n({ac})", ha="center", va="bottom",
                     fontsize=5.9, fontweight="bold" if val > 0.015 or dx == w else "normal", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_lbls, fontsize=8.0)
    ax1.set_ylim(0, 0.106)
    ax1.set_ylabel(yl1)
    ax1.set_title(t1, pad=6, fontsize=9.1)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.2)
    clean_axes(ax1, "y")

    # (b) 3-model grouped dot plot on escalated subsets (clean spacing, zero overlap!)
    y2 = np.arange(3)
    g_a0 = [0.06436,  0.06261,  0.08856]
    g_20 = [0.08366, -0.16608,  0.13522]
    g_kd = [0.09350, -0.24037, -0.01660]
    n_a0 = ["n=876", "n=257", "n=96"]
    n_20 = ["n=54",  "n=11",  "n=1*"]
    n_kd = ["n=45",  "n=5",   "n=22"]

    ax2.axvline(0.0, color=C_DARK, lw=1.1, zorder=2)
    offs = [-0.25, 0.0, 0.25]
    for g_vals, n_lbls, off, col, mk, fc, lbl in [
        (g_a0, n_a0, offs[0], C_ORIG,     "o", "white",   l_a0),
        (g_20, n_20, offs[1], C_SUP_CASC, "s", C_SUP_CASC, l_20),
        (g_kd, n_kd, offs[2], C_CASC,     "D", C_CASC,    l_kd),
    ]:
        ys = y2 + off
        for yi, gv, nl in zip(ys, g_vals, n_lbls):
            ax2.hlines(yi, 0, gv, color=col, lw=1.6, alpha=0.65, zorder=2)
            ax2.scatter(gv, yi, s=64, facecolors=fc, edgecolors=col, marker=mk, lw=1.5, zorder=4)
            if gv >= 0:
                ax2.text(gv + 0.016, yi, f"+{gv:.4f} ({nl})", va="center", ha="left", fontsize=6.9,
                         fontweight="bold" if off == offs[2] else "normal", color=C_DARK if off != offs[2] else C_CASC)
            else:
                ax2.text(gv - 0.018, yi, f"{gv:.4f} ({nl})", va="center", ha="right", fontsize=6.9,
                         fontweight="bold" if off == offs[2] else "normal", color=C_WARN)
        ax2.scatter([], [], s=56, facecolors=fc, edgecolors=col, marker=mk, lw=1.5, label=lbl)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ds_lbls, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.54, 0.42)
    ax2.set_xlabel(xl2)
    ax2.set_title(t2, pad=6, fontsize=9.1)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.0)
    clean_axes(ax2, "x")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig05_crc_risk_and_review_gain_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# FIG 6: Omission Cost(5) (+20k Cascade, Orig single grey dot) & Paired Alert/Spec Dumbbells (+Always-Pos baseline!)
# =====================================================================
def plot_fig06(lang: str):
    setup_style(lang)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.3), dpi=300, sharey=True,
                                         gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    fig.subplots_adjust(wspace=0.12)

    if lang == "zh":
        models = [
            "MedGemma2 纯大模型 (λ=1.0)",
            "MedGemma2 固定参照全审",
            "原版轻量模型 (标量回归)",
            "20k 纯监督风险级联",
            "20k 纯监督草稿器",
            "双教师风险级联",
            "双教师蒸馏草稿器",
        ]
        t1 = "(a) 非对称漏报代价 Cost(5) ↓"
        t2 = "(b) 报告级显著漏报告警率"
        t3 = "(c) 阴性特异度 ↑ (44例阴性)"
        xl1, xl2, xl3 = "漏报代价 Cost(5) ↓ (低估罚5倍)", "告警率 (%)", "阴性特异度 (%)"
        l_std, l_q, l_orig = "标准计数决策", "83.3% 风险分位", "原版标量 (两者相同)"
        l_pos = "全报阳性基线"
    else:
        models = [
            "MedGemma2 Pure LLM (λ=1.0)",
            "MedGemma2 Fixed-Ref Full6",
            "Orig. Frozen CREPE (Scalar)",
            "20k Sup. Risk Cascade",
            "20k Sup. Drafter",
            "Dual-KD Risk Cascade",
            "Dual-KD Drafter",
        ]
        t1 = "(a) Asymmetric Omission Cost(5) ↓"
        t2 = "(b) Report-Level Alert Rate"
        t3 = "(c) Specificity ↑ (44 Negatives)"
        xl1, xl2, xl3 = "Omission Cost(5) ↓ (5× Underest.)", "Alert Rate (%)", "Specificity (%)"
        l_std, l_q, l_orig = "Standard Count", "83.3% Risk Quantile", "Orig. Scalar (Identical)"
        l_pos = "Always-Positive Baseline"

    c_std  = [1.6400, 1.5864, 1.6744, 2.7715, 2.7800, 3.7989, 3.9500]
    c_q    = [1.2600, 1.3326, 1.6744, 1.9515, 1.9600, 3.1449, 3.2000]
    al_std = [83, 85, 95, 98, 99, 89, 96]
    al_q   = [93, 93, 95, 99, 100, 96, 100]
    sp_std = [38.64, 34.09, 11.36, 4.55, 2.27, 25.00, 6.82]
    sp_q   = [15.91, 15.91, 11.36, 2.27, 0.00,  9.09, 0.00]
    y = np.arange(len(models))

    # Consistent symbol/color encoding across ALL 3 panels: orange circle = standard, teal diamond = 83.3% quantile, grey circle = Orig scalar
    for i in range(len(models)):
        if i == 2:  # Original CREPE scalar (identical)
            ax1.scatter(c_std[i],  i, s=80, color=C_ORIG, marker="o", zorder=4)
            ax1.text(c_std[i] + 0.09, i, f"{c_std[i]:.2f}", va="center", ha="left", fontsize=7.6, color=C_ORIG, fontweight="bold")
            ax2.scatter(al_std[i], i, s=80, color=C_ORIG, marker="o", zorder=4)
            ax2.text(al_std[i] - 1.2, i, f"{al_std[i]}%", va="center", ha="right", fontsize=7.5, color=C_ORIG, fontweight="bold")
            ax3.scatter(sp_std[i], i, s=80, color=C_ORIG, marker="o", zorder=4)
            ax3.text(sp_std[i] + 1.8, i, f"{sp_std[i]:.1f}%", va="center", ha="left", fontsize=7.5, color=C_ORIG, fontweight="bold")
        else:
            ax1.plot([c_q[i], c_std[i]], [i, i], color="#94A3B8", lw=2.0, zorder=2)
            ax1.scatter(c_std[i], i, s=72, color=C_WARN, marker="o", zorder=4)
            ax1.scatter(c_q[i],   i, s=76, color=C_CASC, marker="D", zorder=4)
            ax1.text(c_q[i] - 0.08,   i, f"{c_q[i]:.2f}",   va="center", ha="right", fontsize=7.5, fontweight="bold", color=C_CASC)
            ax1.text(c_std[i] + 0.08, i, f"{c_std[i]:.2f}", va="center", ha="left",  fontsize=7.5, color=C_WARN)

            ax2.plot([al_std[i], al_q[i]], [i, i], color="#94A3B8", lw=2.0, zorder=2)
            ax2.scatter(al_std[i], i, s=72, color=C_WARN, marker="o", zorder=4)
            ax2.scatter(al_q[i],   i, s=76, color=C_CASC, marker="D", zorder=4)
            ax2.text(al_std[i] - 1.2, i, f"{al_std[i]}%", va="center", ha="right", fontsize=7.3, color=C_WARN)
            ax2.text(al_q[i] + 1.2,   i, f"{al_q[i]}%",   va="center", ha="left",  fontsize=7.3, fontweight="bold", color=C_CASC)

            ax3.plot([sp_q[i], sp_std[i]], [i, i], color="#94A3B8", lw=2.0, zorder=2)
            ax3.scatter(sp_std[i], i, s=72, color=C_WARN, marker="o", zorder=4)
            ax3.scatter(sp_q[i],   i, s=76, color=C_CASC, marker="D", zorder=4)
            ax3.text(sp_std[i] + 1.6, i, f"{sp_std[i]:.1f}%", va="center", ha="left",  fontsize=7.3, color=C_WARN)
            if sp_std[i] - sp_q[i] > 6:
                ax3.text(sp_q[i] - 1.4, i, f"{sp_q[i]:.1f}%", va="center", ha="right", fontsize=7.1, fontweight="bold", color=C_CASC)

    # Always-Positive baselines in (b) and (c)
    ax2.axvline(100, color="#475569", ls="--", lw=1.3, zorder=2)
    ax3.axvline(0,   color="#475569", ls="--", lw=1.3, zorder=2)

    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0.75, 4.55)
    ax1.set_xlabel(xl1)
    ax1.set_title(t1, pad=6, fontsize=9.0)
    clean_axes(ax1, "x")

    ax2.set_xlim(74, 108)
    ax2.set_xticks([80, 90, 100])
    ax2.set_xlabel(xl2)
    ax2.set_title(t2, pad=6, fontsize=9.0)
    clean_axes(ax2, "x")

    ax3.set_xlim(-11, 52)
    ax3.set_xticks([0, 10, 20, 30, 40])
    ax3.set_xlabel(xl3)
    ax3.set_title(t3, pad=6, fontsize=9.0)
    clean_axes(ax3, "x")

    # Shared crisp bottom legend
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_WARN, markersize=7.5, label=l_std),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_CASC, markersize=7.5, label=l_q),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORIG, markersize=7.5, label=l_orig),
        Line2D([0], [0], color="#475569", ls="--", lw=1.4, label=f"{l_pos} (告警100% / 特异度0%)" if lang == "zh" else f"{l_pos} (Alert 100% / Spec 0%)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, -0.06), ncol=4, frameon=True, framealpha=0.95, fontsize=7.6)

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig06_omission_cost_and_alerts_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# =====================================================================
# FIG 7: System Efficiency (with 0-22ms inset in 7b + HTTP single point at np=8 in 7c!)
# =====================================================================
def plot_fig07(lang: str):
    setup_style(lang)
    fig = plt.figure(figsize=(12.6, 4.5), dpi=300)
    gs = fig.add_gridspec(1, 3, wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    gs_mid = gs[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.44)
    ax2_top = fig.add_subplot(gs_mid[0, 0])
    ax2_bot = fig.add_subplot(gs_mid[1, 0])
    ax3 = fig.add_subplot(gs[0, 2])

    if lang == "zh":
        steps = ["完整审计输出", "截断解释文本", "紧凑提示短键", "选择待审类别", "模板逐词元注入", "模板批量注入"]
        t1 = "(a) 单次复审后端拆解 (无前缀缓存)"
        xl1 = "单次复审延迟 (ms) ↓"
        t2_top = "(b1) 统一G3全队列单卡均时 (全审 vs 级联 vs 草稿)"
        t2_bot = "(b2) 统一G3级联阶段拆解放大 (含在线A0锚点)"
        t3 = "(c) 多客户端并发吞吐量 ↑ (含主工作点4.3%实测)"
        xl3 = "并发客户端数 (np)"
        yl3 = "实测吞吐量 (报告对/s, 对数尺度)"
        l_s1, l_rg, l_llm = "轻量预测", "按需图谱+A0", "按需复审"
        l_c1 = "高放行历史级联 (0.33%, n=300)"
        l_c_main = "主工作点统一G3级联 (4.3%, n=300)"
        l_c2 = "100%全量原生 (100%, n=120)"
        l_c3 = "历史HTTP np=8: 4.50"
    else:
        steps = ["Full Audit Output", "Truncate Expl.", "Compact Prompt", "Select Categories", "Token-by-Token", "Batched Template"]
        t1 = "(a) Single-Call Backend (Cold Prefix)"
        xl1 = "Verifier Latency (ms) ↓"
        t2_top = "(b1) Exact Full-Queue Unified G3 Latency (All Items)"
        t2_bot = "(b2) Unified G3 Cascade Stage Breakdown (+A0)"
        t3 = "(c) Multi-Client Throughput ↑ (+Primary 4.3% Op.)"
        xl3 = "Concurrent Clients (np)"
        yl3 = "Throughput (pairs / s, log scale)"
        l_s1, l_rg, l_llm = "Drafter", "Lazy RG+A0", "Lazy LLM"
        l_c1 = "High-Accept Cascade (0.33%, n=300)"
        l_c_main = "Primary Unified G3 (4.3%, n=300)"
        l_c2 = "100%-Call Native Full6 (100%, n=120)"
        l_c3 = "Legacy HTTP np=8: 4.50"

    lat_c = [2631.0, 1661.9, 1100.2, 720.4, 222.2, 140.4]
    y1 = np.arange(len(steps))
    cols_c = [C_ORIG, "#94A3B8", "#64748B", C_SUP, C_KD, C_CASC]
    ax1.barh(y1, lat_c, height=0.58, color=cols_c, zorder=3)
    for i, v in enumerate(lat_c):
        ax1.text(v + 48, i, f"{v:.1f} ms", va="center", ha="left", fontsize=7.6, fontweight="bold" if i in (0, 5) else "normal", color=C_DARK)
    ax1.text(2050, 4.35, "C4→C5 批量注入: 1.58×\nC0→C5 整链合计: 18.74×" if lang == "zh" else "C4→C5 Batch Only: 1.58×\nC0→C5 Full Chain: 18.74×",
             ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_CASC,
             bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_CASC, lw=0.8))
    ax1.set_yticks(y1)
    ax1.set_yticklabels(steps, fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 3300)
    ax1.set_xlabel(xl1)
    ax1.set_title(t1, pad=6, fontsize=8.9)
    clean_axes(ax1, "x")

    # (b1) Exact Full-Queue Unified G3 Live Timing (ALL 1,200 [45-esc Stage 6.2] / 300 / 100!)
    q_lbls = ["RadEvalX\n(n=100, 78.0%)", "留出全集\n(n=1200, 96.25%)" if lang == "zh" else "Locked All\n(n=1200, 96.25%)", "MIMIC-300\n(n=300, 98.33%)"]
    x2 = np.arange(3)
    w2 = 0.25
    full_ms  = [169.95, 185.42, 196.00]
    draft_ms = [4.30,   4.66,   4.77]
    s1_ms    = np.array([5.11, 4.90, 5.15])
    rg_ms    = np.array([5.86, 0.92, 0.53])   # lazy_rg + lazy_a0
    llm_ms   = np.array([31.03, 4.94, 2.75])
    tot_casc = s1_ms + rg_ms + llm_ms
    spds = ["4.04×", "17.21×", "23.23×"]

    ax2_top.bar(x2 - w2, full_ms,  width=w2, color=C_LLM,  label="全队列全审" if lang == "zh" else "Full-Q Verify", zorder=3)
    ax2_top.bar(x2,      tot_casc, width=w2, color=C_CASC, label="统一G3级联" if lang == "zh" else "Unified Casc.", zorder=3)
    ax2_top.bar(x2 + w2, draft_ms, width=w2, color=C_KD,   label="独立草稿" if lang == "zh" else "Draft Only",   zorder=3)
    for i in range(3):
        ax2_top.text(i - w2, full_ms[i] + 5, f"{full_ms[i]:.0f}", ha="center", va="bottom", fontsize=6.7, color=C_LLM, fontweight="bold")
        ax2_top.text(i + 0.06, tot_casc[i] + 5, f"{tot_casc[i]:.1f}\n({spds[i]})", ha="center", va="bottom", fontsize=6.4, color=C_CASC, fontweight="bold")
    ax2_top.set_xticks(x2)
    ax2_top.set_xticklabels([])
    ax2_top.set_ylim(0, 260)
    ax2_top.set_yticks([0, 100, 200])
    ax2_top.set_ylabel("ms ↓", fontsize=7.8)
    ax2_top.set_title(t2_top, pad=4, fontsize=8.0)
    ax2_top.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.2, handlelength=1.0, columnspacing=0.7)
    clean_axes(ax2_top, "y")

    # (b2) Clean bottom zoom: 0-48ms stacked breakdown!
    ax2_bot.bar(x2, s1_ms,  width=0.46, color=C_KD,      label=l_s1, zorder=3)
    ax2_bot.bar(x2, rg_ms,  width=0.46, bottom=s1_ms,    color="#F59E0B", label=l_rg, zorder=3)
    ax2_bot.bar(x2, llm_ms, width=0.46, bottom=s1_ms+rg_ms, color=C_CASC, label=l_llm, zorder=3)
    exact_e2e_ms = [42.02, 10.77, 8.43]
    for i in range(3):
        ax2_bot.text(i, tot_casc[i] + 1.3, f"{exact_e2e_ms[i]:.2f} ms", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_DARK)
    ax2_bot.set_xticks(x2)
    ax2_bot.set_xticklabels(q_lbls, fontsize=6.9)
    ax2_bot.set_ylim(0, 52.0)
    ax2_bot.set_yticks([0, 20, 40])
    ax2_bot.set_ylabel("ms ↓", fontsize=7.8)
    ax2_bot.set_title(t2_bot, pad=4, fontsize=8.1)
    ax2_bot.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.95, fontsize=6.2, handlelength=1.1, labelspacing=0.25)
    clean_axes(ax2_bot, "y")

    # (c) Concurrency: High-Accept (0.33%) + Primary Op Unified G3 (4.3%) + 100%-call Native L3 (100%) + HTTP np=8!
    nps = [1, 2, 4, 8]
    xi = np.arange(4)
    q_casc = [178.25, 168.10, 170.46, 166.67]
    q_main = [76.38,  73.79,  75.34,  76.12]
    q_l3   = [7.10,   6.93,   6.60,   6.40]
    ax3.plot(xi, q_casc, "-o", color=C_SUP,  lw=1.9, ms=5.8, label=l_c1,     zorder=3)
    ax3.plot(xi, q_main, "-D", color=C_CASC, lw=2.3, ms=6.2, label=l_c_main, zorder=4)
    ax3.plot(xi, q_l3,   "-s", color=C_LLM,  lw=2.0, ms=5.8, label=l_c2,     zorder=4)
    ax3.scatter([3], [4.50], s=68, facecolors="white", edgecolors=C_ORIG, marker="D", lw=1.6, label=l_c3, zorder=5)
    for i, (vc, vm, vl) in enumerate(zip(q_casc, q_main, q_l3)):
        ax3.text(i, vc * 1.13, f"{vc:.1f}", ha="center", va="bottom", fontsize=6.9, color=C_SUP, fontweight="bold")
        ax3.text(i, vm * 0.84, f"{vm:.1f}", ha="center", va="top",    fontsize=7.1, color=C_CASC, fontweight="bold")
        ax3.text(i, vl * 1.16, f"{vl:.2f}", ha="center", va="bottom", fontsize=6.9, color=C_LLM, fontweight="bold")
    ax3.text(2.86, 4.45, "4.50", ha="right", va="center", fontsize=7.0, fontweight="bold", color=C_ORIG)
    ax3.set_yscale("log")
    ax3.set_ylim(2.6, 440)
    ax3.set_xticks(xi)
    ax3.set_xticklabels([str(n) for n in nps])
    ax3.set_xlabel(xl3)
    ax3.set_ylabel(yl3)
    ax3.set_title(t3, pad=6, fontsize=8.8)
    ax3.legend(loc="center right", bbox_to_anchor=(1.0, 0.37), frameon=True, framealpha=0.95, fontsize=6.2)
    clean_axes(ax3, "y")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig07_system_efficiency_layers_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# FIG 8: Reference-Free CXR Extension (+Uninformative baselines in 8a & 8c, clean divider in 8b, unified metric colors in 8c!)
# =====================================================================
def plot_fig08(lang: str):
    setup_style(lang)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.4), dpi=300)
    fig.subplots_adjust(wspace=0.36)

    if lang == "zh":
        m_lbls = ["仅胸片", "仅文本", "通用视觉\n融合", "医学视觉\n融合"]
        t1 = "(a) 总体检测指标 (留出集 n=1,000)"
        t2 = "(b) 视觉增量与图像打乱对照 (ΔAP)"
        t3 = "(c) 零样本VLM复审边界 (开发子集 n=120)"
        diff_lbls = ["整体融合增量\n(vs 纯文本)", "漏报类别 OM\n(vs 纯文本)", "虚假发现 FP\n(vs 纯文本)",
                     "位置错误 LOC*\n(vs 纯文本)", "程度错误 SEV*\n(vs 纯文本)", "正确图 vs\n打乱图 (同模型)"]
        v_lbls = ["医学融合\n草稿器\n(10.6ms)", "MedGemma2\n零样本VLM\n(429.5ms)", "Gemma4\n零样本VLM\n(441.1ms)", "50%软集成\n(225.3ms\n估算)"]
        u_box = "60%阳性无信息参照: 常数AP 0.600 · AUROC 0.500 · 全阳F1 0.750"
        xl2 = "AP 差值 (误差线为可用配对 95% CI)"
        l_bap, l_bf1 = "常数 AP 基线 (0.6667)", "全报阳性 F1 基线 (0.8000)"
    else:
        m_lbls = ["Image\nOnly", "Text\nOnly", "Generic\nFusion", "Medical\nFusion"]
        t1 = "(a) Overall Metrics (Locked Test, n=1,000)"
        t2 = "(b) Visual Gain & Image-Shuffle (ΔAP)"
        t3 = "(c) Zero-Shot VLM Boundary (Dev, n=120)"
        diff_lbls = ["Overall Fusion\n(vs. Text-Only)", "Omission OM\n(vs. Text-Only)", "False Pred. FP\n(vs. Text-Only)",
                     "Location LOC*\n(vs. Text-Only)", "Severity SEV*\n(vs. Text-Only)", "Matched vs.\nShuffled Image"]
        v_lbls = ["Med-Fusion\nDrafter\n(10.6ms)", "MedGemma2\n0-Shot VLM\n(429.5ms)", "Gemma4\n0-Shot VLM\n(441.1ms)", "50% Soft Ens.\n(225.3ms\nest.)"]
        u_box = "Uninformative (60% pos): AP 0.600 · AUROC 0.500 · All-Pos F1 0.750"
        xl2 = "ΔAP (Error Bars = Available 95% CI)"
        l_bap, l_bf1 = "Const. AP Base (0.6667)", "All-Pos F1 Base (0.8000)"

    ap_v  = [0.6117, 0.8735, 0.8777, 0.8911]
    auc_v = [0.5235, 0.8046, 0.8094, 0.8290]
    f1_v  = [0.7500, 0.7723, 0.7631, 0.7841]
    x1 = np.arange(4)
    w1 = 0.25
    ax1.bar(x1 - w1, ap_v,  width=w1, color=C_KD,   label="AP ↑", zorder=3)
    ax1.bar(x1,      auc_v, width=w1, color=C_SUP,  label="AUROC ↑", zorder=3)
    ax1.bar(x1 + w1, f1_v,  width=w1, color=C_CASC, label="F1@0.5 ↑", zorder=3)
    for i in range(4):
        ax1.text(i - w1, ap_v[i] + 0.014, f"{ap_v[i]:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_KD)
    ax1.text(1.5, 1.07, u_box, ha="center", va="center", fontsize=6.4, color="#475569", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax1.set_xticks(x1)
    ax1.set_xticklabels(m_lbls, fontsize=7.8)
    ax1.set_ylim(0, 1.24)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("指标得分 ↑" if lang == "zh" else "Score ↑")
    ax1.set_title(t1, pad=6, fontsize=8.9)
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=7.0)
    clean_axes(ax1, "y")

    # (b) Zero-centered delta AP + clean separator line before image-shuffle row
    diffs = [0.0175, 0.1404, 0.0404, -0.0211, -0.1342, 0.0365]
    ci_lo = [0.0064, 0.0802, 0.0202, None, None, 0.0243]
    ci_hi = [0.0297, 0.1914, 0.0605, None, None, 0.0498]
    y2 = np.arange(len(diffs))
    cols2 = [C_CASC if d > 0 else C_WARN for d in diffs]
    ax2.barh(y2, diffs, height=0.52, color=cols2, alpha=0.88, zorder=3)
    for i, (d, lo, hi) in enumerate(zip(diffs, ci_lo, ci_hi)):
        if lo is not None:
            ax2.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="none", ecolor=C_DARK, elinewidth=1.3, capsize=3, zorder=5)
        if d >= 0:
            x_txt = (hi if hi is not None else d) + 0.008
            ax2.text(x_txt, i, f"+{d:.4f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=C_CASC)
        else:
            ax2.text(d - 0.008, i, f"{d:.4f}", va="center", ha="right", fontsize=7.4, fontweight="bold", color=C_WARN)
    ax2.axhline(4.5, color="#94A3B8", ls="--", lw=1.0, zorder=2)
    ax2.axvline(0.0, color=C_DARK, lw=1.0, zorder=4)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(diff_lbls, fontsize=7.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.22, 0.275)
    ax2.set_xlabel(xl2, fontsize=8.3)
    ax2.set_title(t2, pad=6, fontsize=8.9)
    clean_axes(ax2, "x")

    # (c) Dev-120 Multimodal Boundary + BOTH uninformative baselines (AP=0.6667, All-Pos F1=0.8000!) + consistent metric colors!
    v_ap = [0.9046, 0.7306, 0.7337, 0.9067]
    v_f1 = [0.7895, 0.2222, 0.2609, 0.6400]
    x3 = np.arange(4)
    w3 = 0.34
    ax3.bar(x3 - w3/2, v_ap, width=w3, color=C_KD,   label="AP ↑", zorder=3)
    ax3.bar(x3 + w3/2, v_f1, width=w3, color="#99F6E4", edgecolor=C_CASC, lw=1.0, hatch="//", label="F1@0.5 ↑", zorder=3)
    ax3.axhline(0.6667, color=C_KD,   ls=":",  lw=1.4, label=l_bap, zorder=4)
    ax3.axhline(0.8000, color=C_WARN, ls="--", lw=1.4, label=l_bf1, zorder=4)
    for i, (a, f) in enumerate(zip(v_ap, v_f1)):
        ax3.text(i - w3/2, a + 0.014, f"{a:.4f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_KD)
        ax3.text(i + w3/2, f + 0.014, f"{f:.4f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_DARK)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(v_lbls, fontsize=7.2)
    ax3.set_ylim(0, 1.24)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_ylabel("指标得分 (开发子集 n=120, 80阳)" if lang == "zh" else "Score (Dev Slice, n=120, 80 Pos)")
    ax3.set_title(t3, pad=6, fontsize=8.9)
    ax3.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.5)
    clean_axes(ax3, "y")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"fig08_multimodal_cxr_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# APPENDIX FIG A1: (a) 4-Point Oracle vs CRC vs Standalone Draft vs Full6; (b) Pure R+ Sensitivity with Per-Config Budgets!
# =====================================================================
def plot_figA1(lang: str):
    setup_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=300)
    fig.subplots_adjust(wspace=0.30)

    if lang == "zh":
        ds = ["留出集 1,200\n(Stage4 96.2% / Ora 91.5%)", "历史 MIMIC-300\n(Stage4 98.3% / Ora 86.7%)", "医师集 RadEvalX\n(Stage4 80.0% / Ora 52.0%)"]
        t1 = "(a) Stage 4 历史对照: 草稿、CRC、Oracle 与全审"
        t2 = "(b) Stage 4 CRC 敏感性：纯正向额外损失 R+ vs 预算"
        l_dr, l_crc, l_ora, l_f6 = "独立双教师草稿", "Stage 4 历史 CRC 级联", "事后理想 Oracle 最优", "Stage 4 固定参照全审"
        cfg_lbls = ["B=5.0, ε=0.015\n(Stage4 · .0604 · 96.2%)", "B=5.0, ε=0.025\n(放宽 · .0631 · 99.9%)", "B=1.5, ε=0.015*\n(截断 · .0616 · 99.2%)"]
        l_id, l_ood, l_bud = "同分布留出 R+ ↓", "OOD 医师集 R+ ↓", "各配置对应风险预算 ε"
    else:
        ds = ["Locked 1,200\n(Stage4 96.2% / Ora 91.5%)", "Hist. MIMIC-300\n(Stage4 98.3% / Ora 86.7%)", "OOD RadEvalX\n(Stage4 80.0% / Ora 52.0%)"]
        t1 = "(a) Stage 4 Ref: Draft, CRC, Oracle & Always-Verify"
        t2 = "(b) Stage 4 CRC Sensitivity: Pure R+ vs. Own Budget"
        l_dr, l_crc, l_ora, l_f6 = "Standalone Dual-KD Draft", "Stage 4 Hist. CRC Cascade", "Oracle Optimum (Post-Hoc)", "Stage 4 Fixed-Ref Full6"
        cfg_lbls = ["B=5.0, ε=0.015\n(Stage4 · .0604 · 96.2%)", "B=5.0, ε=0.025\n(Relaxed · .0631 · 99.9%)", "B=1.5, ε=0.015*\n(Trunc. · .0616 · 99.2%)"]
        l_id, l_ood, l_bud = "In-Dist. Test R+ ↓", "OOD RadEvalX R+ ↓", "Config-Specific Budget ε"

    # (a) 4-point horizontal dot plot (no crowded bars, explicit coverage labels!)
    y1 = np.arange(3)
    dr_v  = [0.06333, 0.09667, 0.25500]
    crc_v = [0.06038, 0.10072, 0.25314]
    ora_v = [0.05100, 0.08279, 0.17616]
    f6_v  = [0.20939, 0.22691, 0.23826]
    offs  = [-0.24, -0.08, 0.08, 0.24]
    for vals, off, col, mk, fc, lbl in [
        (ora_v, offs[0], "#15803D", "*", "white", l_ora),
        (crc_v, offs[1], C_CASC,    "D", C_CASC,  l_crc),
        (dr_v,  offs[2], C_KD,      "o", C_KD,    l_dr),
        (f6_v,  offs[3], C_LLM,     "s", C_LLM,   l_f6),
    ]:
        ys = y1 + off
        for yi, v in zip(ys, vals):
            ax1.hlines(yi, 0, v, color="#E2E8F0", lw=1.2, zorder=1)
            ax1.scatter(v, yi, s=110 if mk == "*" else 62, facecolors=fc, edgecolors=col, marker=mk, lw=1.4, zorder=4)
            ax1.text(v + 0.007, yi, f"{v:.4f}", va="center", ha="left", fontsize=7.0,
                     fontweight="bold" if off == offs[1] else "normal", color=col)
        ax1.scatter([], [], s=88 if mk == "*" else 56, facecolors=fc, edgecolors=col, marker=mk, lw=1.4, label=lbl)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(ds, fontsize=7.7)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.325)
    ax1.set_xlabel("计数平均绝对误差 MAE ↓" if lang == "zh" else "Count MAE ↓")
    ax1.set_title(t1, pad=6, fontsize=8.9)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=True, framealpha=0.95, fontsize=7.1)
    clean_axes(ax1, "x")

    # (b) PURE R+ Sensitivity ONLY + Per-config individual budget segments!
    x2 = np.arange(3)
    w2 = 0.32
    id_rp  = [0.00604, 0.01209, 0.01038]
    ood_rp = [0.06498, 0.07884, 0.07289]
    buds   = [0.015,   0.025,   0.015]

    ax2.bar(x2 - w2/2, id_rp,  width=w2, color=C_CASC, label=l_id,  zorder=3)
    ax2.bar(x2 + w2/2, ood_rp, width=w2, color=C_WARN, label=l_ood, zorder=3)
    for i in range(3):
        ax2.plot([i - 0.40, i + 0.40], [buds[i], buds[i]], color="#0F172A", ls="--", lw=1.7,
                 label=l_bud if i == 0 else "", zorder=5)
        if i == 2:
            ax2.text(i - w2/2, id_rp[i] * 0.50, f"{id_rp[i]:.4f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
        else:
            ax2.text(i - w2/2, id_rp[i] + 0.0016, f"{id_rp[i]:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_CASC)
        ax2.text(i + w2/2, ood_rp[i] + 0.0022, f"{ood_rp[i]:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_WARN)
        ax2.text(i - 0.39, buds[i] + 0.0020, f"ε={buds[i]:.3f}", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfg_lbls, fontsize=7.1)
    ax2.set_ylim(0, 0.098)
    ax2.set_ylabel("正向额外损失 R+ ↓" if lang == "zh" else "Positive Excess Loss R+ ↓")
    ax2.set_title(t2, pad=6, fontsize=8.9)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.1)
    clean_axes(ax2, "y")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"figA1_oracle_and_crc_sensitivity_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# APPENDIX FIG A2: Conflict Graph Attribution & Category Gate vs Full6 (clean spacing + Chinese-first title)
# =====================================================================
def plot_figA2(lang: str):
    setup_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    fig.subplots_adjust(wspace=0.46)

    if lang == "zh":
        t1 = "(a) RadEvalX 100 修正后图谱机制拆解与 2×2 析因 (MAE ↓)"
        t2 = "(b) 规则类别选择 (E3a) − 六类全审 (Full6) MAE 差值"
        m_lbls = [
            "G1 医学词典\n规则对照",
            "G0 无图提示\n(无先验基线)",
            "G2 纯文本\n句差分",
            "G3a 贪心匹配\n(保留未匹配实体)",
            "G3 完整匈牙利\n+7属性 (AP4 .737)",
            "G3b 仅未匹配实体\n(去属性·AP4 .740)",
            "G0 + A0先验\n(2×2·AP4 .794)",
            "G3 + A0先验\n(2×2最优·AP4 .806)",
        ]
        pairs = ["MedGemma2 · RadEvalX", "Gemma4 · RadEvalX", "Ministral · RadEvalX",
                 "MedGemma2 · MIMIC-300", "Gemma4 · MIMIC-300", "Ministral · MIMIC-300"]
        xl2 = "MAE 差值 (正值表示规则选类误差更高)"
        sig_note = "全量留出1,200例: G0 0.2094→G3 0.2015 (p=0.0008)\n同口径级联: G0 0.0604 vs G3 0.0600 (p=0.561; 相对草稿 p=0.0070)"
    else:
        t1 = "(a) RadEvalX 100 Corrected KG Mechanism & 2×2 Factorial (MAE ↓)"
        t2 = "(b) Rule Category Gate (E3a) minus Full6 MAE Difference"
        m_lbls = [
            "G1 Lexicon Rules\n(CPU Regex)",
            "G0 No Graph\n(No-Prior Base)",
            "G2 Text Diff\n(Sentence Diff)",
            "G3a Greedy Match\n(+Unmatched Ents)",
            "G3 Full Hungarian\n+7-Attr (AP4 .737)",
            "G3b Entity-Only\n(No Attr·AP4 .740)",
            "G0 + A0 Prior\n(2×2·AP4 .794)",
            "G3 + A0 Prior\n(2×2 Best·AP4 .806)",
        ]
        pairs = ["MedGemma2 · RadEvalX", "Gemma4 · RadEvalX", "Ministral · RadEvalX",
                 "MedGemma2 · MIMIC-300", "Gemma4 · MIMIC-300", "Ministral · MIMIC-300"]
        xl2 = "ΔMAE (positive = category gate worse)"
        sig_note = "Locked 1,200 Full: G0 0.2094→G3 0.2015 (p=0.0008)\nMatched Cascade: G0 .0604 vs G3 .0600 (p=.561; vs Draft p=.0070)"

    vals1 = [0.3294, 0.3098, 0.3084, 0.2739, 0.2725, 0.2531, 0.2664, 0.2396]
    cols1 = [C_WARN, C_ORIG, C_SUP, "#6366F1", C_CASC, "#14B8A6", C_KD, "#065F46"]
    p_tags = ["p=.0001*", "p=.0090*", "p=.0152*", "p=.731*", "Full G3", "p=.0074*", "p=.0280†", "2×2 Best"]
    y1 = np.arange(len(vals1))
    bars1 = ax1.barh(y1, vals1, height=0.62, color=cols1, edgecolor="white", lw=0.6, zorder=3)
    bars1[4].set_edgecolor("#0F172A"); bars1[4].set_linewidth(1.3)
    bars1[7].set_edgecolor("#0F172A"); bars1[7].set_linewidth(1.3)
    for i, (v, pt) in enumerate(zip(vals1, p_tags)):
        ax1.text(v + 0.005, i, f"{v:.4f} ({pt})", va="center", ha="left", fontsize=6.6,
                 fontweight="bold" if i in (4, 5, 7) else "normal", color="#065F46" if i in (4, 7) else C_DARK)
    ax1.axhline(5.5, color="#94A3B8", ls="--", lw=1.0, zorder=2)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(m_lbls, fontsize=6.9)
    ax1.set_ylim(8.75, -0.6)
    ax1.set_xlim(0, 0.465)
    ax1.set_xlabel("复审器计数 MAE ↓ (*相对完整G3无先验 / †相对G3+先验)" if lang == "zh" else "Verifier MAE ↓ (*vs Full G3 NoPrior / †vs G3+Prior)", fontsize=7.4)
    ax1.set_title(t1, pad=6, fontsize=8.6)
    ax1.text(0.232, 8.52, sig_note, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_CASC,
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_CASC, lw=0.8))
    clean_axes(ax1, "x")

    diffs = [0.00879, -0.01626, 0.00562, 0.00648, 0.00648, 0.00504]
    y2 = np.arange(6)
    cols = [C_WARN if d > 0 else C_CASC for d in diffs]
    ax2.barh(y2, diffs, height=0.54, color=cols, zorder=3)
    ax2.axvline(0.0, color=C_DARK, lw=1.1, zorder=4)
    for i, d in enumerate(diffs):
        if d >= 0:
            ax2.text(d + 0.0008, i, f"+{d:.4f}", va="center", ha="left", fontsize=7.7, fontweight="bold", color=C_WARN)
        else:
            ax2.text(d - 0.0008, i, f"{d:.4f}", va="center", ha="right", fontsize=7.7, fontweight="bold", color=C_CASC)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(pairs, fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.024, 0.0155)
    ax2.set_xlabel(xl2)
    ax2.set_title(t2, pad=6, fontsize=8.9)
    clean_axes(ax2, "x")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"figA2_graph_and_category_ablation_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# =====================================================================
# APPENDIX FIG A3: (a) Log-scale Point+Range Tail Latency + Always-Verify Mean lines; (b) VLM Acceptance Curve + Endpoint & Ref Baselines
# =====================================================================
def plot_figA3(lang: str):
    setup_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), dpi=300)
    fig.subplots_adjust(wspace=0.30)

    if lang == "zh":
        t1 = "(a) 统一G3全队列分位延迟 vs 全队列全审均时 (对数尺度)"
        t2 = "(b) 无参考胸片软集成放行率曲线 (开发子集 n=120)"
        qs = ["留出全集 1,200\n(96.25%放行)", "RadEvalX 100\n(78.0%放行)", "MIMIC-300\n(98.33%放行)"]
        yl1 = "端到端延迟 (ms, 对数尺度)"
        xl2 = "草稿器直接放行率 (%)"
        yl2 = "指标得分 ↑"
        l_full = "全队列全审均时"
        ref_txt = "参照: 独立MedGemma2 VLM (AP 0.7306, F1 0.2222) · 全报阳性 F1 0.8000"
        ep0, ep100 = "0%\n(全调VLM\n软集成)", "100%\n(仅微调\n草稿)"
    else:
        t1 = "(a) Unified G3 Full-Queue Quantile Latencies (Log Scale)"
        t2 = "(b) Multimodal Soft-Ensemble Sweep (Dev, n=120)"
        qs = ["Locked 1,200\n(96.25% acc)", "RadEvalX 100\n(78.0% acc)", "MIMIC-300\n(98.33% acc)"]
        yl1 = "E2E Latency (ms, log scale)"
        xl2 = "Drafter Acceptance Rate (%)"
        yl2 = "Metric Score ↑"
        l_full = "Full-Q Always-Verify"
        ref_txt = "Ref: Standalone MedGemma2 VLM (AP 0.7306, F1 0.2222) · All-Pos F1 0.8000"
        ep0, ep100 = "0%\n(All-VLM\nSoft Ens.)", "100%\n(Drafter\nOnly)"

    # (a) Log-scale point-and-stem plot (Exact Full-Queue Stage 6 Unified G3!)
    x1 = np.arange(3)
    p50  = [4.73, 5.03, 4.96]
    mean = [10.77, 42.02, 8.43]
    p95  = [6.19, 180.11, 6.28]
    p99  = [164.20, 201.93, 185.94]
    full_m = [185.42, 169.95, 196.00]

    for i in range(3):
        ax1.vlines(i, p50[i], p99[i], color="#CBD5E1", lw=3.0, zorder=2)
        ax1.plot([i - 0.28, i + 0.28], [full_m[i], full_m[i]], color=C_LLM, ls="--", lw=2.0,
                 label=l_full if i == 0 else "", zorder=3)
        ax1.text(i, full_m[i] * 1.25, f"{full_m[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_LLM)
        p99_y = p99[i] * 0.62 if i != 1 else p99[i] * 1.18
        ax1.text(i + 0.14, p99_y, f"P99 {p99[i]:.1f}", ha="left", va="center", fontsize=6.7, fontweight="bold", color=C_WARN)
        ax1.text(i - 0.16, mean[i], f"μ {mean[i]:.1f}", ha="right", va="center", fontsize=6.7, fontweight="bold", color=C_CASC)
    ax1.scatter(x1, p50,  s=64, color=C_SUP,     marker="o", label="P50",  zorder=4)
    ax1.scatter(x1, mean, s=72, color=C_CASC,    marker="D", label="Mean", zorder=5)
    ax1.scatter(x1, p95,  s=64, color="#F59E0B", marker="^", label="P95",  zorder=4)
    ax1.scatter(x1, p99,  s=74, color=C_WARN,    marker="s", label="P99",  zorder=5)
    ax1.set_yscale("log")
    ax1.set_ylim(2.8, 560)
    ax1.set_xlim(-0.55, 2.72)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(qs, fontsize=7.9)
    ax1.set_ylabel(yl1)
    ax1.set_title(t1, pad=6, fontsize=8.9)
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.8)
    clean_axes(ax1, "y")

    # (b) Soft-ensemble acceptance sweep + All-Pos F1=0.8000 line + explicit endpoint labels!
    accs = [0, 30, 50, 70, 85, 100]
    aps  = [0.9040, 0.9057, 0.9067, 0.8962, 0.8996, 0.9046]
    aucs = [0.8105, 0.8117, 0.8139, 0.7917, 0.7964, 0.8067]
    f1s  = [0.3838, 0.5455, 0.6400, 0.7164, 0.7571, 0.7895]
    ax2.plot(accs, aps,  "-o", color=C_KD,   lw=2.1, ms=5.8, label="AP ↑", zorder=4)
    ax2.plot(accs, aucs, "-s", color=C_SUP,  lw=2.0, ms=5.4, label="AUROC ↑", zorder=4)
    ax2.plot(accs, f1s,  "-^", color=C_CASC, lw=2.2, ms=6.0, label="F1@0.5 ↑", zorder=4)
    ax2.axhline(0.8000, color=C_WARN, ls="--", lw=1.2, label="全阳 F1 (0.8000)" if lang == "zh" else "All-Pos F1 (0.8000)", zorder=2)
    for x, a, f in zip([0, 50, 100], [0.9040, 0.9067, 0.9046], [0.3838, 0.6400, 0.7895]):
        ax2.text(x, a + 0.022, f"{a:.4f}", ha="center", va="bottom", fontsize=7.0, color=C_KD, fontweight="bold")
        ax2.text(x, f - 0.045, f"{f:.4f}", ha="center", va="top",    fontsize=7.0, color=C_CASC, fontweight="bold")
    ax2.text(50, 0.255, ref_txt, ha="center", va="center", fontsize=6.4, color="#475569", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax2.set_xticks(accs)
    ax2.set_xticklabels([ep0, "30%", "50%", "70%", "85%", ep100], fontsize=7.1)
    ax2.set_ylim(0.21, 1.01)
    ax2.set_xlim(-8, 108)
    ax2.set_xlabel(xl2)
    ax2.set_ylabel(yl2)
    ax2.set_title(t2, pad=6, fontsize=8.9)
    ax2.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=6.9)
    clean_axes(ax2, "y")

    out = (OUT_ZH if lang == "zh" else OUT_EN) / f"figA3_tail_latency_and_vlm_curve_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    for lg in ("zh", "en"):
        plot_fig02(lg)
        plot_fig03(lg)
        plot_fig04(lg)
        plot_fig05(lg)
        plot_fig06(lg)
        plot_fig07(lg)
        plot_fig08(lg)
        plot_figA1(lg)
        plot_figA2(lg)
        plot_figA3(lg)
        print(f"[OK] Generated all 10 final V7-polished figures for {lg}")
