"""Draws every figure, table and equation in EdgeLayer K7 from the result files in results/."""
import json, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c9c9c9", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.labelcolor": "#666666", "savefig.dpi": 180})
INK, MUTE, GRID = "#191919", "#666666", "#ececec"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
def load(n): return [json.loads(x) for x in open(f"results/results_{n}.jsonl") if x.strip()]
def pct(rows, config, level, window, pick=lambda r: r["right"]):
    x = [v for r in rows if r["kind"] == "answers" and (r["config"], r["level"], r["window"]) == (config, level, window) for v in pick(r)]
    assert x, (config, level, window); return 100 * sum(x) / len(x)
own = lambda r: [r["right"][r["picked_for"]]]
other = lambda r: [v for i, v in enumerate(r["right"]) if i != r["picked_for"]]
RO, EV, SQ, KE, CP = (load(n) for n in ("rounding", "eviction", "second_question", "keys", "cpu"))
TESTS = [("easy", "16k", "Easy, 16k"), ("hard", "16k", "Hard, 16k"), ("easy", "32k", "Easy, 32k")]
from decimal import Decimal, ROUND_HALF_UP
def hu(v, d=0): return str(Decimal(str(round(v, 6))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))       # round halves up
def fmt(v): return hu(v)
def title(fig, t, s, x=0.02):
    fig.text(x, 0.965, t, fontsize=17, fontweight="bold", va="top"); fig.text(x, 0.895, s, fontsize=12.5, color=MUTE, va="top")
def save(fig, name): fig.savefig(f"figures/{name}.png", facecolor="white"); plt.close(fig); print(name)
def ygrid(ax): ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, lw=1); ax.tick_params(length=0); ax.spines["left"].set_visible(False)

def bars(ax, groups, series, colors, width=0.25):
    for j, (label, vals) in enumerate(series):
        for i, v in enumerate(vals):
            x = i + (j - (len(series) - 1) / 2) * (width + 0.02)
            ax.bar(x, v, width, color=colors[j], label=label if i == 0 else None)
            ax.text(x, v + 1.5, fmt(v), ha="center", fontsize=11.5, color=INK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, color=INK); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ygrid(ax)
    ax.set_ylabel("Questions answered right (%)")

# F1: how the test works
fig = plt.figure(figsize=(11, 5.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 110); ax.set_ylim(0, 54); ax.axis("off")
title(fig, "One report, five hidden facts, five questions", "Each fact is one sentence at a fixed depth. The hard version adds three look-alikes per fact.")
def strip(y, name, note, looks):
    ax.text(3, y + 9.6, name, fontsize=13.5, fontweight="bold"); ax.text(17, y + 9.6, note, fontsize=12, color=MUTE)
    ax.add_patch(FancyBboxPatch((3, y), 104, 7, boxstyle="round,pad=0,rounding_size=1", fc="#f3f3f3", ec="#dddddd"))
    for x in looks: ax.add_patch(Rectangle((3 + 1.04 * x, y), 0.8, 7, color=ORANGE, alpha=.75))
    for i, d in enumerate((10, 30, 50, 70, 90)):
        ax.add_patch(Rectangle((3 + 1.04 * d - .7, y), 1.6, 7, color=BLUE)); ax.text(3 + 1.04 * d, y - 2.6, f"{d}%", ha="center", fontsize=11, color=MUTE)
strip(29, "Easy", "five facts in 16k or 32k tokens of ordinary report text", [])
strip(11, "Hard", "same facts, plus the same kind of sentence about other sites", [4, 7, 15, 19, 24, 35, 41, 44, 55, 58, 63, 76, 80, 84, 96])
for x, c, t in ((3, BLUE, "Fact:  “The access tunnel at the Ravensby site is painted green.”"), (62, ORANGE, "Look-alike:  “… at the Denby site is painted red.”")):
    ax.add_patch(Rectangle((x, 2.2), 1.6, 2.4, color=c)); ax.text(x + 2.8, 3.4, t, fontsize=12, va="center")
save(fig, "f1_the_test")

# F2: rounding
C = ["f16", "q8_0", "K8/V4", "K4/V8", "q4_0"]; size = {"f16": 100, "q8_0": 53, "K8/V4": 41, "K4/V8": 41, "q4_0": 28}
fig = plt.figure(figsize=(11, 5.8)); ax = fig.add_axes([0.07, 0.13, 0.91, 0.62])
bars(ax, [f"{c}\n{size[c]}% of the size" for c in C], [(t, [pct(RO, c, l, w) for c in C]) for l, w, t in TESTS], [BLUE, ORANGE, AQUA])
title(fig, "8-bit keys keep the answers. 4-bit keys lose them.", "Qwen3-1.7B in llama.cpp, 200 answers per bar. K8/V4 means 8-bit keys and 4-bit values.")
fig.legend(loc="upper left", bbox_to_anchor=(0.06, 0.85), ncol=3, frameon=False, fontsize=12); save(fig, "f2_rounding")

# F3: grouping
fig = plt.figure(figsize=(11, 5.6)); ax = fig.add_axes([0.07, 0.13, 0.91, 0.62]); G = ["4-bit, keys per channel", "4-bit, keys per token", "2-bit, keys per channel", "2-bit, keys per token"]
bars(ax, ["4-bit\none ruler per channel", "4-bit\none ruler per token", "2-bit\none ruler per channel", "2-bit\none ruler per token"], [(t, [pct(KE, c, l, w) for c in G]) for l, w, t in TESTS], [BLUE, ORANGE, AQUA])
title(fig, "Same bits, different ruler", "Only the way the keys are grouped changes. Qwen3-1.7B in Hugging Face, no rotation, 200 answers per bar.")
fig.legend(loc="upper left", bbox_to_anchor=(0.06, 0.85), ncol=3, frameon=False, fontsize=12); save(fig, "f3_grouping")

# F4: round or evict
K = [53, 41, 28, 10, 5]
snap = [pct(SQ, f"SnapKV-reuse, clean {k}%", "easy", "16k") for k in K]
zipv = [pct(EV, f"KVzip {k}%", "easy", "16k") if k >= 28 else pct(SQ, f"KVzip, {k}%", "easy", "16k") for k in K]
rnd = [pct(RO, c, "easy", "16k") for c in ("q8_0", "K8/V4", "q4_0")]
fig = plt.figure(figsize=(11, 5.8)); ax = fig.add_axes([0.07, 0.14, 0.56, 0.58]); X = range(5)
for y, c, n, dy in ((zipv, AQUA, "KVzip", 0), (snap, ORANGE, "SnapKV", 0)):
    ax.plot(X, y, color=c, lw=2.2, marker="o", ms=9, mec="white", mew=1.5, label=n, zorder=3)
ax.plot(range(3), rnd, color=BLUE, lw=2.2, marker="s", ms=9, mec="white", mew=1.5, label="Rounding (q8_0, K8/V4, q4_0)", zorder=4)
for x, v, d, ha in ((2, snap[2], 4, "center"), (2, rnd[2], -7.5, "right"), (2, zipv[2], -8, "center"), (3, snap[3], 4, "center"), (3, zipv[3], -8, "center"), (4, snap[4], 4, "center"), (4, zipv[4], -8, "center")):
    ax.text(x + (-.08 if ha == "right" else 0), v + d + (3.5 if ha == "right" else 0), hu(v) if v != 99.5 else "99.5", ha=ha, fontsize=11.5)
ax.set_xticks(X); ax.set_xticklabels([f"{k}%" for k in K], color=INK); ax.set_xlabel("Share of the cache that's left"); ax.set_ylabel("Questions answered right (%)")
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlim(-.25, 4.3); ygrid(ax); ax.set_title("Easy, 16k", loc="left", fontsize=13, fontweight="bold", color=INK)
bx = fig.add_axes([0.71, 0.14, 0.27, 0.58]); H = [("Full\ncache", pct(EV, "full", "hard", "16k"), GREY), ("SnapKV", pct(SQ, "SnapKV-reuse, clean 28%", "hard", "16k"), ORANGE), ("q4_0", pct(RO, "q4_0", "hard", "16k"), BLUE), ("KVzip", pct(EV, "KVzip 28%", "hard", "16k"), AQUA)]
for i, (n, v, c) in enumerate(H): bx.bar(i, v, .55, color=c); bx.text(i, v + 1.5, fmt(v), ha="center", fontsize=11.5)
bx.set_xticks(range(4)); bx.set_xticklabels([h[0] for h in H], color=INK, fontsize=12); bx.set_ylim(0, 112); bx.set_yticks([0, 25, 50, 75, 100]); ygrid(bx); bx.set_title("Hard, 16k, at 28%", loc="left", fontsize=13, fontweight="bold", color=INK)
title(fig, "Round or drop pages, at the same size?", "They tie down to 41%. At 28%, dropping pages with SnapKV beats 4-bit keys. Qwen3-1.7B, 200 answers per point.")
fig.legend(loc="upper left", bbox_to_anchor=(0.06, 0.875), ncol=3, frameon=False, fontsize=12); save(fig, "f4_round_or_evict")

# F5: second question
S = [("Full cache,\nquestion 1 left in", "full, first question left in"), ("SnapKV\n28% kept", "SnapKV-reuse, clean 28%"), ("SnapKV\n10% kept", "SnapKV-reuse, clean 10%"), ("SnapKV\n5% kept", "SnapKV-reuse, clean 5%")]
fig = plt.figure(figsize=(11, 5.6)); ax = fig.add_axes([0.07, 0.13, 0.91, 0.62])
bars(ax, [s[0] for s in S], [("The question the pages were picked for", [pct(SQ, s[1], "easy", "16k", own) for s in S]), ("The other four questions", [pct(SQ, s[1], "easy", "16k", other) for s in S])], [BLUE, ORANGE], .3)
title(fig, "When does the second question break?", "Pages are picked for one question, then all five are asked. Qwen3-1.7B, easy 16k reports.")
fig.legend(loc="upper left", bbox_to_anchor=(0.06, 0.85), ncol=2, frameon=False, fontsize=12); save(fig, "f5_second_question")

# F6: writing speed on the T4
L = [2048, 8192, 16384, 32000]; sp = {r["config"]: r["write_tps"] for r in RO if r["kind"] == "speed"}
fig = plt.figure(figsize=(11, 5.4)); ax = fig.add_axes([0.07, 0.14, 0.80, 0.63])
for c, col, m, d in (("f16", GREY, "o", 1.6), ("q4_0", AQUA, "D", 1.7), ("K8/V4", BLUE, "s", -.3), ("q8_0", ORANGE, "o", -3.6)):
    y = [sp[f"{c} @{n}"] for n in L]; ax.plot(range(4), y, color=col, lw=2.2, marker=m, ms=8, mec="white", mew=1.3, zorder=3); ax.text(3.08, y[-1] + d, f"{c}  {hu(y[-1])}", va="center", fontsize=12.5)
ax.set_xticks(range(4)); ax.set_xticklabels(["2k", "8k", "16k", "32k"], color=INK); ax.set_xlabel("Tokens already in the cache"); ax.set_ylabel("Tokens written per second"); ax.set_ylim(0, 66); ax.set_xlim(-.1, 3.05); ygrid(ax)
title(fig, "A smaller cache doesn't write faster", "Qwen3-1.7B in llama.cpp on a T4. At 32k, the rounded caches are 13% to 23% slower than f16."); save(fig, "f6_gpu_speed")

# Tables
def table(name, head, rows, widths, bold=(), fs=12.5, wrap=None):
    wrap = wrap or [99] * len(head); cells = [[textwrap.fill(str(c), w) for c, w in zip(r, wrap)] for r in [head] + rows]
    hs = [0.34 * max(c.count("\n") + 1 for c in r) + 0.24 for r in cells]; W, Ht = sum(widths), sum(hs)
    fig = plt.figure(figsize=(W + .3, Ht + .2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-.15, W + .15); ax.set_ylim(-Ht - .1, .1); ax.axis("off"); y = 0
    for i, (r, h) in enumerate(zip(cells, hs)):
        if i == 0: ax.add_patch(Rectangle((-.05, y - h), W + .1, h, color="#eaf2fc"))
        elif i - 1 in bold: ax.add_patch(Rectangle((-.05, y - h), W + .1, h, color="#f4f8fe"))
        x = 0
        for c, w in zip(r, widths): ax.text(x + .1, y - h / 2, c, va="center", fontsize=fs, fontweight="bold" if i == 0 or i - 1 in bold else "normal", linespacing=1.3); x += w
        y -= h; ax.plot([-.05, W + .05], [y, y], color="#dddddd", lw=.8)
    save(fig, name)
pp = {r["config"][5:]: r["ppl"] for r in RO if r["kind"] == "ppl" and r["config"].startswith("1.7B")}
T1 = [["Main model", "Qwen3-1.7B, FP16 weights, thinking off"], ["Small-model check", "Qwen3-0.6B"], ["GPU", "One NVIDIA T4, 16 GB (free Colab)"], ["CPU", "Two shared cores (free Colab)"],
      ["Rounding", "llama.cpp; Hugging Face for FP8 and key grouping"], ["Dropping pages", "NVIDIA kvpress"], ["Per setting and test", "40 reports × 5 questions = 200 answers"]]
table("t1_setup", ["", "What I used"], T1, [2.6, 5.9])
table("t2_perplexity", ["Cache", "Size", "Perplexity", "Change", "Right at 32k"], [[c, f"{size[c]}%", f"{pp[c]:.2f}", "–" if c == "f16" else (f"{100 * (pp[c] / pp['f16'] - 1):+.1f}%".replace("-0.0%", "0.0%").replace("-", "−")), hu(pct(RO, c, "easy", "32k")) + "%"] for c in C], [1.5, 1.2, 1.7, 1.5, 1.8], bold=(2,))
cs = {r["config"]: r for r in CP if r["kind"] == "speed"}; g = lambda c, k: hu(cs[c][k], 1)
table("t3_cpu_and_lewis", ["Machine", "Cache", "Flash Attention", "Prompt", "Reads (tok/s)", "Writes (tok/s)"],
      [["Mine (Intel Xeon)", "f16", "off", "8k", g("f16, FA off @8192", "read_tps"), g("f16, FA off @8192", "write_tps")], ["Mine (Intel Xeon)", "f16", "on", "8k", g("f16, FA on @8192", "read_tps"), g("f16, FA on @8192", "write_tps")],
       ["Mine (Intel Xeon)", "q8_0", "on", "8k", g("q8_0, FA on @8192", "read_tps"), g("q8_0, FA on @8192", "write_tps")], ["Lewis (Intel i5-6500T)", "f16", "not stated", "15k", "44", "1.7"], ["Lewis (Intel i5-6500T)", "q8_0", "on", "15k", "5.0", "2.2"]], [2.6, 1.0, 1.7, 1.0, 1.6, 1.7])
rl = {r["config"]: r for r in RO if r["kind"] == "reload"}; cr = next(r for r in CP if r["kind"] == "reload")
table("t4_reload", ["Where", "Report", "Cache file", "Read it again", "Load the saved cache"],
      [["T4 GPU, f16", "32k", hu(rl['f16']['file_gb'], 1) + ' GB', f"{rl['f16']['read_s']:.0f} s", f"{rl['f16']['load_s']:.1f} s"], ["T4 GPU, q8_0", "32k", hu(rl['q8_0']['file_gb'], 1) + ' GB', f"{rl['q8_0']['read_s']:.0f} s", f"{rl['q8_0']['load_s']:.1f} s"],
       ["CPU, f16", "16k", f"{cr['file_gb']:.1f} GB", f"{cr['read_s']:,.0f} s (23 min)", f"{cr['load_s']:.1f} s"]], [2.0, 1.0, 1.4, 2.1, 2.3], bold=(2,))
table("t5_cheat_sheet", ["You have", "Use", "What I measured"],
      [["llama.cpp", "8-bit keys, 4-bit values", "41% of the size, same scores as f16"], ["Ollama", "q8_0", "53% of the size, same scores as f16 (measured in llama.cpp)"], ["A model under about 1B", "q8_0, never q4_0", "0.6B: 67% right with q8_0, 2% with q4_0"],
       ["A 4-bit model file", "q8_0 for the cache", "98% right, same as an f16 cache"], ["No room for 41%", "Drop pages before you use 4-bit keys", "At 28%: 99.5% right vs 89%"], ["A long document on a CPU", "Save the cache", "2.5 s to load instead of 23 min to read"]], [2.6, 3.1, 4.0], wrap=[26, 32, 40])
# E1
fig = plt.figure(figsize=(9.6, 1.5)); fig.text(.5, .5, r"$\frac{\mathrm{key\ bytes}+\mathrm{value\ bytes}}{2+2}=\frac{1.0625+0.5625}{4}\approx 41\%$", fontsize=25, ha="center", va="center", math_fontfamily="cm"); save(fig, "e1_cache_size")
print({c: pct(RO, c, "easy", "16k") for c in ("0.6B f16", "0.6B q8_0", "0.6B q4_0", "q4_0", "q4_0, no rotation", "Q4_K_M model, f16 cache", "Q4_K_M model, q8_0 cache")}, H, rnd, snap, zipv)
