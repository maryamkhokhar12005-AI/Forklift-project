"""RoboMind PBL — result figures (my own code; data = project results from the audit).
Generates line + bar graphs and diagrams for the FYP/SRS-style report.
All numbers below come from the audited project files (bayesian/forklift_bayesian.py,
fuzzy/forklift_fuzzy.py, simulator/sim_results.txt, forklift_integration.py).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#CCCCCC",
    "grid.linewidth": 0.6,
    "figure.dpi": 200,
    "savefig.dpi": 200,
})
BLUE = "#1F4E79"
LIGHT_BLUE = "#5B9BD5"
GREY = "#7F7F7F"
ORANGE = "#ED7D31"

# ---------------------------------------------------------------- Figure 1
# Line graph: sampling error vs sample size (rejection sampling, 20 runs)
n = np.array([100, 500, 2000, 10000, 50000])
err = np.array([0.1402, 0.0641, 0.0434, 0.0183, 0.0082])
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(n, err, marker="o", color=BLUE, linewidth=2, label="Mean absolute error (20 runs)")
ax.plot(n, 1 / np.sqrt(n), linestyle="--", color=ORANGE, linewidth=1.6,
        label="Reference: 1 / sqrt(n)")
for xi, yi in zip(n, err):
    ax.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("Number of samples, n (log scale)")
ax.set_ylabel("Mean absolute error (probability units)")
ax.set_title("Sampling error vs. sample size\nP(CollisionRisk = Yes | PersonNearby = Yes, WetFloor = Yes), exact = 0.649")
ax.set_xticks(n)
ax.set_xticklabels(["100", "500", "2,000", "10,000", "50,000"])
ax.legend(frameon=True, loc="upper right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_sampling_error.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Grouped bar: fuzzy vs crisp speed on the same six test inputs
labels = ["F1\nclear, light, dry", "F3\nobstacle 1.0 m",
          "F5\nheavy, wet", "F7\nlight, damp",
          "F9\n5.9 m (inside limit)", "F10\n6.1 m (outside limit)"]
fuzzy = np.array([89.5, 5.4, 19.1, 60.0, 60.0, 60.9])
crisp = np.array([90.0, 0.0, 30.0, 30.0, 30.0, 90.0])
x = np.arange(len(labels))
w = 0.38
fig, ax = plt.subplots(figsize=(7.6, 4.4))
b1 = ax.bar(x - w / 2, fuzzy, w, color=BLUE, label="Fuzzy controller speed (%)")
b2 = ax.bar(x + w / 2, crisp, w, color=ORANGE, label="Crisp threshold rule speed (%)")
ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=9)
ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Speed (% of maximum)")
ax.set_title("Fuzzy vs. crisp speed on the same six test inputs")
ax.set_ylim(0, 105)
ax.legend(frameon=True, loc="upper right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_fuzzy_vs_crisp.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
# Bar: Bayesian situation probabilities with decision thresholds
situations = ["Normal\noperation", "Person\nnearby", "Wet floor +\nheavy load",
              "Person + wet\nfloor + heavy", "Low battery\n(P mission failure)",
              "Sensor\nfault"]
probs = [0.20, 0.50, 0.38, 0.74, 0.62, 0.39]
votes = ["Continue", "Slow down", "Slow down", "Stop", "Recharge", "Slow down*"]
colors = [LIGHT_BLUE if v in ("Continue", "Slow down") else
          ORANGE if v == "Recharge" else "#C00000" for v in votes]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
bars = ax.bar(situations, probs, color=colors, edgecolor="black", linewidth=0.6)
ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=10)
ax.axhline(0.35, color=GREY, linestyle="--", linewidth=1.2)
ax.axhline(0.60, color="#C00000", linestyle="--", linewidth=1.2)
ax.text(-0.45, 0.365, "Slow-down threshold 0.35", ha="left", fontsize=9, color=GREY)
ax.text(-0.45, 0.615, "Stop threshold 0.60", ha="left", fontsize=9, color="#C00000")
ax.set_ylabel("Probability")
ax.set_title("Bayesian network: risk probability and the vote it produces\n"
             "(first five bars are P(Collision); the low-battery bar is P(MissionFailure))")
ax.set_ylim(0, 0.90)
for bar, v in zip(bars, votes):
    ax.text(bar.get_x() + bar.get_width() / 2, 0.03, v, ha="center",
            fontsize=9, color="white", fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_bn_situations.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4
# Grouped bars: parameter learning (MLE vs Bayesian) at four data sizes
rows = ["20", "100", "1,000", "10,000"]
mle1 = [1.000, 0.800, 0.889, 0.897]
bay1 = [0.643, 0.700, 0.877, 0.896]
mle2 = [0.500, 1.000, 0.857, 0.981]
bay2 = [0.500, 0.643, 0.763, 0.959]
x = np.arange(len(rows))
w = 0.38
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 4.2))
for ax, mle, bay, true, title in [
        (a1, mle1, bay1, 0.90, "P(LongBraking = Yes |\nWetFloor = Yes, LoadHeavy = Yes)"),
        (a2, mle2, bay2, 0.95, "P(MissionFailure = Yes |\nBatteryLow = Yes, SensorFault = Yes)")]:
    b1 = ax.bar(x - w / 2, mle, w, color=BLUE, label="Maximum likelihood")
    b2 = ax.bar(x + w / 2, bay, w, color=LIGHT_BLUE, label="Bayesian (BDeu prior)")
    ax.bar_label(b1, fmt="%.3f", padding=1, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=1, fontsize=8)
    ax.axhline(true, color="#C00000", linestyle="--", linewidth=1.2,
               label=f"True value {true:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(rows)
    ax.set_xlabel("Synthetic data rows")
    ax.set_ylabel("Estimated probability")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Parameter learning from small synthetic data (seed 42)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(f"{OUT}/fig4_learning.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 5
# Fuzzy membership functions (triangular sets, breakpoints from the code)
def tri(x, a, b, c):
    return np.maximum(np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9)), 0)

fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6))
panels = [
    ("Obstacle distance (m)", np.linspace(0, 10, 400),
     [("Near", [0, 0, 3], BLUE), ("Medium", [2, 5, 8], LIGHT_BLUE), ("Far", [6, 10, 10], ORANGE)]),
    ("Load weight (kg)", np.linspace(0, 2000, 400),
     [("Light", [0, 0, 800], BLUE), ("Medium", [500, 1000, 1500], LIGHT_BLUE),
      ("Heavy", [1200, 2000, 2000], ORANGE)]),
    ("Floor wetness (%)", np.linspace(0, 100, 400),
     [("Dry", [0, 0, 30], BLUE), ("Damp", [20, 50, 80], LIGHT_BLUE),
      ("Wet", [60, 100, 100], ORANGE)]),
    ("Speed output (%)", np.linspace(0, 100, 400),
     [("Stop", [0, 0, 15], "#C00000"), ("Slow", [10, 30, 50], ORANGE),
      ("Medium", [40, 60, 80], LIGHT_BLUE), ("Fast", [70, 100, 100], BLUE)]),
]
for ax, (xlabel, xs, sets) in zip(axes.flat, panels):
    for name, (a, b, c), col in sets:
        ax.plot(xs, tri(xs, a, b, c), color=col, linewidth=1.8, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Membership")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(fontsize=8, loc="upper right")
fig.suptitle("Fuzzy membership functions (triangular sets)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(f"{OUT}/fig5_fuzzy_membership.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 6
# Bayesian network structure (DAG)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
pos = {"WetFloor": (1, 5), "LoadHeavy": (3, 5), "PersonNearby": (5, 5),
       "SensorFault": (7, 5), "LowVisibility": (9, 5), "BatteryLow": (1, 1),
       "LongBraking": (2, 3), "CollisionRisk": (6, 3), "MissionFailure": (4, 1)}
edges = [("WetFloor", "LongBraking"), ("LoadHeavy", "LongBraking"),
         ("LongBraking", "CollisionRisk"), ("PersonNearby", "CollisionRisk"),
         ("SensorFault", "CollisionRisk"), ("LowVisibility", "CollisionRisk"),
         ("BatteryLow", "MissionFailure"), ("SensorFault", "MissionFailure")]
for a, b in edges:
    x1, y1 = pos[a]
    x2, y2 = pos[b]
    ax.annotate("", xy=(x2, y2 + 0.45), xytext=(x1, y1 - 0.45),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.4,
                                shrinkA=2, shrinkB=2))
for name, (x, y) in pos.items():
    col = "#FCE4D6" if name in ("CollisionRisk", "MissionFailure") else "#DDEBF7"
    ax.text(x, y, name, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", fc=col, ec="black", lw=0.9))
ax.set_title("Bayesian network structure (9 nodes, 8 edges)", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/fig6_bn_structure.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 7
# System architecture / pipeline diagram
fig, ax = plt.subplots(figsize=(8.2, 4.9))
ax.set_xlim(0, 10)
ax.set_ylim(0.2, 7)
ax.axis("off")
boxes = [
    (5.0, 6.3, "Simulated sensors\n(distance, camera, battery, load)", "#DDEBF7"),
    (1.6, 4.6, "Ontology (OWL)\n+ Knowledge graph\n(SPARQL)", "#E2EFDA"),
    (4.0, 4.6, "Prolog rules\n+ non-monotonic\nexceptions", "#E2EFDA"),
    (6.4, 4.6, "Bayesian network\nP(collision),\nP(mission failure)", "#FFF2CC"),
    (8.8, 4.6, "Fuzzy controller\nsafe speed", "#FFF2CC"),
    (5.0, 2.7, "Fusion: most urgent vote wins  •  speed = min(fuzzy speed, action cap)", "#FCE4D6"),
    (2.6, 1.2, "PDDL planner\n(mission plan / NO-PLAN)", "#E2EFDA"),
    (7.4, 1.2, "Explanation\n(rule, probability\nor fuzzy rule named)", "#FCE4D6"),
]
for x, y, text, col in boxes:
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.45", fc=col, ec="black", lw=0.9))
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.4))
arrow(5.0, 5.75, 1.6, 5.15)
arrow(5.0, 5.75, 4.0, 5.15)
arrow(5.0, 5.75, 6.4, 5.15)
arrow(5.0, 5.75, 8.8, 5.15)
arrow(1.6, 3.95, 5.0, 3.25)
arrow(4.0, 3.95, 5.0, 3.25)
arrow(6.4, 3.95, 5.0, 3.25)
arrow(8.8, 3.95, 5.0, 3.25)
arrow(4.2, 2.15, 2.6, 1.75)
arrow(5.8, 2.15, 7.4, 1.75)
ax.set_title("RoboMind system architecture: six layers, one decision, one explanation",
             fontsize=12, pad=10)
fig.tight_layout()
fig.subplots_adjust(top=0.90, bottom=0.02)
fig.savefig(f"{OUT}/fig7_architecture.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 8
# Bar: the 14 scenarios by final decision
decisions = ["Stop", "Slow down", "Recharge", "Continue", "Reroute"]
counts = [5, 4, 3, 1, 1]
scen = ["S3, S7, S9,\nS12, S13", "S4, S6, S8, S11", "S2, S10, S14", "S1", "S5"]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
bars = ax.bar(decisions, counts, color=["#C00000", ORANGE, LIGHT_BLUE, BLUE, GREY],
              edgecolor="black", linewidth=0.6)
ax.bar_label(bars, fmt="%d", padding=2, fontsize=11)
ax.set_ylabel("Number of scenarios")
ax.set_title("The 14 evaluation scenarios by final decision (14/14 matched expected answers)")
ax.set_ylim(0, 6)
for bar, s in zip(bars, scen):
    ax.text(bar.get_x() + bar.get_width() / 2, 0.25, s, ha="center",
            fontsize=8.5, color="white")
fig.tight_layout()
fig.savefig(f"{OUT}/fig8_scenarios.png")
plt.close(fig)

print("figures written:")
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        print(" -", f, os.path.getsize(os.path.join(OUT, f)), "bytes")
