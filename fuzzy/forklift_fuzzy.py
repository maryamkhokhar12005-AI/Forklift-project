"""
RoboMind - Autonomous Forklift
Fuzzy controller that picks a safe speed.

Inputs (3):
  obstacle_distance : 0-10 m        (near, medium, far)
  load_weight       : 0-2000 kg     (light, medium, heavy)   <- LoadWeightSensor
  floor_wetness     : 0-100 %       (dry, damp, wet)         <- WetFloor
Output:
  speed             : 0-100 % of max speed (stop, slow, medium, fast)

12 rules, Mamdani inference, centroid defuzzification.
There is also a plain crisp (if/else) controller, so we can compare the two.

Run:  pip install scikit-fuzzy numpy matplotlib
      python forklift_fuzzy.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")               # save plots to a file, no window needed
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ---------------------------------------------------------------- variables
distance = ctrl.Antecedent(np.arange(0, 10.01, 0.1), "obstacle_distance")
load = ctrl.Antecedent(np.arange(0, 2000.1, 10), "load_weight")
wetness = ctrl.Antecedent(np.arange(0, 100.1, 1), "floor_wetness")
speed = ctrl.Consequent(np.arange(0, 100.1, 1), "speed")

# ---------------------------------------------------------------- membership functions
# Why triangles: they are simple, easy to explain to a supervisor, and cheap to compute.
# Why these numbers (these are our own assumptions, not measured values):
#   distance: under 3 m is "near" because a loaded forklift needs a few metres to stop.
#             Neighbouring sets overlap by about 1-2 m so the speed changes smoothly.
#   load:     "heavy" starts at 1200 kg, which is 60% of the 2000 kg maximum.
#   wetness:  "wet" starts at 60% (the same limit the Bayesian layer uses for WetFloor).
#   speed:    four levels so the output can be mapped to stop / slow / continue.
distance["near"] = fuzz.trimf(distance.universe, [0, 0, 3])
distance["medium"] = fuzz.trimf(distance.universe, [2, 5, 8])
distance["far"] = fuzz.trimf(distance.universe, [6, 10, 10])

load["light"] = fuzz.trimf(load.universe, [0, 0, 800])
load["medium"] = fuzz.trimf(load.universe, [500, 1000, 1500])
load["heavy"] = fuzz.trimf(load.universe, [1200, 2000, 2000])

wetness["dry"] = fuzz.trimf(wetness.universe, [0, 0, 30])
wetness["damp"] = fuzz.trimf(wetness.universe, [20, 50, 80])
wetness["wet"] = fuzz.trimf(wetness.universe, [60, 100, 100])

speed["stop"] = fuzz.trimf(speed.universe, [0, 0, 15])
speed["slow"] = fuzz.trimf(speed.universe, [10, 30, 50])
speed["medium"] = fuzz.trimf(speed.universe, [40, 60, 80])
speed["fast"] = fuzz.trimf(speed.universe, [70, 100, 100])

# ---------------------------------------------------------------- 12 rules
d, l, w, s = distance, load, wetness, speed
rules = [
    ctrl.Rule(d["near"], s["stop"]),                                         # R1
    ctrl.Rule(d["medium"] & l["heavy"] & ~w["wet"], s["slow"]),              # R2
    ctrl.Rule(d["medium"] & w["dry"] & ~l["heavy"], s["medium"]),            # R3
    ctrl.Rule(d["medium"] & w["damp"] & ~l["heavy"], s["medium"]),           # R4
    ctrl.Rule(d["medium"] & w["wet"] & ~l["heavy"], s["slow"]),              # R5
    ctrl.Rule(d["medium"] & l["heavy"] & w["wet"], s["stop"]),               # R6
    ctrl.Rule(d["far"] & l["light"] & w["dry"], s["fast"]),                  # R7
    ctrl.Rule(d["far"] & l["medium"] & w["dry"], s["fast"]),                 # R8
    ctrl.Rule(d["far"] & w["damp"] & ~l["heavy"], s["medium"]),              # R9
    ctrl.Rule(d["far"] & l["heavy"] & ~w["wet"], s["medium"]),               # R10
    ctrl.Rule(d["far"] & w["wet"] & ~l["heavy"], s["slow"]),                 # R11
    ctrl.Rule(d["far"] & l["heavy"] & w["wet"], s["slow"]),                  # R12
]

# The same 12 rules written as plain functions. They are only used to find out
# which rules were active for an input, so we can name them in the explanation.
# (dd, ll, ww are dicts of membership degrees; "not x" is 1 - x; "and" is min.)
RULE_STRENGTH = [
    ("R1 near -> stop",                        lambda dd, ll, ww: dd["near"]),
    ("R2 medium + heavy + not wet -> slow",    lambda dd, ll, ww: min(dd["medium"], ll["heavy"], 1 - ww["wet"])),
    ("R3 medium + dry + not heavy -> medium",  lambda dd, ll, ww: min(dd["medium"], ww["dry"], 1 - ll["heavy"])),
    ("R4 medium + damp + not heavy -> medium", lambda dd, ll, ww: min(dd["medium"], ww["damp"], 1 - ll["heavy"])),
    ("R5 medium + wet + not heavy -> slow",    lambda dd, ll, ww: min(dd["medium"], ww["wet"], 1 - ll["heavy"])),
    ("R6 medium + heavy + wet -> stop",        lambda dd, ll, ww: min(dd["medium"], ll["heavy"], ww["wet"])),
    ("R7 far + light + dry -> fast",           lambda dd, ll, ww: min(dd["far"], ll["light"], ww["dry"])),
    ("R8 far + medium load + dry -> fast",     lambda dd, ll, ww: min(dd["far"], ll["medium"], ww["dry"])),
    ("R9 far + damp + not heavy -> medium",    lambda dd, ll, ww: min(dd["far"], ww["damp"], 1 - ll["heavy"])),
    ("R10 far + heavy + not wet -> medium",    lambda dd, ll, ww: min(dd["far"], ll["heavy"], 1 - ww["wet"])),
    ("R11 far + wet + not heavy -> slow",      lambda dd, ll, ww: min(dd["far"], ww["wet"], 1 - ll["heavy"])),
    ("R12 far + heavy + wet -> slow",          lambda dd, ll, ww: min(dd["far"], ll["heavy"], ww["wet"])),
]

system = ctrl.ControlSystem(rules)


def compute_speed(dist_m, load_kg, wet_pct):
    """Return recommended speed (% of max) for the given inputs."""
    sim = ctrl.ControlSystemSimulation(system)
    sim.input["obstacle_distance"] = dist_m
    sim.input["load_weight"] = load_kg
    sim.input["floor_wetness"] = wet_pct
    sim.compute()
    return float(sim.output["speed"])


def speed_to_action(value):
    """Map fuzzy speed to the ontology's RecoveryAction names."""
    if value < 15:
        return "Stop"
    if value < 45:
        return "SlowDown"
    return "Continue"


# ---------------------------------------------------------------- explanation helpers
def _degrees(var, value):
    return {t: float(fuzz.interp_membership(var.universe, var[t].mf, value)) for t in var.terms}


def active_rules(dist_m, load_kg, wet_pct, top=3):
    """The rules that fired the most for this input: [(rule name, strength), ...]."""
    dd, ll, ww = _degrees(distance, dist_m), _degrees(load, load_kg), _degrees(wetness, wet_pct)
    found = [(name, round(fn(dd, ll, ww), 2)) for name, fn in RULE_STRENGTH]
    found = [f for f in found if f[1] > 0]
    found.sort(key=lambda f: -f[1])
    return found[:top]


# ---------------------------------------------------------------- crisp controller (for comparison)
def crisp_speed(dist_m, load_kg, wet_pct):
    """Plain if/else rule with hard thresholds. Same idea as the fuzzy rules,
    but the output jumps when an input crosses a threshold."""
    if dist_m < 2.0:
        return 0.0                       # too close: stop
    if dist_m < 6.0 or load_kg >= 1200 or wet_pct >= 60:
        return 30.0                      # something is risky: slow
    return 90.0                          # all clear: fast


# ---------------------------------------------------------------- test inputs
SCENARIOS = [
    # (name, distance m, load kg, wetness %)
    ("F1 Clear aisle, light load, dry floor", 9, 200, 5),
    ("F2 Clear aisle, medium load, dry floor", 9, 1000, 5),
    ("F3 Obstacle very close", 1, 500, 10),
    ("F4 Medium distance, heavy load, dry", 5, 1800, 10),
    ("F5 Medium distance, heavy load, wet floor", 5, 1800, 95),
    ("F6 Far, heavy load, wet floor", 9, 1800, 95),
    ("F7 Medium distance, light load, damp floor", 5, 300, 50),
    ("F8 Far, light load, wet floor", 9, 300, 90),
    # two inputs just on each side of the crisp limit (6 m)
    ("F9  Just inside the 6 m limit", 5.9, 200, 5),
    ("F10 Just outside the 6 m limit", 6.1, 200, 5),
]


def save_membership_plots(path=None):
    if path is None:
        docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
        os.makedirs(docs, exist_ok=True)
        path = os.path.join(docs, "fuzzy_membership.png")
    fig, axes = plt.subplots(4, 1, figsize=(8, 12))
    for ax, var in zip(axes, [distance, load, wetness, speed]):
        for term in var.terms:
            ax.plot(var.universe, var[term].mf, label=term, linewidth=2)
        ax.set_title(var.label)
        ax.legend()
        ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(f"Rules: {len(rules)}\n")
    print(f"{'Scenario':45s} {'dist':>5s} {'load':>6s} {'wet':>4s} {'fuzzy%':>7s} {'crisp%':>7s} {'diff':>6s}  fuzzy action / crisp action")
    for name, dist_m, load_kg, wet_pct in SCENARIOS:
        f = compute_speed(dist_m, load_kg, wet_pct)
        c = crisp_speed(dist_m, load_kg, wet_pct)
        print(f"{name:45s} {dist_m:5.1f} {load_kg:6.0f} {wet_pct:4.0f} {f:7.1f} {c:7.1f} {f - c:6.1f}  "
              f"{speed_to_action(f)} / {speed_to_action(c)}")
    print("\nHow to read this: look at F9 and F10. The inputs are almost the same, so the")
    print("fuzzy speed changes only a little, but the crisp speed jumps from 30 to 90.")
    print("Look at F4, F5 and F7 too: the fuzzy controller blends the rules, so it gives")
    print("in-between speeds, while the crisp rule only has three fixed levels (0, 30, 90).")
    out = save_membership_plots()
    print(f"\nSaved membership function plots to {out}")
