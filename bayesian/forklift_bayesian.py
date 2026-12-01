"""
RoboMind - Autonomous Forklift
Bayesian network for fault / risk diagnosis.

Nodes (9):
  Root causes : WetFloor, PersonNearby, LowVisibility, SensorFault, LoadHeavy, BatteryLow
  Middle node : LongBraking     (WetFloor, LoadHeavy)
  Risk nodes  : CollisionRisk   (PersonNearby, LongBraking, SensorFault, LowVisibility)
                MissionFailure  (BatteryLow, SensorFault)

What this file does:
  1. builds the network and answers queries with exact inference (variable elimination)
  2. answers the same query with sampling and shows how the error drops with more samples
  3. learns the CPTs again from a small data set and compares with the true numbers
  4. shows two d-separation examples

Where the numbers come from:
  The probabilities are EXPERT ASSUMPTIONS written by the author. They were not
  measured on a real forklift. They are only good enough to test the pipeline.
  The CollisionRisk table is built by adding up small risks (see collision_p).
  The learning data in step 3 is SYNTHETIC (made by sampling the network itself).

Run:  pip install pgmpy
      python forklift_bayesian.py
"""
import itertools

import networkx as nx
import numpy as np
import pandas as pd

try:  # newer pgmpy
    from pgmpy.models import DiscreteBayesianNetwork as BayesNet
except ImportError:  # older pgmpy
    from pgmpy.models import BayesianNetwork as BayesNet
try:  # pgmpy >= 1.0 uses new names; the old ones are deprecated
    from pgmpy.parameter_estimator import DiscreteMLE as MaximumLikelihoodEstimator
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator as BayesianEstimator
except ImportError:  # older pgmpy
    from pgmpy.estimators import BayesianEstimator, MaximumLikelihoodEstimator
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

SEED = 42                      # every random thing below starts from this seed
STATES = ["No", "Yes"]         # index 0 = No, index 1 = Yes


# ---------------------------------------------------------------- structure
# Each arrow means "this directly changes that".
# Wet floor and a heavy load make braking longer. Longer braking, a person nearby,
# a faulty sensor and low visibility all raise the collision risk.
# A low battery or a faulty sensor can make the mission fail.
EDGES = [
    ("WetFloor", "LongBraking"),
    ("LoadHeavy", "LongBraking"),
    ("PersonNearby", "CollisionRisk"),
    ("LongBraking", "CollisionRisk"),
    ("SensorFault", "CollisionRisk"),
    ("LowVisibility", "CollisionRisk"),
    ("BatteryLow", "MissionFailure"),
    ("SensorFault", "MissionFailure"),
]
model = BayesNet(EDGES)


# ---------------------------------------------------------------- helpers
def root_cpd(name, p_yes):
    """CPD for a node with no parents."""
    return TabularCPD(name, 2, [[1 - p_yes], [p_yes]],
                      state_names={name: STATES})


def child_cpd(name, parents, p_yes_fn):
    """CPD for a node with yes/no parents. p_yes_fn gets a tuple of 0/1 values."""
    combos = list(itertools.product([0, 1], repeat=len(parents)))
    p_yes = [p_yes_fn(c) for c in combos]
    values = [[1 - p for p in p_yes], p_yes]
    state_names = {name: STATES}
    for p in parents:
        state_names[p] = STATES
    return TabularCPD(name, 2, values, evidence=parents,
                      evidence_card=[2] * len(parents),
                      state_names=state_names)


# ---------------------------------------------------------------- CPDs (expert assumptions)
cpd_wet = root_cpd("WetFloor", 0.20)
cpd_person = root_cpd("PersonNearby", 0.25)
cpd_vis = root_cpd("LowVisibility", 0.15)
cpd_sensor = root_cpd("SensorFault", 0.05)
cpd_heavy = root_cpd("LoadHeavy", 0.40)
cpd_battery = root_cpd("BatteryLow", 0.10)

# LongBraking given WetFloor, LoadHeavy. Wet floor matters a bit more than the load.
braking_table = {(0, 0): 0.05, (0, 1): 0.40, (1, 0): 0.50, (1, 1): 0.90}
cpd_braking = child_cpd("LongBraking", ["WetFloor", "LoadHeavy"],
                        lambda c: braking_table[c])


def collision_p(c):
    """Collision risk: start from a small base risk and add the effect of each cause."""
    person, braking, sensor, vis = c
    p = 0.01
    p += 0.35 * person
    p += 0.25 * braking
    p += 0.20 * sensor
    p += 0.10 * vis
    if person and braking:         # a person nearby AND a long braking distance is the worst case
        p += 0.15
    return min(p, 0.99)


cpd_collision = child_cpd(
    "CollisionRisk",
    ["PersonNearby", "LongBraking", "SensorFault", "LowVisibility"],
    collision_p)

# MissionFailure given BatteryLow, SensorFault
mission_table = {(0, 0): 0.02, (0, 1): 0.45, (1, 0): 0.60, (1, 1): 0.95}
cpd_mission = child_cpd("MissionFailure", ["BatteryLow", "SensorFault"],
                        lambda c: mission_table[c])

model.add_cpds(cpd_wet, cpd_person, cpd_vis, cpd_sensor, cpd_heavy,
               cpd_battery, cpd_braking, cpd_collision, cpd_mission)
assert model.check_model(), "Model is not valid"

infer = VariableElimination(model)


# ---------------------------------------------------------------- exact inference
def p_yes(variable, evidence=None):
    """P(variable = Yes | evidence) by variable elimination."""
    result = infer.query([variable], evidence=evidence or {}, show_progress=False)
    return float(result.get_value(**{variable: "Yes"}))


def decide(evidence):
    """Turn the two risk probabilities into an action name.
    Missing evidence is simply left out of the dict, and the network then uses
    the prior probability for it."""
    collision = p_yes("CollisionRisk", evidence)
    mission = p_yes("MissionFailure", evidence)
    if collision >= 0.60:
        action = "Stop"
    elif collision >= 0.35:
        action = "SlowDown"
    elif mission >= 0.50:
        action = "Recharge"
    else:
        action = "Continue"
    return collision, mission, action


# ---------------------------------------------------------------- sampling (approximate inference)
def forward_sample(net, n, rng):
    """Draw n complete samples. Parents are always sampled before their children.
    Returns a dict: node name -> numpy array of 0/1 values."""
    samples = {}
    for node in nx.topological_sort(net):
        cpd = net.get_cpds(node)
        parents = cpd.variables[1:]            # cpd.variables = [node, parent1, parent2, ...]
        table_yes = cpd.values[1]              # P(node=Yes | parents)
        if parents:
            p = table_yes[tuple(samples[par] for par in parents)]
        else:
            p = np.full(n, float(table_yes))
        samples[node] = (rng.random(n) < p).astype(int)
    return samples


def sampling_estimate(query, evidence, n, seed):
    """Rejection sampling: draw n samples, keep only the ones that match the
    evidence, and count how often query=Yes. Returns None if nothing matched."""
    rng = np.random.default_rng(seed)
    s = forward_sample(model, n, rng)
    keep = np.ones(n, dtype=bool)
    for var, state in evidence.items():
        keep &= (s[var] == (1 if state == "Yes" else 0))
    if keep.sum() == 0:
        return None
    return float(s[query][keep].mean())


def compare_exact_and_sampling():
    query = "CollisionRisk"
    evidence = {"PersonNearby": "Yes", "WetFloor": "Yes"}
    exact = p_yes(query, evidence)
    print(f"Query: P({query}=Yes | PersonNearby=Yes, WetFloor=Yes)")
    print(f"Exact (variable elimination) = {exact:.4f}\n")
    print(f"{'samples':>8s} {'one run':>9s} {'mean error (20 runs)':>22s}")
    for n in [100, 500, 2000, 10000, 50000]:
        one = sampling_estimate(query, evidence, n, seed=SEED)
        errors = []
        for run in range(20):                  # repeat with 20 different seeds, then average
            est = sampling_estimate(query, evidence, n, seed=SEED + run)
            if est is not None:
                errors.append(abs(est - exact))
        one_txt = "no match" if one is None else f"{one:.4f}"
        print(f"{n:8d} {one_txt:>9s} {np.mean(errors):22.4f}")
    print("\nThe error gets smaller as n grows (roughly 1/sqrt(n)). With few samples,")
    print("only a few of them match the evidence, so the estimate is noisy.")


# ---------------------------------------------------------------- learning parameters from data
def make_dataset(n, seed):
    """SYNTHETIC data: sampled from our own network, so we know the true answer."""
    s = forward_sample(model, n, np.random.default_rng(seed))
    return pd.DataFrame({k: np.where(v == 1, "Yes", "No") for k, v in s.items()})


def _learned_value(Estimator, model, data, state_names, node, ev, **kw):
    """One CPT entry learned from data.
    pgmpy >= 1.0 uses a sklearn-style estimator (fit, then parameters_);
    older pgmpy used estimate_cpd() on a (model, data) estimator.
    Both give the same number; this tries the new way first."""
    try:
        est = Estimator(state_names=state_names, **kw)
        est.fit(model, data)
        cpd = [c for c in est.parameters_ if c.variable == node][0]
    except TypeError:  # older pgmpy
        est = Estimator(model, data, state_names=state_names)
        cpd = est.estimate_cpd(node, **kw)
    return float(cpd.get_value(**{node: "Yes"}, **ev))


def learn_and_compare():
    state_names = {node: STATES for node in model.nodes()}
    checks = [
        # (node, evidence for the CPT entry, true value from our network)
        ("LongBraking", {"WetFloor": "Yes", "LoadHeavy": "Yes"}, braking_table[(1, 1)]),
        ("MissionFailure", {"BatteryLow": "Yes", "SensorFault": "Yes"}, mission_table[(1, 1)]),
    ]
    print("Parameters learned from SYNTHETIC data (seed fixed). Structure is not learned.")
    print("Note: SensorFault=Yes is rare (5%), so a small data set may never contain it.\n")
    for node, ev, true_p in checks:
        label = ", ".join(f"{k}=Yes" for k in ev)
        print(f"P({node}=Yes | {label})   true = {true_p:.2f}")
        print(f"  {'rows':>6s} {'max. likelihood':>16s} {'Bayesian (prior)':>17s}")
        for rows in [20, 100, 1000, 10000]:
            data = make_dataset(rows, seed=SEED + 1)
            learner = BayesNet(EDGES)
            # max. likelihood = plain counting. Fails (nan) if a combination never appears.
            try:
                v_mle = _learned_value(MaximumLikelihoodEstimator, learner, data,
                                       state_names, node, ev)
            except Exception:
                v_mle = float("nan")
            # Bayesian estimator = counting + a small prior, so unseen cases get a sensible value
            v_bay = _learned_value(BayesianEstimator, learner, data, state_names, node, ev,
                                   prior_type="BDeu", equivalent_sample_size=10)
            print(f"  {rows:6d} {v_mle:16.3f} {v_bay:17.3f}")
        print()
    print("Small data gives unstable numbers (and nan when a case never appears).")
    print("The prior keeps the Bayesian estimate sensible, but with 20 rows it still can be far off.")


# ---------------------------------------------------------------- d-separation
def d_connected(a, b, given=()):
    """True if there is an active path between a and b when 'given' is observed."""
    trail = model.active_trail_nodes(a, observed=list(given))
    return b in trail[a]


def show_d_separation():
    print("Example 1: WetFloor and PersonNearby")
    print("  no evidence                 -> connected?", d_connected("WetFloor", "PersonNearby"))
    print("  given CollisionRisk         -> connected?",
          d_connected("WetFloor", "PersonNearby", ["CollisionRisk"]))
    print("  CollisionRisk is a collider (both arrows point into it). It blocks the path")
    print("  until we observe it. Then a person nearby 'explains away' a wet floor.\n")
    print("Example 2: BatteryLow and CollisionRisk")
    print("  no evidence                 -> connected?", d_connected("BatteryLow", "CollisionRisk"))
    print("  given MissionFailure        -> connected?",
          d_connected("BatteryLow", "CollisionRisk", ["MissionFailure"]))
    print("  Path: BatteryLow -> MissionFailure <- SensorFault -> CollisionRisk.")
    print("  MissionFailure is a collider, so the path is blocked until it is observed.")


SCENARIOS = {
    "S1 Normal operation": {},
    "S2 Person nearby": {"PersonNearby": "Yes"},
    "S3 Wet floor + heavy load": {"WetFloor": "Yes", "LoadHeavy": "Yes"},
    "S4 Person nearby + wet floor + heavy load":
        {"PersonNearby": "Yes", "WetFloor": "Yes", "LoadHeavy": "Yes"},
    "S5 Low battery": {"BatteryLow": "Yes"},
    "S6 Sensor fault": {"SensorFault": "Yes"},
}

if __name__ == "__main__":
    print("Nodes :", sorted(model.nodes()))
    print("Edges :", sorted(model.edges()))

    print("\n--- Prior probabilities (no evidence) ---")
    for v in ["LongBraking", "CollisionRisk", "MissionFailure"]:
        print(f"P({v}=Yes) = {p_yes(v):.3f}")

    print("\n--- Scenarios (evidence -> risk -> action) ---")
    for name, ev in SCENARIOS.items():
        c, m, a = decide(ev)
        print(f"{name:45s} P(Collision)={c:.2f}  P(MissionFail)={m:.2f}  -> {a}")

    print("\n--- Diagnostic (backward) reasoning ---")
    print("Given CollisionRisk=Yes, probability of causes:")
    for cause in ["PersonNearby", "LongBraking", "SensorFault", "LowVisibility"]:
        print(f"  P({cause}=Yes | CollisionRisk=Yes) = "
              f"{p_yes(cause, {'CollisionRisk': 'Yes'}):.3f}")

    print("\n--- Explaining away ---")
    print("P(SensorFault=Yes | MissionFailure=Yes)                  = "
          f"{p_yes('SensorFault', {'MissionFailure': 'Yes'}):.3f}")
    print("P(SensorFault=Yes | MissionFailure=Yes, BatteryLow=Yes)  = "
          f"{p_yes('SensorFault', {'MissionFailure': 'Yes', 'BatteryLow': 'Yes'}):.3f}")

    print("\n--- Exact inference vs sampling ---")
    compare_exact_and_sampling()

    print("\n--- Learning the CPTs from a small data set ---")
    learn_and_compare()

    print("\n--- d-separation ---")
    show_d_separation()

    print("\n--- CPT: CollisionRisk ---")
    print(cpd_collision)
