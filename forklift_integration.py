"""
RoboMind - Autonomous Forklift
Runs all layers together on the test scenarios.

Run:   python forklift_integration.py            (short output)
       python forklift_integration.py --trace    (also prints the step by step trace)
Needs: pip install -r requirements.txt, and SWI-Prolog (swipl) in the PATH.

This is a simulation only. The system gives ADVICE to a human supervisor.
"""
import os
import re
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from typing import Optional

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def find(*candidates):
    """Return the first path that exists (works for the folder layout and for a flat layout)."""
    for c in candidates:
        p = os.path.join(HERE, *c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these exist: {candidates}")


# the bayesian and fuzzy files live in their own folders
for sub in ("bayesian", "fuzzy", ""):
    sys.path.insert(0, os.path.join(HERE, sub))

import rdflib
import forklift_bayesian as bayes        # Bayesian network
import forklift_fuzzy as fuzzy           # fuzzy controller

SWIPL = os.environ.get("SWIPL", "swipl")
PL_FILE = find(("prolog", "forklift_nonmonotonic.pl"),
               ("forklift_nonmonotonic.pl",)).replace("\\", "/")   # Prolog wants / even on Windows
DOMAIN = find(("pddl", "domain.pddl"), ("domain.pddl",))
OWL = find(("ontology", "forklift.owl"), ("forklift.owl",))
F = "forklift_01"

SAFE_SPEED = 20.0            # % of max speed used when the distance reading is missing
CONFLICT_DISTANCE = 8.0      # lidar says "nothing within 8 m" but the camera sees a person -> conflict


# ---------------------------------------------------------------- scenario and state
@dataclass
class Scenario:
    name: str
    # raw sensor readings. None means "the sensor gave us nothing".
    distance_m: Optional[float] = 9.0      # lidar distance to the nearest obstacle
    person: Optional[bool] = False         # camera: is a person in the path?
    load_kg: float = 200.0
    wetness_pct: float = 5.0
    battery_pct: float = 90.0
    loc: str = "aisle_a"                   # aisle_a | aisle_b2 | charging_station_01
    blocked: bool = False                  # the shortcut aisle_c is blocked
    unstable: bool = False
    sensor_faulty: bool = False
    barrier: bool = False
    charger_ok: bool = True                # False = the charging station is out of service
    # what we expect to happen
    expect_decision: str = "continue"
    expect_has: tuple = ()                 # PDDL actions that must appear in the plan
    expect_first: str = ""                 # first plan action ("" = don't check)
    expect_avoid: str = ""                 # a zone name that must NOT appear in the plan
    expect_missing: int = 0                # how many readings are missing
    expect_conflict: bool = False          # should a sensor conflict be reported?
    expect_speed_max: float = 100.0


@dataclass
class State:
    sc: Scenario
    components: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    votes: dict = field(default_factory=dict)       # source -> action
    reasons: dict = field(default_factory=dict)     # source -> short explanation
    p_collision: float = 0.0
    p_mission: float = 0.0
    fuzzy_speed: float = 0.0
    prolog: dict = field(default_factory=dict)
    decision: str = ""
    decided_by: str = ""
    speed: float = 0.0
    plan: list = field(default_factory=list)
    why: list = field(default_factory=list)
    trace: list = field(default_factory=list)


# ---------------------------------------------------------------- knowledge graph (SPARQL on the ontology)
_GRAPH = rdflib.Graph()
_GRAPH.parse(OWL, format="xml")
Q_COMPONENTS = """PREFIX : <http://example.org/forklift#>
SELECT ?t WHERE { :Forklift_01 :hasComponent ?c . ?c a ?t .
  FILTER(?t != <http://www.w3.org/2002/07/owl#NamedIndividual>) }"""


def step_kg(s: State) -> State:
    s.components = sorted(str(r[0]).split("#")[1] for r in _GRAPH.query(Q_COMPONENTS))
    s.trace.append(f"KG: forklift_01 components = {s.components}")
    return s


# ---------------------------------------------------------------- check the evidence first
def step_check(s: State) -> State:
    """Find missing readings and readings that disagree with each other."""
    sc = s.sc
    if sc.distance_m is None:
        s.missing.append("lidar distance")
    if sc.person is None:
        s.missing.append("camera person check")
    if sc.person and sc.distance_m is not None and sc.distance_m > CONFLICT_DISTANCE:
        s.conflicts.append(f"camera sees a person, but lidar says nothing within {sc.distance_m} m. "
                           "We trust the more dangerous reading (the person).")
    s.trace.append(f"Check: missing={s.missing} conflicts={len(s.conflicts)}")
    return s


# ---------------------------------------------------------------- Bayesian network
NAME = {"Stop": "stop", "SlowDown": "slow_down", "Recharge": "recharge", "Continue": "continue"}


def to_bayes_evidence(sc: Scenario, components: list) -> dict:
    ev = {"BatteryLow": "Yes" if sc.battery_pct < 20 else "No",
          "WetFloor": "Yes" if sc.wetness_pct >= 60 else "No",
          "LoadHeavy": "Yes" if sc.load_kg >= 1200 else "No"}
    # a missing reading is left OUT, so the network uses its prior. We do not guess "No".
    if sc.person is not None:
        ev["PersonNearby"] = "Yes" if sc.person else "No"
    # a sensor fault only matters if the KG says the forklift actually has a sensor
    has_sensor = any("Sensor" in c for c in components)
    ev["SensorFault"] = "Yes" if (sc.sensor_faulty and has_sensor) else "No"
    return ev


def step_bayes(s: State) -> State:
    s.p_collision, s.p_mission, act = bayes.decide(to_bayes_evidence(s.sc, s.components))
    s.votes["bayes"] = NAME[act]
    s.reasons["bayes"] = (f"Bayesian network: P(collision)={s.p_collision:.2f}, "
                          f"P(mission failure)={s.p_mission:.2f} -> {s.votes['bayes']}")
    s.trace.append(f"Bayes: P(collision)={s.p_collision:.2f} P(mission fail)={s.p_mission:.2f} -> {act}")
    return s


# ---------------------------------------------------------------- fuzzy controller
def step_fuzzy(s: State) -> State:
    sc = s.sc
    if sc.distance_m is None:
        # no distance reading: do not guess a distance, just crawl
        s.fuzzy_speed = SAFE_SPEED
        s.votes["fuzzy"] = "slow_down"
        s.reasons["fuzzy"] = f"Fuzzy: no distance reading, so the safe crawl speed {SAFE_SPEED:.0f}% is used"
    else:
        s.fuzzy_speed = round(fuzzy.compute_speed(sc.distance_m, sc.load_kg, sc.wetness_pct), 1)
        s.votes["fuzzy"] = NAME[fuzzy.speed_to_action(s.fuzzy_speed)]
        top = fuzzy.active_rules(sc.distance_m, sc.load_kg, sc.wetness_pct, top=2)
        names = ", ".join(f"{n} (strength {v})" for n, v in top)
        s.reasons["fuzzy"] = f"Fuzzy: speed {s.fuzzy_speed}% from rules {names}"
    s.trace.append(f"Fuzzy: speed={s.fuzzy_speed}% -> {s.votes['fuzzy']}")
    return s


# ---------------------------------------------------------------- Prolog (called through swipl)
def prolog_query(sc: Scenario) -> dict:
    setup = [
        "retractall(hazard_at(_,_))", "retractall(has_fault(_,_))",
        "retractall(floor_condition(_,_))", "retractall(sensor_status(_,_))",
        "retractall(battery_level(battery_01,_))", "retractall(barrier_at(_))",
        f"retractall(located_in({F},_))", f"retractall(carries({F},_))",
        f"assertz(located_in({F},{sc.loc}))",
        f"assertz(carries({F},{'heavy_load_01' if sc.load_kg >= 1200 else 'pallet_01'}))",
        f"assertz(battery_level(battery_01,{sc.battery_pct}))",
        f"assertz(sensor_status(lidar_sensor_01,{'faulty' if sc.sensor_faulty else 'ok'}))",
    ]
    # Prolog only gets facts we are SURE about. If the camera gave nothing (None),
    # no person fact is added, and Prolog will then assume "no person" (closed world).
    # That is why the pipeline has its own safe fallback for missing readings.
    if sc.person:
        setup.append(f"assertz(hazard_at(person_in_path_01,{sc.loc}))")
    if sc.blocked:
        setup.append("assertz(hazard_at(blocked_aisle_01,aisle_c))")   # aisle_c is next to aisle_a
    if sc.unstable:
        setup.append(f"assertz(hazard_at(unstable_load_01,{sc.loc}))")
    if sc.wetness_pct >= 60:
        setup.append(f"assertz(floor_condition({sc.loc},wet_floor_01))")
    if sc.barrier:
        setup.append(f"assertz(barrier_at({sc.loc}))")
    goal = f"""
main :-
    {', '.join(setup)},
    F = {F},
    risk_level(F, R), !,
    best_action(F, B),
    findall(A, nm_action(F, A), NM),
    truth(sensor_fault_detected(F), SF),
    format("RESULT|~w|~w|~w|~w~n", [R, B, NM, SF]),
    forall(fired(F, A2, Rule), format("FIRED|~w|~w~n", [A2, Rule])).
"""
    with tempfile.NamedTemporaryFile("w", suffix=".pl", delete=False) as f:
        f.write(f":- consult('{PL_FILE}').\n" + goal)
        path = f.name
    try:
        out = subprocess.run([SWIPL, "-q", "-g", "main", "-t", "halt", path],
                             capture_output=True, text=True, timeout=30)
    finally:
        os.unlink(path)
    m = re.search(r"RESULT\|(\w+)\|(\w+)\|\[(.*?)\]\|(\w+)", out.stdout)
    if not m:
        raise RuntimeError(f"Prolog failed:\n{out.stdout}\n{out.stderr}")
    risk, best, nm, sf = m.groups()
    fired = [(a, r.strip()) for a, r in re.findall(r"^FIRED\|(\w+)\|(.*)$", out.stdout, re.M)]
    return {"risk": risk, "best": best, "nm": [a for a in nm.split(",") if a],
            "sensor_fault": sf == "true", "fired": fired}


def step_prolog(s: State) -> State:
    s.prolog = prolog_query(s.sc)
    vote = s.prolog["best"]
    rules = [r for a, r in s.prolog["fired"] if a == vote]
    reason = "Prolog: " + ("; ".join(rules) if rules else "no risk rule fired, so continue")
    # Exception to an exception (non-monotonic): a safety barrier changes "stop" for a person
    # into "slow_down". It never applies when the sensors themselves are faulty.
    # ASSUMPTION: the barrier really separates the person from the forklift's path.
    # A supervisor has to confirm that. Without confirmation the safe answer is stop.
    if vote == "stop" and s.prolog["nm"] == ["slow_down"] and not s.prolog["sensor_fault"]:
        vote = "slow_down"
        reason = "Prolog: R20 person in path, but the exception 'safety barrier present' lowers stop to slow_down"
        s.trace.append("Prolog NM override: barrier present -> stop lowered to slow_down")
    s.votes["prolog"] = vote
    s.reasons["prolog"] = reason
    s.trace.append(f"Prolog: risk={s.prolog['risk']} best={s.prolog['best']} nm={s.prolog['nm']} -> {vote}")
    return s


# ---------------------------------------------------------------- fusion: how the layers are combined
URGENCY = ["stop", "reroute", "slow_down", "recharge", "continue"]     # same order as action_priority/2 in Prolog
CAP = {"stop": 0.0, "reroute": 40.0, "slow_down": 25.0, "recharge": 40.0, "continue": 100.0}


def step_fuse(s: State) -> State:
    """The most urgent vote wins (safety first). Speed = min(fuzzy speed, cap of the chosen action).
    If a reading is missing we add a vote of our own: slow down if one reading is missing,
    stop if both are missing."""
    if len(s.missing) >= 2:
        s.votes["safe-fallback"] = "stop"
    elif s.missing:
        s.votes["safe-fallback"] = "slow_down"
    if "safe-fallback" in s.votes:
        s.reasons["safe-fallback"] = ("Safe fallback: missing " + " and ".join(s.missing)
                                      + f" -> {s.votes['safe-fallback']}")
    s.decided_by, s.decision = min(s.votes.items(), key=lambda kv: URGENCY.index(kv[1]))
    s.speed = min(s.fuzzy_speed, CAP[s.decision])
    s.trace.append(f"FUSION: votes={s.votes} -> {s.decision} (by {s.decided_by}), speed={s.speed}")
    return s


# ---------------------------------------------------------------- PDDL planning (pyperplan)
LEVELS = 10      # 1 battery level is about 10 %, and 1 move costs 1 level


def make_problem(sc: Scenario) -> str:
    lv = min(LEVELS - 1, int(sc.battery_pct / 10 + 0.5))
    levels = " ".join(f"l{i}" for i in range(LEVELS))
    decs = " ".join(f"(dec l{i+1} l{i})" for i in range(LEVELS - 1))
    clear = "(clear charging_station_01) (clear aisle_a) (clear aisle_b2) (clear intersection_01) (clear loading_dock_01)"
    if not sc.blocked:
        clear += " (clear aisle_c)"
    charger = "(charging-station charging_station_01)" if sc.charger_ok else ""
    return f"""(define (problem forklift-mission)
  (:domain autonomous-forklift)
  (:objects forklift_01 - forklift  pallet_01 - pallet
    charging_station_01 aisle_a aisle_b2 aisle_c intersection_01 loading_dock_01 - zone
    {levels} - level)
  (:init
    (connected charging_station_01 intersection_01) (connected intersection_01 charging_station_01)
    (connected aisle_a intersection_01) (connected intersection_01 aisle_a)
    (connected aisle_b2 intersection_01) (connected intersection_01 aisle_b2)
    (connected loading_dock_01 intersection_01) (connected intersection_01 loading_dock_01)
    (connected aisle_a aisle_c) (connected aisle_c aisle_a)
    (connected aisle_c aisle_b2) (connected aisle_b2 aisle_c)
    {clear}
    {charger}
    {decs} (full l{LEVELS-1})
    (at forklift_01 {sc.loc}) (empty forklift_01) (battery-at forklift_01 l{lv})
    (pallet-at pallet_01 aisle_b2))
  (:goal (and (pallet-at pallet_01 loading_dock_01) (empty forklift_01))))
"""


def pyperplan_plan(sc: Scenario) -> list:
    with tempfile.TemporaryDirectory() as d:
        prob = os.path.join(d, "problem.pddl")
        with open(prob, "w") as fh:
            fh.write(make_problem(sc))
        subprocess.run([sys.executable, "-m", "pyperplan", "-s", "astar", "-H", "hff", DOMAIN, prob],
                       capture_output=True, text=True, timeout=120)
        soln = prob + ".soln"
        if not os.path.exists(soln):
            return []          # no plan, e.g. the battery is too low and there is no working charger
        with open(soln) as fh:
            return [line.strip().strip("()") for line in fh if line.strip()]


def step_pddl(s: State) -> State:
    if s.decision == "stop":
        s.plan = ["emergency-stop"]                  # no mission planning while stopped
    else:
        plan = pyperplan_plan(s.sc)
        s.plan = plan or ["NO-PLAN (stranded) -> request-assistance"]
    s.trace.append(f"PDDL: {len(s.plan)} steps, first = {s.plan[0] if s.plan else None}")
    return s


# ---------------------------------------------------------------- explanation
def step_explain(s: State) -> State:
    """Every decision gets a short explanation that names the rule / probability / fuzzy rule."""
    why = []
    if s.missing:
        why.append("Missing evidence: " + ", ".join(s.missing) + ".")
    why.extend("Conflict: " + c for c in s.conflicts)
    # the layers that voted for the final decision are the reason for it
    for source, vote in s.votes.items():
        if vote == s.decision:
            why.append(s.reasons[source])
    if s.plan and s.plan[0].startswith("NO-PLAN"):
        why.append("Planner: no valid plan with the battery and charger we have, so ask a human for help.")
    s.why = why
    return s


PIPELINE = [step_kg, step_check, step_bayes, step_fuzzy, step_prolog, step_fuse, step_pddl, step_explain]


def run(sc: Scenario) -> State:
    s = State(sc)
    for step in PIPELINE:
        s = step(s)
    return s


# ---------------------------------------------------------------- test scenarios
SCENARIOS = [
    Scenario("1 Normal operation",
             expect_decision="continue", expect_has=("pick", "place")),
    Scenario("2 Low battery 15%", battery_pct=15,
             expect_decision="recharge", expect_has=("charge", "pick", "place")),
    Scenario("3 Person in path", distance_m=6, person=True,
             expect_decision="stop", expect_first="emergency-stop"),
    Scenario("4 Person + safety barrier (exception)", distance_m=6, person=True, barrier=True,
             expect_decision="slow_down", expect_has=("pick", "place")),
    Scenario("5 Blocked shortcut (aisle_c)", blocked=True,
             expect_decision="reroute", expect_has=("pick", "place"), expect_avoid="aisle_c"),
    Scenario("6 Wet floor + heavy load", load_kg=1800, wetness_pct=95,
             expect_decision="slow_down", expect_has=("pick", "place")),
    Scenario("7 Lidar sensor faulty", sensor_faulty=True,
             expect_decision="stop", expect_first="emergency-stop"),
    Scenario("8 Unstable load (only Prolog knows)", unstable=True,
             expect_decision="slow_down", expect_has=("pick", "place")),
    Scenario("9 Low battery + person (stop beats recharge)", battery_pct=12, distance_m=6, person=True,
             expect_decision="stop", expect_first="emergency-stop"),
    Scenario("10 Low battery at charging station", battery_pct=12, loc="charging_station_01",
             expect_decision="recharge", expect_first="charge"),
    # new: missing, conflicting evidence and an impossible plan
    Scenario("11 Missing lidar distance", distance_m=None,
             expect_decision="slow_down", expect_has=("pick", "place"),
             expect_missing=1, expect_speed_max=SAFE_SPEED),
    Scenario("12 Lidar and camera both missing", distance_m=None, person=None,
             expect_decision="stop", expect_first="emergency-stop",
             expect_missing=2, expect_speed_max=0.0),
    Scenario("13 Conflict: camera sees person, lidar says clear", distance_m=9.0, person=True,
             expect_decision="stop", expect_first="emergency-stop", expect_conflict=True),
    Scenario("14 Low battery and charger out of service", battery_pct=15, charger_ok=False,
             expect_decision="recharge", expect_first="NO-PLAN"),
]


def check(sc: Scenario, s: State) -> bool:
    names = [p.split()[0] for p in s.plan]
    ok = s.decision == sc.expect_decision
    ok &= all(a in names for a in sc.expect_has)
    ok &= (not sc.expect_first) or names[0] == sc.expect_first
    ok &= (not sc.expect_avoid) or not any(sc.expect_avoid in p for p in s.plan)
    ok &= len(s.missing) == sc.expect_missing
    ok &= bool(s.conflicts) == sc.expect_conflict
    ok &= s.speed <= sc.expect_speed_max
    return bool(ok)


def main():
    show_trace = "--trace" in sys.argv
    passed = 0
    for sc in SCENARIOS:
        s = run(sc)
        ok = check(sc, s)
        passed += ok
        names = [p.split()[0] for p in s.plan]
        print(f"[{'PASS' if ok else 'FAIL'}] {sc.name}")
        print(f"       votes={s.votes} -> {s.decision} (by {s.decided_by}) speed={s.speed}%")
        print(f"       plan({len(s.plan)}): {' > '.join(names)}")
        for line in s.why:
            print(f"       why: {line}")
        if show_trace or not ok:
            if not ok:
                print("       expected:", sc.expect_decision, sc.expect_has, sc.expect_first)
            print("       trace:", *s.trace, sep="\n         ")
    print(f"\n{passed}/{len(SCENARIOS)} passed")
    return 0 if passed == len(SCENARIOS) else 1


if __name__ == "__main__":
    sys.exit(main())
