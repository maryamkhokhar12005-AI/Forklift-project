# RoboMind - Autonomous Forklift (Problem Based Learning, CCP-AI-401)

## The problem

A warehouse forklift works around people, pallets and other vehicles, but right now its behaviour is controlled by hard-coded state machines and tuned thresholds. That gives inconsistent behaviour across robots, brittle responses when the environment changes (a wet floor, a blocked aisle, a low battery, a person stepping into the path), and no way to explain afterwards why the robot stopped, slowed down, rerouted, recharged or gave up on a task. Sensors are noisy, readings go missing, and general safety rules have exceptions.

This project answers that with a hybrid decision system. Six kinds of reasoning (an ontology, a knowledge graph, Prolog rules, a Bayesian network, a fuzzy controller and a PDDL planner) vote on the same decision, and a fusion step combines them into one action with a written explanation. The most urgent vote wins (stop, then reroute, then slow down, then recharge, then continue), and the speed is the smaller of the fuzzy speed and the limit of the chosen action.

This is a **simulation for a course project**. It gives advice to a human supervisor. It must not be used to control a real forklift.

The full story (problem, learning objectives, learning issues, investigation, solution, testing, reflection) is in `docs/RoboMind_PBL_Final_Report.pdf`.

## Folder layout

```
Autonomous_Forklift/
  forklift_integration.py        runs everything together on 14 test scenarios
  simulator/
    grid_simulator.py            2D grid warehouse: all 14 scenarios as runs
    sim_results.txt              full step by step log of the grid runs
  requirements.txt               pinned versions (Python 3.10+)
  ontology/forklift.owl          OWL ontology (open it in Protege): 56 classes
  knowledge_graph/
    knowledge_graph.ttl          map, observations and mission logs (401 triples)
    forklift_kg.py               7 SPARQL competency questions
  prolog/
    forklift.pl                  38 rules + why/how explanation
    forklift_nonmonotonic.pl     defaults, exceptions, belief revision (the extension)
  bayesian/forklift_bayesian.py  Bayesian network: exact + sampling + learning + d-separation
  fuzzy/forklift_fuzzy.py        fuzzy controller (3 inputs, 12 rules) + crisp comparison
  pddl/                          domain.pddl, problem.pddl, plan_pyperplan.txt
  docs/
    RoboMind_PBL_Final_Report.docx  the final report (problem, objectives, solution, testing, reflection)
    RoboMind_PBL_Final_Report.pdf   PDF of the final report
    reasoner_output.txt          full HermiT 1.4.3 output (consistent, 0 unsatisfiable classes)
    integration_run_log.txt      full pipeline run log (14/14 PASS)
    make_graphs.py               code that draws the report's graphs
    Knowledge_Graph.png          knowledge-graph diagram
    figures/                     the report's 9 figures (Figure 1-9), in sequence, plus 6 screenshots: 3 Protege/HermiT reasoner screenshots (Section 5.1) and 3 integration run-log screenshots (Section 11.1)
```

## Setup

You need Python 3.10+ and SWI-Prolog (`swipl` has to work in the terminal).

```
pip install -r requirements.txt
```

## How to run

```
python knowledge_graph/forklift_kg.py        # SPARQL questions
python bayesian/forklift_bayesian.py         # Bayesian network
python fuzzy/forklift_fuzzy.py               # fuzzy vs crisp, saves docs/fuzzy_membership.png
swipl -s prolog/forklift.pl                  # then try:  ?- demo.   (more queries are listed in the file)
swipl -s prolog/forklift_nonmonotonic.pl     # non-monotonic extension, then:  ?- demo_nm.
python -m pyperplan -s astar -H hff pddl/domain.pddl pddl/problem.pddl
python forklift_integration.py               # all layers together
python forklift_integration.py --trace       # same, with the step by step trace
python simulator/grid_simulator.py         # 2D grid warehouse, all 14 scenarios as runs
```

All random parts use a fixed seed (42), so the results are the same on every run.

## How the layers work together

1. **Knowledge graph** - asks the ontology which components the forklift has.
2. **Check** - finds missing sensor readings and readings that disagree.
3. **Bayesian network** - gives P(collision) and P(mission failure) and votes.
4. **Fuzzy controller** - gives a speed from distance, load and floor wetness, and votes.
5. **Prolog** - applies the safety rules (and the exceptions) and votes.
6. **Fusion** - the most urgent vote wins. The speed is the smaller of the fuzzy speed and the limit of the chosen action.
7. **PDDL planner** - plans the pallet mission (or `emergency-stop` if the decision is stop).
8. **Explanation** - names the rule, probability or fuzzy rule behind the decision.

## Test scenarios (all 14 should print PASS)

| # | Scenario | Expected decision |
|---|---|---|
| 1 | Normal operation | continue |
| 2 | Low battery 15% | recharge, plan includes `charge` |
| 3 | Person in path | stop |
| 4 | Person in path, safety barrier present | slow_down (exception to the stop rule) |
| 5 | Shortcut aisle_c blocked | reroute, plan never enters aisle_c |
| 6 | Wet floor + heavy load | slow_down |
| 7 | Lidar sensor faulty | stop |
| 8 | Unstable load | slow_down (only Prolog knows about it) |
| 9 | Low battery + person | stop (beats recharge) |
| 10 | Low battery at the charging station | recharge, first plan step is `charge` |
| 11 | Lidar distance missing | slow_down, speed at most 20% |
| 12 | Lidar and camera both missing | stop |
| 13 | Camera sees a person but lidar says clear | stop (trust the dangerous reading) |
| 14 | Low battery and the charger is out of service | recharge, but the planner finds no plan, ask for help |

Verified result: **14/14 PASS** (SWI-Prolog 9.0.4, fixed seed 42).

Grid simulator: **14/14 runs matched** the scripted decisions. Scenario 4 (person behind a safety barrier) also matches: the barrier exception lowers stop to slow_down, and the grid run slows down, the same as the scripted run. Full log: `simulator/sim_results.txt`.

## Design choices and assumptions (please read)

- **Missing evidence.** A missing reading is `None`, not "No". The Bayesian network leaves it out (so it uses its prior). Prolog only gets facts we are sure about, and with the closed-world assumption it would treat "no person fact" as "no person". That is dangerous, so the pipeline adds its own safe fallback: one reading missing means slow down, both missing means stop.
- **Conflicting evidence.** If the camera sees a person but the lidar shows nothing within 8 m, we trust the more dangerous reading.
- **Safety barrier exception.** Scenario 4 lowers "stop" to "slow_down" when a barrier is present. This assumes the barrier really separates the person from the forklift. A supervisor must confirm that. It is never applied when a sensor is faulty.
- **Probabilities and fuzzy limits are our own assumptions**, not measured on a real forklift. The learning data in the Bayesian file is synthetic.
- **Battery** is modelled as 10 levels (about 10% each), and one move costs one level.
- The PDDL domain has `move`, `pick`, `place`, `charge`, `wait` and `hand-over`. `place` puts the pallet on the dock (the mission goal); `wait` holds position for one step at the cost of one battery level; `hand-over` gives the pallet to a supervisor and does not count as placing it.

## Known limits

- The scenarios run as scripted inputs (14/14 PASS) and on a small 2D grid simulator (14/14 matched, Scenario 4 explained in the report). The grid is simple, not Gazebo or PyBullet.
- Fusion is a simple "most urgent wins" rule. It is easy to explain, but it can be over-cautious.
- The ontology reasoner (HermiT 1.4.3) was run in Protege and from the command line. The full command-line output is in `docs/reasoner_output.txt` (consistent, 0 unsatisfiable classes), and the same output confirms the Protege check.
- The extension (non-monotonic reasoning) is the third of the five extensions listed in the brief (Table 2). The brief gives no digit-to-extension table, and the instructor has said there is no team leader, so no digit rule applies. See the final report (`docs/RoboMind_PBL_Final_Report.pdf`), Section 10.4, "Extension: a non-monotonic reasoning module".
- This submission has a baseline Git commit (one commit, see `GIT_GUIDE.md`). The history is built by committing my own work under my own name.
