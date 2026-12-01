"""
RoboMind - Autonomous Forklift
Knowledge graph and competency questions.

The graph is the ontology (ontology/forklift.owl) plus the extra data in
knowledge_graph.ttl (map, observations, mission logs).
Each query below answers one question that a supervisor could really ask.

Run:  pip install rdflib
      python forklift_kg.py
"""
import os

import rdflib

HERE = os.path.dirname(os.path.abspath(__file__))
OWL = os.path.join(HERE, "..", "ontology", "forklift.owl")
TTL = os.path.join(HERE, "knowledge_graph.ttl")

g = rdflib.Graph()
g.parse(OWL, format="xml")
g.parse(TTL, format="turtle")
print(f"Graph loaded: {len(g)} triples\n")

PREFIX = """PREFIX fk: <http://example.org/forklift#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""

QUESTIONS = [
    ("Q1  Which zones are charging stations?",
     "SELECT ?zone WHERE { ?zone a fk:ChargingStation }"),

    ("Q2  Which zones can a forklift reach directly from Aisle_A?",
     "SELECT ?zone WHERE { fk:Aisle_A fk:connectedTo ?zone } ORDER BY ?zone"),

    ("Q3  Which forklift carries a heavy load, where is it, and how heavy is the load?",
     """SELECT ?forklift ?zone ?kg WHERE {
          ?forklift fk:carries ?load ; fk:locatedIn ?zone .
          ?load a fk:HeavyLoad .
          OPTIONAL { ?load fk:loadWeightKg ?kg } }"""),

    ("Q4  Which hazards were observed, in which zone and by which sensor?",
     """SELECT ?item ?zone ?sensor WHERE {
          ?obs a fk:Observation ; fk:observedItem ?item ;
               fk:observedIn ?zone ; fk:observedBy ?sensor }
        ORDER BY ?zone"""),

    ("Q5  Which observations are uncertain (confidence below 0.7)?",
     """SELECT ?obs ?item ?confidence WHERE {
          ?obs a fk:Observation ; fk:observedItem ?item ; fk:confidence ?confidence .
          FILTER(?confidence < 0.7) }"""),

    ("Q6  Which missions failed, and why?",
     """SELECT ?mission ?forklift ?reason WHERE {
          ?mission a fk:MissionLog ; fk:missionOutcome "failure" ;
                   fk:performedBy ?forklift ; fk:failureReason ?reason }"""),

    ("Q7  How many observations were made in each zone?",
     """SELECT ?zone (COUNT(?obs) AS ?observations) WHERE {
          ?obs a fk:Observation ; fk:observedIn ?zone }
        GROUP BY ?zone ORDER BY DESC(?observations)"""),
]


def short(term):
    """Print the last part of an IRI, and plain text for literals."""
    return str(term).split("#")[-1]


for title, query in QUESTIONS:
    print(title)
    rows = list(g.query(PREFIX + query))
    if not rows:
        print("   (no result)")
    for row in rows:
        print("   " + "  |  ".join(short(v) if v is not None else "-" for v in row))
    print()
