;; RoboMind - Autonomous Forklift
;; Battery is modelled in discrete levels (STRIPS style, no numbers needed).
;; Actions: move, pick, place, charge, wait, hand-over.
;;   - place is used for the mission goal (pallet on the loading dock).
;;   - wait means "stay here for one step". It costs one battery level, like a
;;     move, so the planner only uses it when waiting is really needed.
;;   - hand-over gives the pallet to a supervisor. It does NOT put the pallet
;;     on the dock, so it cannot finish the mission goal by itself.
(define (domain autonomous-forklift)
  (:requirements :strips :typing)

  (:types
    forklift zone pallet level)

  (:predicates
    (at ?f - forklift ?z - zone)                 ; forklift location
    (connected ?z1 ?z2 - zone)                   ; road between two zones
    (clear ?z - zone)                            ; zone is not a BlockedAisle
    (charging-station ?z - zone)                 ; zone is a ChargingStation
    (pallet-at ?p - pallet ?z - zone)            ; pallet location
    (carrying ?f - forklift ?p - pallet)         ; forklift holds a pallet
    (empty ?f - forklift)                        ; forks are free
    (handed-over ?p - pallet)                    ; pallet was given to a supervisor
    (battery-at ?f - forklift ?l - level)        ; current battery level
    (dec ?hi ?lo - level)                        ; ?lo is one level below ?hi
    (full ?l - level))                           ; ?l is the full level

  ;; Move one step along a road. Costs one battery level.
  ;; Blocked zones (not clear) can never be entered -> forces Reroute.
  (:action move
    :parameters (?f - forklift ?from ?to - zone ?hi ?lo - level)
    :precondition (and (at ?f ?from) (connected ?from ?to) (clear ?to)
                       (battery-at ?f ?hi) (dec ?hi ?lo))
    :effect (and (not (at ?f ?from)) (at ?f ?to)
                 (not (battery-at ?f ?hi)) (battery-at ?f ?lo)))

  ;; PickTask
  (:action pick
    :parameters (?f - forklift ?p - pallet ?z - zone)
    :precondition (and (at ?f ?z) (pallet-at ?p ?z) (empty ?f))
    :effect (and (carrying ?f ?p) (not (pallet-at ?p ?z)) (not (empty ?f))))

  ;; TransportTask (place the pallet at the current zone)
  (:action place
    :parameters (?f - forklift ?p - pallet ?z - zone)
    :precondition (and (at ?f ?z) (carrying ?f ?p))
    :effect (and (pallet-at ?p ?z) (empty ?f) (not (carrying ?f ?p))))

  ;; ChargeTask (Recharge recovery action), only at a charging station
  (:action charge
    :parameters (?f - forklift ?z - zone ?old ?new - level)
    :precondition (and (at ?f ?z) (charging-station ?z)
                       (battery-at ?f ?old) (full ?new))
    :effect (and (not (battery-at ?f ?old)) (battery-at ?f ?new)))

  ;; Wait in the current zone for one step. Costs one battery level,
  ;; so the planner only waits when there is a reason to (for example,
  ;; a supervisor told it to hold while a person clears the aisle).
  (:action wait
    :parameters (?f - forklift ?z - zone ?hi ?lo - level)
    :precondition (and (at ?f ?z) (battery-at ?f ?hi) (dec ?hi ?lo))
    :effect (and (not (battery-at ?f ?hi)) (battery-at ?f ?lo)))

  ;; Hand the pallet to a supervisor at the current zone.
  ;; The pallet leaves the forklift, so it is no longer "at" any zone;
  ;; that is why this action does not satisfy a (pallet-at ...) goal.
  (:action hand-over
    :parameters (?f - forklift ?p - pallet ?z - zone)
    :precondition (and (at ?f ?z) (carrying ?f ?p))
    :effect (and (handed-over ?p) (empty ?f) (not (carrying ?f ?p))))
)
