"""Es. 4 - Ottimizzazione del makespan e ripianificazione dopo il guasto."""

from cluster.checker import is_valid, makespan
from cluster.search.optimization import minimize_makespan, reschedule_after_failure


def test_minimum_makespan_of_the_tiny_night(tiny_night):
    # il job 0 (2 slot) deve finire prima che parta il job 2 (3 slot): meglio di 5 non si può
    solution = minimize_makespan(tiny_night)
    assert is_valid(tiny_night, solution)
    assert makespan(tiny_night, solution) == 5


def test_no_optimum_for_an_impossible_night(impossible_capacity):
    assert minimize_makespan(impossible_capacity) is None


def test_reschedule_after_failure(failure_night):
    failed_node, failure_slot = 0, 3
    plan = minimize_makespan(failure_night)
    new_plan = reschedule_after_failure(failure_night, plan, failed_node, failure_slot)

    assert new_plan is not None
    assert is_valid(failure_night, new_plan)
    for job_id, (node, start) in plan.items():
        finished = start + failure_night.job(job_id).duration <= failure_slot
        if finished or (start < failure_slot and node != failed_node):
            assert new_plan[job_id] == (node, start), f"il job {job_id} era già partito o finito"
    for job_id, (node, start) in new_plan.items():
        assert not (node == failed_node and start >= failure_slot), f"job {job_id} sul nodo guasto"
