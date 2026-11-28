from tau2.data_model.tasks import RewardType
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation


def validate_criteria(task, *, offline=True):
    criteria = task.evaluation_criteria
    if criteria is None or not criteria.reward_basis:
        raise ValueError("Evaluation criteria and non-empty reward_basis are required")
    if not any((criteria.actions, criteria.env_assertions, criteria.communicate_info, criteria.nl_assertions)):
        # A no-op DB objective is still meaningful: all unauthorized writes fail it.
        if RewardType.DB not in criteria.reward_basis:
            raise ValueError("Task has no constrained objective")
    if offline and criteria.nl_assertions:
        raise ValueError("Task needs an LLM judge; offline evaluation refuses to omit it")


def score_native(task, simulation, *, offline=True):
    validate_criteria(task, offline=offline)
    if simulation.task_id != task.id:
        raise ValueError("Simulation task_id mismatch")
    return evaluate_simulation(
        simulation=simulation, task=task, evaluation_type=EvaluationType.ALL,
        solo_mode=False, domain="retail", strict_replay=True,
    )
