"""Complete the two analysis functions. Each receives already validated input."""


def group_signal(groups):
    """Count all_correct, all_wrong and mixed groups for each training step.

    groups maps (step, question_id) to the binary correctness rewards for that group.
    Return a dict keyed by step. Each value has the three count fields above,
    including zero counts. Count each group once.
    """
    counts = {}
    for (step, _), rewards in groups.items():
        summary = counts.setdefault(step, {
            "all_correct": 0,
            "all_wrong": 0,
            "mixed": 0,
        })
        if all(rewards):
            summary["all_correct"] += 1
        elif not any(rewards):
            summary["all_wrong"] += 1
        else:
            summary["mixed"] += 1
    return counts


def coverage_transitions(base, grpo):
    """Count retained, gained, lost and neither at the observed eight-draw budget.

    Both inputs map the same question IDs to counts of passing draws. Return
    a dict with all four fields. Also return gained_ids and lost_ids as sorted
    lists to help locate the corresponding rollouts.
    """
    transitions = {
        "retained": 0,
        "gained": 0,
        "lost": 0,
        "neither": 0,
        "gained_ids": [],
        "lost_ids": [],
    }
    for question_id, base_count in base.items():
        had_pass = base_count > 0
        has_pass = grpo[question_id] > 0
        if had_pass and has_pass:
            transitions["retained"] += 1
        elif has_pass:
            transitions["gained"] += 1
            transitions["gained_ids"].append(question_id)
        elif had_pass:
            transitions["lost"] += 1
            transitions["lost_ids"].append(question_id)
        else:
            transitions["neither"] += 1
    transitions["gained_ids"].sort()
    transitions["lost_ids"].sort()
    return transitions
