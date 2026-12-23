"""Two guided comparisons on paired evaluation records."""


def math_by_level(questions):
    """Group math questions by difficulty.

    Each question has a level and correct_draws for original, teacher, sft and opd.
    Return a dict keyed by the levels present. Each value contains questions,
    pass_at_1 (a dict of fractions for all four arms), sft_wins, opd_wins and ties.
    Count a question in sft_wins or opd_wins when that method has more correct draws.
    """
    stats = {}
    arms = ("original", "teacher", "sft", "opd")
    for question in questions:
        level = question["level"]
        if level not in stats:
            stats[level] = {
                "questions": 0,
                "correct_draws": {arm: 0 for arm in arms},
                "sft_wins": 0,
                "opd_wins": 0,
                "ties": 0,
            }
        level_stats = stats[level]
        level_stats["questions"] += 1
        draws = question["correct_draws"]
        for arm in arms:
            level_stats["correct_draws"][arm] += draws[arm]
        if draws["sft"] > draws["opd"]:
            level_stats["sft_wins"] += 1
        elif draws["opd"] > draws["sft"]:
            level_stats["opd_wins"] += 1
        else:
            level_stats["ties"] += 1

    for level, level_stats in stats.items():
        questions_at_level = level_stats["questions"]
        level_stats["pass_at_1"] = {
            arm: correct / (4 * questions_at_level)
            for arm, correct in level_stats.pop("correct_draws").items()
        }
    return stats


def ifeval_transitions(questions):
    """Compare each adapter with the original student at the pass@4 threshold.

    Return a dict keyed by sft and opd. For each adapter, count retained
    (pass to pass), lost (pass to fail), gained (fail to pass) and
    still_failing (fail to fail). A question passes if at least one draw succeeds.
    """
    transitions = {
        arm: {"retained": 0, "lost": 0, "gained": 0, "still_failing": 0}
        for arm in ("sft", "opd")
    }
    for question in questions:
        draws = question["correct_draws"]
        original_passed = draws["original"] > 0
        for arm in transitions:
            adapter_passed = draws[arm] > 0
            if original_passed and adapter_passed:
                category = "retained"
            elif original_passed:
                category = "lost"
            elif adapter_passed:
                category = "gained"
            else:
                category = "still_failing"
            transitions[arm][category] += 1
    return transitions
