"""Development panel and reporting checks without GPU rollouts."""
from copy import deepcopy
import json

from g1_badminton.curriculum import STAGES, split_of
from g1_badminton.task_parity import ACTION_KEYS, LABELS, OBS_KEYS, compare, design, summarize


def test_paired_design():
    cases = list(design(540423, 20))
    assert cases[:10] == list(design(540423, 10))
    assert {c.stage for c in cases} == set(STAGES)
    assert {c.kind for c in cases} == {
        "nominal", "randomized", "boundary", "miss", "net_failure", "short_limit"}
    assert all(split_of(c.feed) == "train" for c in cases)
    assert all(c.feed.release < c.seconds for c in cases)
    assert all(abs(a) == 1 for c in cases if c.kind == "boundary" for a in c.action)


def test_paired_gates_and_missing_measurements():
    case = list(design(540423, 2))[1]
    values = {"initial."+key: 0. for key in OBS_KEYS}
    values.update({"action."+key: 0. for key in ACTION_KEYS})
    values.update(branch_s=2.4, reward=0., contact_s=None)
    cpu = dict.fromkeys(LABELS, False)
    cpu.update(values=values, outcome="miss", warnings="", nonfinite=[])
    gpu = deepcopy(cpu)
    gpu.update(warnings=0)
    gpu["values"]["reward"] = .05
    pair = compare(case, cpu, gpu, True)
    summary = summarize([pair])
    assert summary["passed"]
    assert "contact_s" not in summary["overall"]["absolute_errors"]
    json.dumps(summary, allow_nan=False)

    gpu.update(warnings=1, outcome="net_fault", contact=True, nonfinite=["robot"])
    gpu["values"].update(reward=.051, contact_s=2.6)
    mismatch = compare(case, cpu, gpu, False)
    assert mismatch["missing"] == ["contact_s"]
    report = summarize([mismatch])
    assert not report["passed"]
    assert report["overall"]["agreement"]["contact"] == 0
    assert report["overflow_worlds"] == report["nonfinite"] == 1
    for gate in ("outcome_agreement", "reward_mae", "checkpoint_exact", "finite", "no_overflow"):
        assert not report["checks"][gate]
    assert not summarize([pair]*98 + [mismatch])["checks"]["outcome_agreement"]
    assert summarize([pair]*99 + [mismatch])["checks"]["outcome_agreement"]
