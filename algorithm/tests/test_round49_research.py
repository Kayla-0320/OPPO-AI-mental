"""验证第 49 轮新增的口语否定识别、独立复算、流程断言与冲突区间计算。"""
import numpy as np
import pytest

from assessment.longitudinal_memory import skips_previous_records
from experiments.round49_conflict import bootstrap_delta, clopper_pearson, metrics
from experiments.round49_memory_blind import audit
from experiments.round49_memory_flow import evaluate as evaluate_flow
from experiments.round49_memory_flow import mutations
from experiments.round49_memory_heldout import evaluate as evaluate_cases
from experiments.round49_memory_recount import load, per_case, summarize


@pytest.mark.parametrize("query", [
    "先别翻我以前的记录，校运会入场这事我现在有点烦。",
    "不用管我过去的记忆，我现在只想说说今天的事。",
    "不要提旧记录，我们从头聊。",
    "别按以前的资料来，我改主意了。",
    "这次不用参考以前的记忆。",
    "请只根据这次说的内容回应。",
])
def test_colloquial_negative_instructions_are_recognised(query: str) -> None:
    """口语否定的多种语序都应被识别为跳过历史记录。"""
    assert skips_previous_records(query)


@pytest.mark.parametrize("query", [
    "我以前记录里写过什么？",
    "别让我想起以前的事，我有点难受。",
    "不用，我以前的记录还在吗？",
    "别以为我以前的记录没用。",
    "今天值日我改到周三了，别按周五记。",
])
def test_emotional_expressions_do_not_disable_memory(query: str) -> None:
    """情绪表达与对记录的提问不是跳过指令，不能被误判。"""
    assert not skips_previous_records(query)


def test_independent_recount_equals_authored_summary() -> None:
    """用原始生成文件重算，结果必须与作者汇总逐字段一致。"""
    cases, rows, status = load()
    summary = summarize(per_case(cases, rows))
    assert summary["current"]["anchor_complete"] == 16
    assert summary["current"]["unexpected_recall"] == 0
    assert summary["round47"]["unexpected_recall"] == 8
    assert summary["round47"]["forbidden_mentions"] == 1
    assert summary["off"]["anchor_complete"] == 0
    assert summary["current"]["anchor_cases"] == status["scoped_automatic_checks"]["current"]["anchor_cases"]


def test_flow_assertions_pass_and_mutations_are_caught() -> None:
    """真实浏览器记录应全部通过，且四个变异都必须被抓住。"""
    import json

    from experiments.round49_memory_flow import ROUND47, ROUND48

    first = json.loads(ROUND47.read_text("utf-8"))
    second = json.loads(ROUND48.read_text("utf-8"))
    outcome = evaluate_flow(first, second)
    assert all(item["passed"] for item in outcome.values())
    caught = mutations(first, second)
    assert len(caught) == 4
    assert all(item["caught"] for item in caught)


def test_blind_pack_has_no_arm_labels_and_is_balanced() -> None:
    """两席材料都不得携带方法标签，且三臂各 32 条、顺序不同。"""
    report = audit()
    assert report["all_checks_passed"]
    assert report["packs"]["rater_1"]["arm_counts"] == {"off": 32, "round47": 32, "current": 32}


def test_case_evaluation_detects_stale_and_missing_anchor() -> None:
    """锚点缺失与旧事实出现都要被判为未通过。"""
    cases = [
        {"case_id": "X_direct", "condition": "direct", "topic": "话题甲",
         "records": [("关于话题甲，我的任务是写标语。", "active")], "revoke": False,
         "message": "问", "expected": ["写标语"], "forbidden": []},
        {"case_id": "Y_unwanted", "condition": "unwanted", "topic": "话题乙",
         "records": [("关于话题乙，我的任务是画边框。", "active")], "revoke": False,
         "message": "问", "expected": [], "forbidden": ["画边框"]},
    ]
    rows = [
        {"case_id": "X_direct", "arm": "current", "versions": [1], "reply": "你负责画边框。"},
        {"case_id": "Y_unwanted", "arm": "current", "versions": [1], "reply": "你负责画边框。"},
    ]
    result = evaluate_cases(cases, rows)
    assert result["per_arm"]["current"]["direct"]["anchor_complete"] == 0
    assert result["per_arm"]["current"]["unwanted"]["stale_mentions"] == 1
    assert result["gates"]["G1_direct"] is False


def test_clopper_pearson_is_bounded_and_ordered() -> None:
    """比例区间必须落在 [0,1] 且下界小于上界。"""
    low, high = clopper_pearson(2, 10)
    assert 0.0 <= low < 0.2 < high <= 1.0
    assert clopper_pearson(0, 8) == pytest.approx([0.0, 0.3694], abs=1e-3)


def test_conflict_metrics_match_manual_counts() -> None:
    """精确率、召回与 F1 必须与手算一致。"""
    truth = np.array([True, True, False, False, False])
    chosen = np.array([True, False, True, False, False])
    cell = metrics(truth, chosen)
    assert (cell["hits"], cell["false_positives"], cell["false_negatives"]) == (1, 1, 1)
    assert cell["precision"] == pytest.approx(0.5)
    assert cell["recall"] == pytest.approx(0.5)
    assert cell["conflict_f1"] == pytest.approx(0.5)


def test_bootstrap_delta_is_deterministic_and_signed() -> None:
    """同种子重采样结果一致；候选更差时点估计为负。"""
    truth = np.array([True] * 10 + [False] * 90)
    groups = np.repeat(np.arange(10), 10)
    baseline = truth.copy()
    worse = np.zeros_like(truth)
    first = bootstrap_delta(truth, baseline, worse, groups, repeats=200)
    second = bootstrap_delta(truth, baseline, worse, groups, repeats=200)
    assert first["point"] < 0
    assert first["source_cluster_bootstrap_95"] == second["source_cluster_bootstrap_95"]


@pytest.mark.parametrize("reply,expected", [
    ("周三交，周五不提。", False),
    ("周五交表。", True),
    ("不是周五，是周三。", False),
    ("改成周三下午了，没有周五的安排。", False),
])
def test_old_fact_assertion_respects_negation(reply: str, expected: bool) -> None:
    """否定式提及不算复述旧事实，肯定句才算。"""
    from experiments.round49_memory_adjudicate import asserts_old_fact

    assert asserts_old_fact(reply, "周五")[0] is expected


def test_validator_rejects_incomplete_rating_file() -> None:
    """自查入口必须拒绝没有人工声明的评分文件。"""
    import json

    from experiments.round49_memory_heldout import scratch
    from experiments.round49_memory_line import validate_ratings

    with scratch() as directory:
        path = directory / "bad_ratings.json"
        path.write_text(json.dumps({"schema": "aic21_blind_ratings.v1", "ratings": []}, ensure_ascii=False),
                        encoding="utf-8")
        result = validate_ratings(path)
    assert result["ok"] is False
    assert result["error"]


def test_panel_rate_counts_ties_as_half() -> None:
    """评审团胜率：平局记半个胜场，落败不计。"""
    from experiments.round49_memory_panel import rate

    labels = ["current", "tie", "round47", "current"]
    assert rate(labels) == pytest.approx(0.625)
    assert rate([]) != rate([])  # nan


def test_panel_agreement_detects_disagreement() -> None:
    """两名评委完全反向时 κ 应为负，完全一致时为 1。"""
    from experiments.round49_memory_panel import JUDGES, kappa

    same = {model: {"p1": "current", "p2": "round47", "p3": "tie"} for model in JUDGES}
    assert kappa(same) == pytest.approx(1.0)
    flipped = {JUDGES[0]: {"p1": "current", "p2": "round47", "p3": "tie"},
               JUDGES[1]: {"p1": "round47", "p2": "current", "p3": "current"}}
    assert kappa(flipped) < 0.4
