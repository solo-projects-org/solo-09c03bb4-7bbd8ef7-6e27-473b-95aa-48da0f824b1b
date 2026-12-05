"""回放打包核心自测：码表约束、分档优化与编码前后排序等价性。"""
from __future__ import annotations

import itertools
import random

import pytest

from app.ranking import QuerySpec, query_top_screen
from app.replay import (
    InsufficientTiersError,
    ReplayBatch,
    build_replay_package,
    collect_scores_and_conflicts,
    greedy_partition,
    minimum_required_tiers,
    plan_tiers,
)


def make_batch(bid, queries, order, screen_size=2, version=2):
    return ReplayBatch(
        batch_id=bid,
        screen_size=screen_size,
        queries=queries,
        intake_order=order,
        evidence_version=version,
        evidence_kind="replacement",
    )


def table_mapping(pkg):
    return {
        score: tier["code"]
        for tier in pkg["code_table"]
        for score in tier["scores"]
    }


def test_code_table_zero_based_contiguous_and_monotone():
    queries = [
        QuerySpec("q1", (("A", 10), ("B", 3), ("C", 3), ("D", -2))),
    ]
    pkg = build_replay_package(
        [make_batch("b1", queries, ["A", "B", "C", "D"], 2)], 256
    )
    table = pkg["code_table"]
    assert [t["code"] for t in table] == list(range(len(table)))

    mapping = table_mapping(pkg)
    scores = sorted(mapping)
    # 原分升高时编码不得降低
    for left, right in zip(scores, scores[1:]):
        assert mapping[right] >= mapping[left]
    # 同分同码：B、C 同为 3 分，编码一致
    b_code = next(
        c["code"] for q in pkg["batches"][0]["queries"]
        for c in q["candidates"] if c["doc_id"] == "B"
    )
    c_code = next(
        c["code"] for q in pkg["batches"][0]["queries"]
        for c in q["candidates"] if c["doc_id"] == "C"
    )
    assert b_code == c_code == mapping[3]


def test_conflict_chain_requires_multiple_tiers():
    # 同查询共同出现的不同分两两冲突：1-5、5-10 两条边 -> 最少 3 档
    queries = [
        QuerySpec("q1", (("A", 10), ("B", 5))),
        QuerySpec("q2", (("B", 5), ("C", 1))),
    ]
    scores, conflict = collect_scores_and_conflicts(
        [make_batch("b1", queries, ["A", "B", "C"], 1)]
    )
    assert conflict[5] == {1, 10}
    assert minimum_required_tiers(scores, conflict) == 3

    with pytest.raises(InsufficientTiersError) as exc_info:
        build_replay_package(
            [make_batch("b1", queries, ["A", "B", "C"], 1)], 2
        )
    assert exc_info.value.required == 3
    assert exc_info.value.available == 2


def test_conflict_graph_distinguishes_cooccurrence():
    # 1 与 10、5 与 10 冲突，但 1 与 5 从不共同出现，可同档 -> 最少 2 档
    queries = [
        QuerySpec("q1", (("A", 10), ("B", 1))),
        QuerySpec("q2", (("A", 10), ("C", 5))),
    ]
    scores, conflict = collect_scores_and_conflicts(
        [make_batch("b1", queries, ["A", "B", "C"], 1)]
    )
    assert minimum_required_tiers(scores, conflict) == 2
    pkg = build_replay_package(
        [make_batch("b1", queries, ["A", "B", "C"], 1)], 2
    )
    mapping = table_mapping(pkg)
    assert mapping[1] == mapping[5]
    assert mapping[10] > mapping[1]


def test_widest_tier_width_is_minimized():
    # 冲突边 (1,10)、(5,9)，分数 1,5,7,9,10
    queries = [
        QuerySpec("q1", (("A", 9), ("B", 5))),
        QuerySpec("q2", (("B", 7),)),
        QuerySpec("q3", (("D", 10), ("C", 1))),
    ]
    batches = [make_batch("b1", queries, ["A", "B", "C", "D"], 2)]
    scores, conflict = collect_scores_and_conflicts(batches)

    # 暴力枚举所有连续分段，求每个档数下的最小最宽档宽
    def brute_min_width(k):
        best = None
        for cuts in itertools.combinations(range(1, len(scores)), k - 1):
            bounds = (0,) + cuts + (len(scores),)
            groups = [
                (bounds[i], bounds[i + 1] - 1)
                for i in range(k)
            ]
            if any(
                scores[x] in conflict
                and conflict[scores[x]] & set(scores[l : r + 1])
                for l, r in groups
                for x in range(l, r + 1)
            ):
                continue  # 冲突分落入同档，方案非法
            width = max(scores[r] - scores[l] for l, r in groups)
            best = width if best is None else min(best, width)
        return best

    for k in range(2, 6):
        groups = plan_tiers(scores, conflict, k)
        got_width = max(scores[r] - scores[l] for l, r in groups)
        assert len(groups) <= k
        assert got_width == brute_min_width(k)


def test_more_tiers_never_widen_the_widest_tier():
    rng = random.Random(42)
    queries = [
        QuerySpec(
            f"q{i}",
            tuple(
                (f"D{j}", rng.randint(0, 20))
                for j in range(rng.randint(1, 8))
            ),
        )
        for i in range(12)
    ]
    docs = sorted({d for q in queries for d, _ in q.candidates})
    batches = [make_batch("b1", queries, docs, 3)]
    scores, conflict = collect_scores_and_conflicts(batches)
    required = minimum_required_tiers(scores, conflict)

    widths = []
    for k in range(required, required + 6):
        groups = plan_tiers(scores, conflict, k)
        widths.append(max(scores[r] - scores[l] for l, r in groups))
    assert widths == sorted(widths, reverse=True)  # 档数增加，最宽档不增


def test_single_distinct_score_uses_one_zero_width_tier():
    queries = [
        QuerySpec("q1", tuple((f"D{j}", 4) for j in range(4))),
    ]
    pkg = build_replay_package(
        [make_batch("b1", queries, [f"D{j}" for j in range(4)], 2)], 1
    )
    assert pkg["used_tiers"] == 1
    assert pkg["code_table"] == [
        {
            "code": 0,
            "min_score": 4,
            "max_score": 4,
            "width": 0,
            "distinct_score_count": 1,
            "scores": [4],
        }
    ]
    assert pkg["widest_tier_width"] == 0


def test_encoded_order_matches_original_for_every_query():
    rng = random.Random(7)
    docs = [f"D{j}" for j in range(10)]
    queries = []
    for i in range(20):
        chosen = rng.sample(docs, rng.randint(2, 10))
        queries.append(
            QuerySpec(
                f"q{i+1}",
                tuple((d, rng.randint(-5, 15)) for d in chosen),
            )
        )
    order = docs[:]
    rng.shuffle(order)
    batches = [make_batch("b1", queries, order, 4)]
    scores, conflict = collect_scores_and_conflicts(batches)
    required = minimum_required_tiers(scores, conflict)

    # 即便压到最少档数（同档并列最多），逐查询完整排序也必须一致
    pkg = build_replay_package(batches, required)
    mapping = table_mapping(pkg)
    for query, encoded in zip(queries, pkg["batches"][0]["queries"]):
        encoded_spec = QuerySpec(
            query.query_id,
            tuple((c["doc_id"], c["code"]) for c in encoded["candidates"]),
        )
        assert query_top_screen(
            query, order, len(query.candidates)
        ) == query_top_screen(
            encoded_spec, order, len(encoded_spec.candidates)
        )
        # 首屏档号与次序一致，且长度不超过首屏条数
        assert encoded["top_screen"] == query_top_screen(query, order, 4)
        # 码表覆盖全部候选分
        assert all(c["code"] == mapping[c["score"]] for c in encoded["candidates"])


def test_shared_code_table_across_batches_and_negative_scores():
    q1 = [QuerySpec("q1", (("A", -3), ("B", 0)))]
    q2 = [QuerySpec("q2", (("X", 0), ("Y", 5), ("Z", -3)))]
    b1 = make_batch("b1", q1, ["B", "A"], 1)
    b2 = make_batch("b2", q2, ["X", "Y", "Z"], 2)
    pkg = build_replay_package([b1, b2], 256)

    # 两批共用同一张码表：相同原分（-3、0）编码一致
    mapping = table_mapping(pkg)
    batch_maps = [
        {c["score"]: c["code"] for q in b["queries"] for c in q["candidates"]}
        for b in pkg["batches"]
    ]
    for score in (-3, 0):
        assert batch_maps[0][score] == batch_maps[1][score] == mapping[score]
    assert len(pkg["batches"]) == 2
    for item in pkg["batches"]:
        assert item["evidence_version"] == 2
        assert item["evidence_kind"] == "replacement"


def test_greedy_partition_respects_width_cap():
    scores = [1, 2, 3, 10, 11]
    conflict = {s: set() for s in scores}
    assert greedy_partition(scores, conflict, None) == [(0, 4)]
    assert greedy_partition(scores, conflict, 1) == [
        (0, 1), (2, 2), (3, 4)
    ]
    assert greedy_partition(scores, conflict, 0) == [
        (0, 0), (1, 1), (2, 2), (3, 3), (4, 4)
    ]


def test_randomized_against_bruteforce_tier_planning():
    """随机冲突图：最少档数与各档数下的最小最宽档宽，全量枚举对照。"""
    rng = random.Random(2026)
    for seed in range(40):
        n = rng.randint(1, 7)
        scores = sorted(rng.sample(range(-10, 25), n))
        conflict = {s: set() for s in scores}
        # 随机加冲突边（只在不同分之间）
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.35:
                    conflict[scores[i]].add(scores[j])
                    conflict[scores[j]].add(scores[i])

        def feasible(groups):
            for l, r in groups:
                members = set(scores[l : r + 1])
                for s in members:
                    if conflict[s] & members:
                        return False
            return True

        all_partitions: list[list[tuple[int, int]]] = []

        def enum_partitions(start, acc):
            if start == n:
                all_partitions.append(acc[:])
                return
            for end in range(start, n):
                acc.append((start, end))
                enum_partitions(end + 1, acc)
                acc.pop()

        enum_partitions(0, [])
        legal = [p for p in all_partitions if feasible(p)]
        assert legal  # 每分独立成档总是合法

        # 最少档数
        brute_min_tiers = min(len(p) for p in legal)
        assert minimum_required_tiers(scores, conflict) == brute_min_tiers

        # 每个可用档数下的最小最宽档宽
        for k in range(brute_min_tiers, n + 1):
            candidates = [p for p in legal if len(p) <= k]
            brute_width = min(
                max(scores[r] - scores[l] for l, r in p) for p in candidates
            )
            groups = plan_tiers(scores, conflict, k)
            got_width = max(scores[r] - scores[l] for l, r in groups)
            assert got_width == brute_width


def test_randomized_replay_equivalence_multi_batch():
    """随机多批场景：压到最少档数仍逐查询保持原分排序，并验证码表约束。"""
    rng = random.Random(99)
    for _ in range(30):
        batches = []
        for bid in range(rng.randint(1, 3)):
            docs = [f"D{j}" for j in range(rng.randint(2, 10))]
            order = docs[:]
            rng.shuffle(order)
            queries = []
            for qi in range(rng.randint(1, 8)):
                chosen = rng.sample(docs, rng.randint(1, len(docs)))
                queries.append(
                    QuerySpec(
                        f"b{bid}-q{qi}",
                        tuple((d, rng.randint(-8, 12)) for d in chosen),
                    )
                )
            batches.append(
                make_batch(
                    f"b{bid}", queries, order,
                    screen_size=rng.randint(1, len(docs)),
                )
            )
        scores, conflict = collect_scores_and_conflicts(batches)
        required = minimum_required_tiers(scores, conflict)
        pkg = build_replay_package(batches, required)

        mapping = table_mapping(pkg)
        # 单调与 0 起连续
        ordered_scores = sorted(mapping)
        for left, right in zip(ordered_scores, ordered_scores[1:]):
            assert mapping[right] >= mapping[left]
        assert sorted(set(mapping.values())) == list(range(pkg["used_tiers"]))

        for batch, spec in zip(pkg["batches"], batches):
            assert len(batch["queries"]) == len(spec.queries)
            for query, encoded in zip(spec.queries, batch["queries"]):
                encoded_spec = QuerySpec(
                    query.query_id,
                    tuple(
                        (c["doc_id"], c["code"]) for c in encoded["candidates"]
                    ),
                )
                full = query_top_screen(
                    query, spec.intake_order, len(query.candidates)
                )
                replayed = query_top_screen(
                    encoded_spec, spec.intake_order,
                    len(encoded_spec.candidates),
                )
                assert full == replayed
                assert encoded["top_screen"] == full[: spec.screen_size]
