"""只读回放打包：跨批共用一张码表的分数编码与分档优化。

检索组要把查过台账的旧查询送进档位有限的回放机。本模块不写库，只把
1~3 个批次的候选原分（整数分）编码成从 0 起的连续整数码，并给出分档
方案与逐查询转换结果。

编码约束（全部批次共用同一张码表）：

* 同分同码：同一个原分无论出现在哪个批次、哪次查询，编码一致；
* 单调不降：原分越高，编码不得越低（同档内允许并列同码）；
* 首屏一致：编码后按各批生效的入库顺序处理同分，每次查询首屏的档号
  与次序必须与用原分时完全一致。

第三条等价于：**同一次查询里共同出现过的两个不同原分不能同档**。
证明：对任意查询的两个候选 x/y——同分则同码，同分先后都由入库顺序
决定；不同分则它们在该查询共同出现，被约束拆到不同档，而码随原分
单调，故编码前后的比较结果完全一致，整体排序与首屏自然一致。

分档优化：档为按原分排序后的连续区间，档宽 = 档内最高原分 - 最低
原分。在档数不超过 ``available_tiers`` 的前提下，让最宽的一档尽可能
窄（对可行档宽做二分，配合贪心分段）；若满足首屏一致性所需的最少
档数已超过可用档数，抛出 :class:`InsufficientTiersError` 并给出最少
所需档数。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .ranking import QuerySpec, query_top_screen


class ReplayError(ValueError):
    """回放打包输入不满足前提。"""


class InsufficientTiersError(ReplayError):
    """可用档数少于满足首屏一致性所需的最少档数。"""

    def __init__(self, required: int, available: int) -> None:
        self.required = required
        self.available = available
        super().__init__(
            f"可用档数 {available} 档不足，满足首屏一致性最少需要 {required} 档"
        )


@dataclass(frozen=True)
class ReplayBatch:
    """一个已查过台账（生效证据为 v2 replacement）批次的打包输入。"""

    batch_id: str
    screen_size: int
    queries: list[QuerySpec]
    intake_order: list[str]
    evidence_version: int
    evidence_kind: str


# --------------------------------------------------------------------------- #
# 冲突图：同一次查询内共同出现的不同原分两两冲突，冲突对不得同档
# --------------------------------------------------------------------------- #
def collect_scores_and_conflicts(
    batches: list[ReplayBatch],
) -> tuple[list[int], dict[int, set[int]]]:
    """收集全部批次的去重原分（升序）与分数冲突图。"""
    scores: set[int] = set()
    conflict: dict[int, set[int]] = {}
    for batch in batches:
        for query in batch.queries:
            distinct = {score for _, score in query.candidates}
            scores.update(distinct)
            for score in distinct:
                conflict.setdefault(score, set())
            ordered = list(distinct)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    left, right = ordered[i], ordered[j]
                    conflict[left].add(right)
                    conflict[right].add(left)
    return sorted(scores), conflict


def greedy_partition(
    scores: list[int],
    conflict: dict[int, set[int]],
    max_width: int | None,
) -> list[tuple[int, int]]:
    """按升序把原分贪心切成连续区间（档），返回 [(左端下标, 右端下标)]。

    从最左侧原分起尽量向右扩档，遇到以下任一情况即闭档、另开新档：

    * 新原分与档内某个原分在某次查询共同出现过（冲突约束）；
    * 加入后档宽（最高原分 - 最低原分）超过 ``max_width``。

    两类约束对区间右端点都是单调的（[l..r] 不可行则 [l..r+1] 也不可行），
    所以贪心取到每个左端点下的最大可行右端点，所得档数即最少档数。
    ``max_width=None`` 表示只受冲突约束。
    """
    if not scores:
        return []
    groups: list[tuple[int, int]] = []
    start = 0
    blocked: set[int] = set()  # 当前档内已落位原分的全部冲突分
    for i, score in enumerate(scores):
        width_ok = max_width is None or score - scores[start] <= max_width
        if i > start and (not width_ok or score in blocked):
            groups.append((start, i - 1))
            start = i
            blocked = set()
        blocked |= conflict.get(score, set())
    groups.append((start, len(scores) - 1))
    return groups


def minimum_required_tiers(
    scores: list[int], conflict: dict[int, set[int]]
) -> int:
    """满足首屏一致性（冲突不同档）所需的最少档数。"""
    return len(greedy_partition(scores, conflict, None))


def plan_tiers(
    scores: list[int],
    conflict: dict[int, set[int]],
    available_tiers: int,
) -> list[tuple[int, int]]:
    """在可用档数内求使最宽档尽可能窄的连续分档，返回下标区间列表。"""
    required = minimum_required_tiers(scores, conflict)
    if required > available_tiers:
        raise InsufficientTiersError(required, available_tiers)

    # 二分最小可行档宽：width=w 可行当且仅当贪心分档数 <= 可用档数。
    # 上界取全距：此时只按冲突闭档，档数恰为最少所需档数，必然可行。
    low, high = 0, scores[-1] - scores[0]
    while low < high:
        mid = (low + high) // 2
        if len(greedy_partition(scores, conflict, mid)) <= available_tiers:
            high = mid
        else:
            low = mid + 1
    return greedy_partition(scores, conflict, low)


# --------------------------------------------------------------------------- #
# 打包主流程
# --------------------------------------------------------------------------- #
def build_replay_package(
    batches: list[ReplayBatch], available_tiers: int
) -> dict:
    """构建只读回放包（不落库）。

    档数不足时抛 :class:`InsufficientTiersError`；编码前后的逐查询完整
    排序若不一致（理论上冲突约束已排除，属防御性自检），抛
    :class:`AssertionError`。
    """
    if not batches:
        raise ReplayError("至少需要一个批次才能打包")
    scores, conflict = collect_scores_and_conflicts(batches)
    if not scores:
        raise ReplayError("批次中没有任何候选分数，无法编码")

    required = minimum_required_tiers(scores, conflict)
    if required > available_tiers:
        raise InsufficientTiersError(required, available_tiers)

    index_groups = plan_tiers(scores, conflict, available_tiers)

    score_to_code: dict[int, int] = {}
    code_table: list[dict] = []
    for code, (left, right) in enumerate(index_groups):
        group_scores = scores[left : right + 1]
        for score in group_scores:
            score_to_code[score] = code
        code_table.append(
            {
                "code": code,
                "min_score": group_scores[0],
                "max_score": group_scores[-1],
                "width": group_scores[-1] - group_scores[0],
                "distinct_score_count": len(group_scores),
                "scores": group_scores,
            }
        )

    _verify_code_invariants(scores, score_to_code, len(code_table))

    payload_batches = [
        _encode_batch(batch, score_to_code) for batch in batches
    ]
    return {
        "read_only": True,
        "available_tiers": available_tiers,
        "used_tiers": len(code_table),
        "minimum_required_tiers": required,
        "widest_tier_width": max(item["width"] for item in code_table),
        "code_table": code_table,
        "batches": payload_batches,
    }


def _verify_code_invariants(
    scores: list[int], score_to_code: dict[int, int], used_tiers: int
) -> None:
    """码表硬性约束自检：0 起连续、同分同码、原分升码不降。"""
    expected_codes = set(range(used_tiers))
    if set(score_to_code.values()) != expected_codes:
        raise AssertionError("编码不是从 0 起的连续整数")
    previous = scores[0]
    for score in scores[1:]:
        if score_to_code[score] < score_to_code[previous]:
            raise AssertionError("原分升高但编码降低，违反单调性")
        previous = score


def _encode_batch(
    batch: ReplayBatch, score_to_code: dict[int, int]
) -> dict:
    """转换单批候选，并逐查询复核编码前后首屏档号与次序完全一致。"""
    query_payloads: list[dict] = []
    for query in batch.queries:
        converted = [
            {
                "doc_id": doc,
                "score": score,
                "code": score_to_code[score],
            }
            for doc, score in query.candidates
        ]
        encoded_query = QuerySpec(
            query_id=query.query_id,
            candidates=tuple(
                (doc, score_to_code[score]) for doc, score in query.candidates
            ),
        )
        # 完整排序（不只是首屏）逐一对照，次序也必须一致
        original_order = query_top_screen(
            query, batch.intake_order, len(query.candidates)
        )
        encoded_order = query_top_screen(
            encoded_query, batch.intake_order, len(encoded_query.candidates)
        )
        if original_order != encoded_order:
            raise AssertionError(
                f"批次 {batch.batch_id} 查询 {query.query_id} 编码前后排序不一致: "
                f"{original_order} != {encoded_order}"
            )
        top_screen = original_order[: batch.screen_size]
        query_payloads.append(
            {
                "query_id": query.query_id,
                "candidates": converted,
                "top_screen": top_screen,
            }
        )

    return {
        "batch_id": batch.batch_id,
        "screen_size": batch.screen_size,
        "evidence_version": batch.evidence_version,
        "evidence_kind": batch.evidence_kind,
        "intake_order": list(batch.intake_order),
        "queries": query_payloads,
    }
