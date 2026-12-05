"""回放打包 API 端到端自测：版号门槛、档数不足、只读与码表一致性。"""
from __future__ import annotations

import importlib
import os
import tempfile

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch):
    tmpdir = tempfile.mkdtemp()
    db_path = os.path.join(tmpdir, "test.db")
    monkeypatch.setenv("ARCHIVE_DB_PATH", db_path)
    import app.main as main
    importlib.reload(main)  # 让模块级连接指向临时库
    with TestClient(main.app) as c:
        yield c, main, db_path


SAMPLE = {
    "screen_size": 2,
    "branch_doc_ids": ["A", "B"],
    "queries": [
        {"query_id": "q1", "candidates": [
            {"doc_id": "A", "score": 9},
            {"doc_id": "C", "score": 9},
            {"doc_id": "B", "score": 5}]},
        {"query_id": "q2", "candidates": [
            {"doc_id": "B", "score": 7},
            {"doc_id": "C", "score": 7},
            {"doc_id": "D", "score": 7}]},
        {"query_id": "q3", "candidates": [
            {"doc_id": "D", "score": 10},
            {"doc_id": "C", "score": 1}]}
    ],
}
ORDER = ["D", "C", "B", "A"]


def make_replaced_batch(c, order=ORDER):
    batch_id = c.post("/batches", json=SAMPLE).json()["batch_id"]
    resp = c.post(
        f"/batches/{batch_id}/replacement",
        json={"intake_order": order, "source": "台账2026"},
    )
    assert resp.status_code == 200
    return batch_id


def table_counts(main):
    conn = main._conn
    return {
        table: conn.execute(
            f"SELECT COUNT(*) AS n FROM {table}"
        ).fetchone()["n"]
        for table in (
            "batches", "queries", "evidence", "computations",
            "replacement_attempts",
        )
    }


def test_replay_package_happy_path(client):
    c, main, _ = client
    batch_id = make_replaced_batch(c)
    before = table_counts(main)

    resp = c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 256},
    )
    assert resp.status_code == 200
    pkg = resp.json()
    assert pkg["read_only"] is True
    assert pkg["used_tiers"] <= 256

    # 码表：0 起连续、每档宽度与声明一致
    table = pkg["code_table"]
    assert [t["code"] for t in table] == list(range(len(table)))
    for tier in table:
        assert tier["width"] == tier["max_score"] - tier["min_score"]
        assert tier["scores"] == sorted(tier["scores"])
    assert pkg["widest_tier_width"] == max(t["width"] for t in table)

    batch = pkg["batches"][0]
    assert batch["batch_id"] == batch_id
    assert batch["screen_size"] == 2            # 各批首屏条数
    assert batch["evidence_version"] == 2      # 证据版号
    assert batch["evidence_kind"] == "replacement"
    assert batch["intake_order"] == ORDER      # 生效入库顺序

    # 逐查询编号与转换后的候选（保留原分，附编码）
    qids = [q["query_id"] for q in batch["queries"]]
    assert qids == ["q1", "q2", "q3"]
    mapping = {
        score: tier["code"]
        for tier in table for score in tier["scores"]
    }
    for query in batch["queries"]:
        for cand in query["candidates"]:
            assert cand["code"] == mapping[cand["score"]]
        assert len(query["top_screen"]) <= 2

    # 只读：所有表行数不变
    assert table_counts(main) == before


def test_encoded_top_screen_matches_original_simulation(client):
    c, main, _ = client
    batch_id = make_replaced_batch(c)
    pkg = c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 256},
    ).json()

    from app.db import load_queries
    from app.ranking import query_top_screen

    queries = load_queries(main._conn, batch_id)
    batch = pkg["batches"][0]
    mapping = {
        score: tier["code"]
        for tier in pkg["code_table"] for score in tier["scores"]
    }
    for query, encoded in zip(queries, batch["queries"]):
        # 原分排序 vs 编码排序，完整次序必须一致
        original = query_top_screen(query, ORDER, len(query.candidates))
        from app.ranking import QuerySpec
        encoded_spec = QuerySpec(
            query.query_id,
            tuple((x["doc_id"], x["code"]) for x in encoded["candidates"]),
        )
        replayed = query_top_screen(
            encoded_spec, ORDER, len(encoded_spec.candidates)
        )
        assert original == replayed
        assert encoded["top_screen"] == original[:2]
        assert mapping  # 码表覆盖检查在打包内已完成，这里确保映射非空


def test_not_yet_replaced_batch_is_rejected(client):
    c, main, _ = client
    batch_id = c.post("/batches", json=SAMPLE).json()["batch_id"]  # 仍 v1
    before = table_counts(main)

    resp = c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 4},
    )
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["accepted"] is False
    assert detail["blocked_batches"] == [
        {
            "batch_id": batch_id,
            "version": 1,
            "kind": "original",
            "reason": "尚未换报：生效证据仍为 v1 original，入库顺序未知",
        }
    ]
    assert table_counts(main) == before  # 退回不写任何数据


def test_superseded_version_batch_is_rejected(client):
    c, main, _ = client
    batch_id = make_replaced_batch(c)
    # 再次换报：生效版号变为 v3（台账换报版本已被覆盖）
    second = c.post(
        f"/batches/{batch_id}/replacement",
        json={"intake_order": ["A", "B", "C", "D"], "source": "台账2027"},
    )
    assert second.status_code == 200
    assert second.json()["effective_evidence"]["version"] == 3

    resp = c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 4},
    )
    assert resp.status_code == 409
    blocked = resp.json()["detail"]["blocked_batches"]
    assert len(blocked) == 1
    assert blocked[0]["batch_id"] == batch_id
    assert blocked[0]["version"] == 3
    assert "已换版" in blocked[0]["reason"]


def test_mixed_batches_entire_package_rolled_back(client):
    c, main, _ = client
    good = make_replaced_batch(c)
    bad = c.post("/batches", json=SAMPLE).json()["batch_id"]  # v1 未换报
    before = table_counts(main)

    resp = c.post(
        "/replay-packages",
        json={"batch_ids": [good, bad], "available_tiers": 4},
    )
    assert resp.status_code == 409
    blocked = resp.json()["detail"]["blocked_batches"]
    assert [b["batch_id"] for b in blocked] == [bad]
    assert all(b["batch_id"] != good for b in blocked)
    assert table_counts(main) == before


def test_insufficient_tiers_reports_minimum_required(client):
    c, main, _ = client
    # 单次查询 14 个档号各持不同分 -> 全部两两冲突，最少需要 14 档
    big = {
        "screen_size": 3,
        "branch_doc_ids": ["D0"],
        "queries": [
            {"query_id": "q1", "candidates": [
                {"doc_id": f"D{i}", "score": i} for i in range(14)
            ]}
        ],
    }
    batch_id = c.post("/batches", json=big).json()["batch_id"]
    order = [f"D{i}" for i in range(13, -1, -1)]
    assert c.post(
        f"/batches/{batch_id}/replacement",
        json={"intake_order": order},
    ).status_code == 200

    resp = c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 1},
    )
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["minimum_required_tiers"] == 14
    assert detail["available_tiers"] == 1

    # 给到足够档数即可正常出包
    ok = c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 14},
    )
    assert ok.status_code == 200
    assert ok.json()["minimum_required_tiers"] == 14


def test_shared_code_table_across_three_batches(client):
    c, _, _ = client
    ids = [make_replaced_batch(c) for _ in range(3)]
    resp = c.post(
        "/replay-packages",
        json={"batch_ids": ids, "available_tiers": 8},
    )
    assert resp.status_code == 200
    pkg = resp.json()
    assert [b["batch_id"] for b in pkg["batches"]] == ids

    mapping = {
        score: tier["code"]
        for tier in pkg["code_table"] for score in tier["scores"]
    }
    # 三批相同原分必须同码（共用码表）
    for batch in pkg["batches"]:
        for query in batch["queries"]:
            for cand in query["candidates"]:
                assert cand["code"] == mapping[cand["score"]]


def test_validation_errors_and_unknown_batch(client):
    c, _, _ = client
    batch_id = make_replaced_batch(c)

    # 空批号列表
    assert c.post(
        "/replay-packages",
        json={"batch_ids": [], "available_tiers": 4},
    ).status_code == 422
    # 超过 3 个批号
    assert c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id] * 4, "available_tiers": 4},
    ).status_code == 422
    # 批号重复
    assert c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id, batch_id], "available_tiers": 4},
    ).status_code == 422
    # 档数越界
    assert c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 0},
    ).status_code == 422
    assert c.post(
        "/replay-packages",
        json={"batch_ids": [batch_id], "available_tiers": 257},
    ).status_code == 422
    # 未知批号 -> 404
    assert c.post(
        "/replay-packages",
        json={"batch_ids": ["nope"], "available_tiers": 4},
    ).status_code == 404
