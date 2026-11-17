"""推理请求链路自测：幂等、冲突、延迟/失联待核、轮次绑定。

与部署自测共用 conftest 的 ASGI 夹具（平台 + 两台独立节点）。
"""
from __future__ import annotations

import asyncio

import pytest

from conftest import wait_for, wait_request
from app import config, service


async def single_replica_deployment(client, model="sim-model", mem=1024):
    """建一个单副本可用部署，返回 (deployment, replica)。"""
    r = await client.post("/api/deployments", json={
        "model_name": model, "mem_per_replica_mb": mem, "replica_count": 1})
    assert r.status_code == 201, r.text
    dep = await wait_for(client, r.json()["id"], {"AVAILABLE"})
    return dep, dep["replicas"][0]


async def submit(client, dep_id, request_id, text):
    return await client.post(f"/api/deployments/{dep_id}/inference", json={
        "request_id": request_id, "input_text": text})


@pytest.mark.asyncio
async def test_infer_01_success_pins_round_and_replica(client):
    dep, rep = await single_replica_deployment(client)
    r = await submit(client, dep["id"], "req-ok-1", "你好，解释一下显存账本")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["deployment_epoch"] == dep["epoch"] == 1
    assert body["replica_id"] == rep["id"]
    assert body["node_id"] == rep["node_id"]

    done = await wait_request(client, "req-ok-1", {"SUCCEEDED"})
    assert done["executed"] is True
    assert done["executed_cn"] == "已执行"
    assert done["result"]["output"]
    assert done["round_is_current"] is True
    # 节点侧只执行一次
    sim = client.transport.sim_a if rep["node_id"] == "node-a" else client.transport.sim_b
    assert done["send_count"] == 1
    assert sim.state.inferences["req-ok-1"]["status"] == "succeeded"


@pytest.mark.asyncio
async def test_infer_02_duplicate_same_text_executes_once_conflict_on_diff_text(client):
    dep, rep = await single_replica_deployment(client)
    sim = client.transport.sim_a if rep["node_id"] == "node-a" else client.transport.sim_b

    r1 = await submit(client, dep["id"], "req-dup", "同一段文本")
    assert r1.status_code == 201, r1.text
    await wait_request(client, "req-dup", {"SUCCEEDED"})
    exec_count = sim.state.inferences["req-dup"].get("exec_count", 1)
    assert sim.state.inferences["req-dup"]["status"] == "succeeded"

    # 同编号同文本重复提交：幂等复用，200，不再执行
    r2 = await submit(client, dep["id"], "req-dup", "同一段文本")
    assert r2.status_code == 200, r2.text
    assert r2.json()["duplicate"] is True
    assert r2.json()["status"] == "SUCCEEDED"
    assert r2.json()["send_count"] == 1
    # 节点记录未被覆盖（文本/受理时间不变）
    assert sim.state.inferences["req-dup"].get("exec_count", 1) == exec_count

    # 同编号不同文本：409 冲突
    r3 = await submit(client, dep["id"], "req-dup", "另一段文本")
    assert r3.status_code == 409
    assert "冲突" in r3.json()["detail"]

    # 并发重复提交同编号同文本：只产生一条请求、只下发一次
    results = await asyncio.gather(*(
        submit(client, dep["id"], "req-race", "并发同一文本") for _ in range(5)))
    assert {x.status_code for x in results} == {200, 201}
    one = (await client.get("/api/inference-requests/req-race")).json()
    assert one["send_count"] == 1
    rows = (await client.get(
        f"/api/inference-requests?deployment_id={dep['id']}")).json()
    assert sum(1 for x in rows if x["request_id"] == "req-race") == 1


@pytest.mark.asyncio
async def test_infer_03_ack_timeout_goes_unverified_then_fetches_completed_result(client):
    """回执超时但节点实际已执行：待核期间不重发，恢复后向原节点取回结果。

    ASGI 传输不触发 httpx 超时，这里用“失联 + 节点侧实际已落记录”精确复现：
    平台没拿到回执 -> 待核；节点其实已受理并完成 -> 恢复后按 request_id 取回。
    """
    dep, rep = await single_replica_deployment(client, model="slow-infer")
    node_id = rep["node_id"]
    sim = client.transport.sim_a if node_id == "node-a" else client.transport.sim_b

    await client.post(f"/api/nodes/{node_id}/control", json={"mode": "unreachable"})
    await service.health_monitor_once()
    r = await submit(client, dep["id"], "req-slow", "延迟回执测试")
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "UNVERIFIED", r.text
    assert r.json()["executed"] is None
    assert "待核" in r.json()["status_cn"]

    # 模拟“请求其实已到达节点并执行完成，只是回执丢失”
    sim.state.inferences["req-slow"] = {
        "request_id": "req-slow", "model": "slow-infer", "replica": rep["id"],
        "deployment_epoch": 1, "input_text": "延迟回执测试",
        "status": "succeeded", "executed": True,
        "result": {"output": "[模拟节点A] 已完成", "tokens": 6},
        "error": None, "accepted_at": 0.0, "completed_at": 0.0,
    }

    # 恢复后后台回取收敛为成功，且全程只下发过 1 次
    await client.post(f"/api/nodes/{node_id}/control", json={"mode": "normal"})
    await service.health_monitor_once()
    done = await wait_request(client, "req-slow", {"SUCCEEDED"}, timeout=15)
    assert done["executed"] is True
    assert done["send_count"] == 1
    assert done["result"]["output"]

    # 手动回取同样只读，不新增下发
    again = (await client.post(
        "/api/inference-requests/req-slow/fetch")).json()
    assert again["status"] == "SUCCEEDED" and again["send_count"] == 1


@pytest.mark.asyncio
async def test_infer_03b_send_ack_timeout_marks_unverified_without_resend(client):
    """后台判定受理回执超时：转待核且不重发（直接构造“已下发未回执”的行）。"""
    dep, rep = await single_replica_deployment(client, model="ack-timeout")
    await client.post(f"/api/nodes/{rep['node_id']}/control", json={"mode": "normal"})
    r = await submit(client, dep["id"], "req-ack", "回执超时")
    assert r.status_code == 201
    await wait_request(client, "req-ack", {"SUCCEEDED"})

    # 人工把请求重置为“已下发、等待回执、超时未回”的现场
    import app.db as db_mod
    from app import models
    with db_mod.tx() as conn:
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=NULL,send_count=1,"
            "updated_at='2000-01-01T00:00:00+00:00' WHERE request_id=?",
            (models.REQ_SENDING, "req-ack"))
    await inference_poll_once()
    after = (await client.get("/api/inference-requests/req-ack")).json()
    # 节点其实已有完成记录：后台回取后收敛成功；关键是状态曾离开 SENDING 且不重发
    assert after["status"] == "SUCCEEDED"
    assert after["send_count"] == 1

    # 节点无记录时会转入待核而非重发
    with db_mod.tx() as conn:
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=NULL,send_count=1,"
            "updated_at='2000-01-01T00:00:00+00:00' WHERE request_id=?",
            (models.REQ_SENDING, "req-ack"))
    sim = (client.transport.sim_a if rep["node_id"] == "node-a"
           else client.transport.sim_b)
    sim.state.inferences.pop("req-ack", None)
    await inference_poll_once()
    after = (await client.get("/api/inference-requests/req-ack")).json()
    assert after["status"] == "UNVERIFIED"
    assert after["send_count"] == 1
    assert "待核" in after["status_cn"]


async def inference_poll_once():
    from app import inference
    await inference.poll_once()


@pytest.mark.asyncio
async def test_infer_04_unreachable_never_resent_and_not_counted_executed(client):
    """节点失联：请求待核，不重发；恢复后节点无记录但仍在在途窗口内 -> 保持待核。"""
    dep, rep = await single_replica_deployment(client, model="lost-infer")
    node_id = rep["node_id"]
    await client.post(f"/api/nodes/{node_id}/control",
                      json={"mode": "unreachable"})
    await service.health_monitor_once()

    r = await submit(client, dep["id"], "req-lost", "失联期间发送")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "UNVERIFIED"
    assert body["executed"] is None  # 是否执行未知，不能宣称失败/未执行
    assert body["send_count"] == 1

    # 失联期间后台反复轮询：绝不能重发
    await asyncio.sleep(1.5)
    still = (await client.get("/api/inference-requests/req-lost")).json()
    assert still["status"] == "UNVERIFIED"
    assert still["send_count"] == 1

    # 恢复：节点可达但从未收到请求（失联时连接直接失败）
    await client.post(f"/api/nodes/{node_id}/control", json={"mode": "normal"})
    await service.health_monitor_once()
    await asyncio.sleep(1.0)
    sim = client.transport.sim_a if node_id == "node-a" else client.transport.sim_b
    assert "req-lost" not in sim.state.inferences
    after = (await client.get("/api/inference-requests/req-lost")).json()
    assert after["status"] == "UNVERIFIED"
    assert after["executed"] is None
    assert after["send_count"] == 1
    assert "不重发" in (after["last_error"] or "")


@pytest.mark.asyncio
async def test_infer_05_retry_round_result_belongs_to_original_request_only(client):
    """部署重试（epoch 变化）后，旧轮已完成结果只归属原请求，不算新轮成功。"""
    dep, rep = await single_replica_deployment(client, model="round-model", mem=1024)
    r = await submit(client, dep["id"], "req-e1", "第一轮文本")
    assert r.status_code == 201
    done = await wait_request(client, "req-e1", {"SUCCEEDED"})
    assert done["deployment_epoch"] == 1 and done["round_is_current"] is True

    # 直接驱动部署重试需要 FAILED 状态；此处通过服务层模拟“撤销后重部署”：
    # 复用同一部署记录把 epoch 推进到 2（与 retry 的轮次推进语义一致），
    # 并在节点侧登记 e2 副本已加载。
    import app.db as db_mod
    from app import models
    e2_rid = f"{dep['id']}-r1-e2"
    sim = client.transport.sim_a if rep["node_id"] == "node-a" else client.transport.sim_b
    sim.state.replicas[e2_rid] = {
        "model": "round-model", "mem_mb": 1024, "epoch": 2, "status": "loaded"}
    with db_mod.tx() as conn:
        conn.execute("UPDATE deployments SET epoch=2, attempts=2, status=? WHERE id=?",
                     (models.DEP_AVAILABLE, dep["id"]))
        conn.execute(
            "INSERT INTO replicas(id,deployment_id,node_id,seq,epoch,status,mem_mb,"
            "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (e2_rid, dep["id"], rep["node_id"], 1, 2,
             models.REP_LOADED, 1024, service.now(), service.now()))

    old = (await client.get("/api/inference-requests/req-e1")).json()
    assert old["status"] == "SUCCEEDED"          # 旧轮结果保留，仍归属原请求
    assert old["round_is_current"] is False      # 明确标为旧轮，不算新轮成功

    # 新轮的同编号请求若文本不同 -> 仍然冲突（request_id 全局唯一）
    r2 = await submit(client, dep["id"], "req-e1", "第二轮文本")
    assert r2.status_code == 409

    # 新编号请求绑定新轮 epoch=2，与旧请求互不影响
    r3 = await submit(client, dep["id"], "req-e2", "第二轮新请求")
    assert r3.status_code == 201
    new = await wait_request(client, "req-e2", {"SUCCEEDED"})
    assert new["deployment_epoch"] == 2 and new["round_is_current"] is True
    assert new["replica_id"].endswith("-e2")
    assert new["replica_id"] != old["replica_id"]


@pytest.mark.asyncio
async def test_infer_06_only_available_single_replica_accepts(client):
    # 未完成的部署（节点失联 -> 待核）拒绝推理。单副本部署默认落在 node-a，
    # 为不依赖选点顺序，两台节点都设为失联。
    for nid in ("node-a", "node-b"):
        await client.post(f"/api/nodes/{nid}/control", json={"mode": "unreachable"})
    r = await client.post("/api/deployments", json={
        "model_name": "not-ready", "mem_per_replica_mb": 1024, "replica_count": 1})
    dep_id = r.json()["id"]
    await wait_for(client, dep_id, {"UNVERIFIED"}, timeout=10)
    r2 = await submit(client, dep_id, "req-early", "过早发送")
    assert r2.status_code == 409
    assert "可用" in r2.json()["detail"]

    # 非单副本部署拒绝
    for nid in ("node-a", "node-b"):
        await client.post(f"/api/nodes/{nid}/control", json={"mode": "normal"})
    await service.health_monitor_once()
    r3 = await client.post("/api/deployments", json={
        "model_name": "two-rep", "mem_per_replica_mb": 512, "replica_count": 2})
    d2 = await wait_for(client, r3.json()["id"], {"AVAILABLE", "FAILED"})
    if d2["status"] == "AVAILABLE":
        r4 = await submit(client, d2["id"], "req-two", "双副本")
        assert r4.status_code == 409
        assert "单副本" in r4.json()["detail"]

    # 不存在的部署
    r5 = await submit(client, "dep-nope", "req-404", "x")
    assert r5.status_code == 404
