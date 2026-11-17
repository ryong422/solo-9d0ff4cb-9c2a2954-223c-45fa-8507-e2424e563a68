"""单副本模拟推理请求编排。

核心约束（对应值班需求）：
1. 平台在受理时**固定部署轮次（deployment_epoch）与副本（replica）**，后续所有
   下发/回取都只针对该轮该副本，绝不再选别的副本。
2. request_id 全局唯一；同编号同文本重复提交复用同一条请求（节点只执行一次），
   同编号不同文本返回 409。
3. 仅 AVAILABLE 的**单副本**部署、且该轮副本为 LOADED 才能发送。
4. 节点先落 request_id 受理记录再异步执行，所以“回执超时/节点失联”时请求
   仍可能在途：此时转 UNVERIFIED 待核，**只回取、不重发**。恢复后按 request_id
   向原节点取回已完成结果；在节点可达且明确无记录但仍在在途窗口内时，同样
   保持待核、不重发。只有超过在途窗口且节点始终无记录，才判定“未执行”。
5. 旧轮结果只归属原请求：请求行保存固定轮次与副本，部署重试/副本撤销后
   不会改投新轮；界面同时展示“是否当前轮次”，不会把旧轮结果算作新轮成功。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from . import config, db, models, node_client, service


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _seconds_since(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(ts)).total_seconds()
    except ValueError:
        return None


def _log(conn, request_id: str, event_type: str, detail: str,
         dep_id: str | None = None, node_id: str | None = None) -> None:
    conn.execute(
        "INSERT INTO events(deployment_id,replica_id,node_id,event_type,detail,created_at) "
        "VALUES(?,?,?,?,?,?)",
        (dep_id, None, node_id, event_type, f"[{request_id}] {detail}", now()),
    )


def _public(row) -> dict[str, Any]:
    d = dict(row)
    d["status_cn"] = models.REQ_STATUS_CN[d["status"]]
    d["badge"] = models.REQ_BADGE[d["status"]]
    d["executed"] = None if d["executed"] is None else bool(d["executed"])
    d["executed_cn"] = models.EXECUTED_CN[d["executed"]]
    try:
        d["result"] = json.loads(d["result"]) if d["result"] else None
    except (TypeError, ValueError):
        pass
    dep = db.query_one("SELECT model_name, epoch, status FROM deployments WHERE id=?",
                       (d["deployment_id"],))
    if dep:
        d["model_name"] = dep["model_name"]
        d["current_deployment_epoch"] = dep["epoch"]
        d["deployment_status"] = dep["status"]
        d["round_is_current"] = dep["epoch"] == d["deployment_epoch"]
    node = config.NODE_MAP.get(d["node_id"])
    d["node_name"] = node.name if node else d["node_id"]
    return d


# ---------------------------------------------------------------- 受理
def create_request(request_id: str, deployment_id: str, input_text: str) -> tuple[dict, bool]:
    """受理推理请求。返回 (公开视图, 是否本次新建)。同编号同文本只受理一次。"""
    request_id = request_id.strip()
    if not request_id:
        raise HTTPException(400, "请求编号不能为空")
    if len(request_id) > 64:
        raise HTTPException(400, "请求编号最长 64 字符")
    input_text = input_text.strip()
    if not input_text:
        raise HTTPException(400, "输入文本不能为空")

    with db.tx() as conn:
        dep = conn.execute("SELECT * FROM deployments WHERE id=?", (deployment_id,)).fetchone()
        if not dep:
            raise HTTPException(404, "部署不存在")

        existing = conn.execute(
            "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if existing:
            if existing["input_text"] != input_text:
                raise HTTPException(
                    409, "请求编号冲突：该编号已受理不同输入文本，请换用新编号"
                )
            if existing["deployment_id"] != deployment_id:
                raise HTTPException(409, "请求编号冲突：该编号已绑定其他部署")
            # 同编号同文本：幂等返回既有请求，不重复执行
            _log(conn, request_id, "INFER_IDEMPOTENT",
                 f"重复提交命中既有请求（状态={models.REQ_STATUS_CN[existing['status']]}），"
                 "不再执行", deployment_id)
            return _public(existing), False

        if dep["status"] != models.DEP_AVAILABLE:
            raise HTTPException(
                409,
                f"部署当前状态为 {models.DEP_STATUS_CN[dep['status']]}，"
                "仅可用部署接受推理请求",
            )
        if dep["replica_count"] != 1:
            raise HTTPException(
                409, "仅单副本部署接受推理请求；多副本部署请另行提交单副本部署"
            )
        replica = conn.execute(
            "SELECT * FROM replicas WHERE deployment_id=? AND epoch=? AND status=? "
            "ORDER BY seq LIMIT 1",
            (deployment_id, dep["epoch"], models.REP_LOADED),
        ).fetchone()
        if not replica:
            raise HTTPException(409, "当前轮次没有已确认加载的单副本可用")

        ts = now()
        # 受理即固定轮次与副本：后续绝不再改动这两列
        conn.execute(
            "INSERT INTO inference_requests(request_id,deployment_id,deployment_epoch,"
            "replica_id,node_id,input_text,status,executed,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (request_id, deployment_id, dep["epoch"], replica["id"], replica["node_id"],
             input_text, models.REQ_SENDING, None, ts, ts),
        )
        row = conn.execute(
            "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        _log(conn, request_id, "INFER_ACCEPT",
             f"受理推理：部署 {deployment_id} 固定 epoch={dep['epoch']}、"
             f"副本 {replica['id']}（{replica['node_id']}）", deployment_id, replica["node_id"])
        return _public(row), True


# ---------------------------------------------------------------- 下发
async def send_request(request_id: str) -> dict:
    """首次下发。节点侧按 request_id 幂等（重复请求只执行一次）。"""
    req = db.query_one("SELECT * FROM inference_requests WHERE request_id=?", (request_id,))
    if not req:
        raise HTTPException(404, "推理请求不存在")
    if req["status"] != models.REQ_SENDING:
        return _public(req)

    node = config.NODE_MAP[req["node_id"]]
    dep = db.query_one("SELECT model_name FROM deployments WHERE id=?", (req["deployment_id"],))
    with db.tx() as conn:
        # 原子抢占本次下发：只有从未下发过（send_started=0）的请求能进入发送，
        # 避免重复提交/后台恢复同时触发两次下发。
        claimed = conn.execute(
            "UPDATE inference_requests SET send_started=1,send_count=send_count+1,"
            "updated_at=? WHERE request_id=? AND status=? AND send_started=0",
            (now(), request_id, models.REQ_SENDING),
        ).rowcount
        if not claimed:
            return _public(conn.execute(
                "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
            ).fetchone())
        send_no = conn.execute(
            "SELECT send_count FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()["send_count"]
        _log(conn, request_id, "INFER_SEND",
             f"向 {node.name} 下发推理（固定 epoch={req['deployment_epoch']}，"
             f"副本 {req['replica_id']}，第 {send_no} 次）",
             req["deployment_id"], node.node_id)

    result = await node_client.infer(
        node.base_url, dep["model_name"], req["replica_id"], req["deployment_epoch"],
        request_id, req["input_text"],
    )

    with db.tx() as conn:
        cur = conn.execute(
            "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if cur["status"] != models.REQ_SENDING:
            return _public(cur)
        if result.ok:
            data = result.data or {}
            _apply_node_record(conn, cur, data)
            _refresh_node(node.node_id, True)
        elif result.transport_failed:
            # 回执超时/失联：请求仍可能在途 -> 待核，不重发
            conn.execute(
                "UPDATE inference_requests SET status=?,executed=NULL,last_error=?,"
                "unverified_at=?,updated_at=? WHERE request_id=?",
                (models.REQ_UNVERIFIED, result.error or "回执超时，是否执行未知",
                 now(), now(), request_id),
            )
            _log(conn, request_id, "INFER_UNVERIFIED",
                 f"{result.error}；待核，恢复后向原节点回取，不重发",
                 cur["deployment_id"], node.node_id)
            _refresh_node(node.node_id, False, result.error)
        else:
            detail = (result.data or {}).get("detail") if isinstance(result.data, dict) else None
            if result.status_code == 409:
                # 节点已有同编号不同文本记录：明确冲突且未执行本次文本
                conn.execute(
                    "UPDATE inference_requests SET status=?,executed=?,last_error=?,"
                    "updated_at=? WHERE request_id=?",
                    (models.REQ_FAILED, False, detail or "节点侧 request_id 冲突",
                     now(), request_id),
                )
                _log(conn, request_id, "INFER_CONFLICT",
                     detail or "节点已有同编号不同文本记录，拒绝执行",
                     cur["deployment_id"], node.node_id)
            else:
                conn.execute(
                    "UPDATE inference_requests SET status=?,executed=?,last_error=?,"
                    "updated_at=? WHERE request_id=?",
                    (models.REQ_FAILED, False, detail or result.error or "节点拒绝推理",
                     now(), request_id),
                )
                _log(conn, request_id, "INFER_REJECTED",
                     result.error or "节点拒绝推理", cur["deployment_id"], node.node_id)
            _refresh_node(node.node_id, True)
        row = conn.execute(
            "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()
    return _public(row)


def _refresh_node(node_id: str, online: bool, detail: str = "在线") -> None:
    """推理调用顺带刷新节点在线态（只改内存态，不嵌套事务）。"""
    if online:
        service.mark_node_online(node_id)
    else:
        service.mark_node_lost(node_id, detail)


def _apply_node_record(conn, req, data: dict) -> None:
    """把节点回执/回取记录收敛到平台请求状态。"""
    rid = req["request_id"]
    node_status = data.get("status")
    node_round = data.get("deployment_epoch")
    # 轮次校验：节点记录轮次必须与受理时固定轮次一致；不一致只归属原请求，
    # 不视为本轮推理成功。
    if node_round is not None and int(node_round) != int(req["deployment_epoch"]):
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=?,last_error=?,updated_at=? "
            "WHERE request_id=?",
            (models.REQ_FAILED, False,
             f"节点记录轮次 {node_round} 与受理轮次 {req['deployment_epoch']} 不一致，"
             "旧轮结果不计入本轮", now(), rid),
        )
        _log(conn, rid, "INFER_ROUND_MISMATCH",
             f"节点记录 epoch={node_round} 与固定轮次 {req['deployment_epoch']} 不一致，"
             "结果不归属本轮", req["deployment_id"], req["node_id"])
        return
    if node_round is not None:
        conn.execute("UPDATE inference_requests SET node_round=? WHERE request_id=?",
                     (node_round, rid))
    if node_status == "succeeded":
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=1,result=?,last_error=NULL,"
            "completed_at=?,updated_at=? WHERE request_id=?",
            (models.REQ_SUCCEEDED, json.dumps(data.get("result"), ensure_ascii=False),
             now(), now(), rid),
        )
        _log(conn, rid, "INFER_SUCCEEDED",
             f"节点返回结果（固定轮次 epoch={req['deployment_epoch']}）",
             req["deployment_id"], req["node_id"])
    elif node_status == "failed":
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=1,last_error=?,"
            "completed_at=?,updated_at=? WHERE request_id=?",
            (models.REQ_FAILED, data.get("error") or "节点执行失败", now(), now(), rid),
        )
        _log(conn, rid, "INFER_FAILED", data.get("error") or "节点执行失败",
             req["deployment_id"], req["node_id"])
    elif node_status in ("running", "accepted"):
        if req["status"] != models.REQ_ACCEPTED or req["executed"] != 1:
            conn.execute(
                "UPDATE inference_requests SET status=?,executed=1,last_error=NULL,"
                "updated_at=? WHERE request_id=?",
                (models.REQ_ACCEPTED, now(), rid),
            )
            _log(conn, rid, "INFER_ACCEPTED_ACK", "节点已受理，执行中",
                 req["deployment_id"], req["node_id"])
    else:
        conn.execute(
            "UPDATE inference_requests SET last_error=?,updated_at=? WHERE request_id=?",
            (f"节点返回未知状态 {node_status}", now(), rid),
        )


# ---------------------------------------------------------------- 回取/对账
async def fetch_result(request_id: str) -> dict:
    """向受理时固定的原节点回取（只查询，不重发）。"""
    req = db.query_one("SELECT * FROM inference_requests WHERE request_id=?", (request_id,))
    if not req:
        raise HTTPException(404, "推理请求不存在")
    if req["status"] not in (models.REQ_ACCEPTED, models.REQ_UNVERIFIED):
        return _public(req)
    node = config.NODE_MAP[req["node_id"]]
    result = await node_client.query_inference(node.base_url, request_id)

    with db.tx() as conn:
        cur = conn.execute(
            "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if cur["status"] not in (models.REQ_ACCEPTED, models.REQ_UNVERIFIED):
            return _public(cur)
        if result.transport_failed:
            if result.error != cur["last_error"]:
                conn.execute(
                    "UPDATE inference_requests SET last_error=?,updated_at=? WHERE request_id=?",
                    (f"回取失败：{result.error}（保持待核，不重发）", now(), request_id),
                )
            _refresh_node(node.node_id, False, result.error)
        else:
            _refresh_node(node.node_id, True)
            data = result.data or {}
            if result.status_code == 404 or data.get("status") == "unknown":
                _handle_node_has_no_record(conn, cur, node)
            else:
                _apply_node_record(conn, cur, data)
        row = conn.execute(
            "SELECT * FROM inference_requests WHERE request_id=?", (request_id,)
        ).fetchone()
    return _public(row)


def _handle_node_has_no_record(conn, req, node) -> None:
    """节点可达且明确没有该 request_id 记录。

    不能据此断言“未执行”：节点记录在内存中，重启/重置会丢失；而回执超时也
    可能意味着请求已执行但结果丢失。因此：
    - 尚未真正下发（send_count=0）：回到待发送，由轮询补发；
    - 已下发：始终保留待核（executed 未知），只更新说明；在途窗口内明确不重发，
      超过窗口后仍不重发，提示人工改用新编号重提。
    """
    rid = req["request_id"]
    if req["send_count"] == 0:
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=NULL,last_error=?,updated_at=? "
            "WHERE request_id=?",
            (models.REQ_SENDING, "尚未下发，等待补发", now(), rid),
        )
        return

    elapsed = _seconds_since(req["created_at"]) or 0.0
    if elapsed < config.INFER_RETRY_WINDOW:
        msg = (f"节点可达但暂无该请求记录；距受理 {elapsed:.0f}s，"
               f"在途窗口 {config.INFER_RETRY_WINDOW:.0f}s 内保持待核、不重发")
    else:
        msg = ("节点可达但无该请求记录且已超过在途窗口；无法确认是否执行"
               "（可能节点重启丢失记录），保持待核、不重发；"
               "如需执行请换用新请求编号重新提交")
    if req["last_error"] != msg:
        conn.execute(
            "UPDATE inference_requests SET status=?,executed=NULL,"
            "unknown_since=COALESCE(unknown_since,?),last_error=?,updated_at=? "
            "WHERE request_id=?",
            (models.REQ_UNVERIFIED, now(), msg, now(), rid),
        )
        _log(conn, rid, "INFER_FETCH_PENDING", msg,
             req["deployment_id"], node.node_id)


async def poll_once() -> None:
    """后台轮询：受理回执超时转待核；对执行中/待核请求按 request_id 回取。"""
    # 1) 已受理但尚未真正下发的（受理后进程中断等）：补发；已下发未达超时的继续等
    for req in db.query("SELECT * FROM inference_requests WHERE status=?",
                        (models.REQ_SENDING,)):
        if req["send_count"] == 0:
            await send_request(req["request_id"])
            continue
        waited = _seconds_since(req["updated_at"]) or 0.0
        if waited >= config.INFER_ACK_TIMEOUT:
            with db.tx() as conn:
                conn.execute(
                    "UPDATE inference_requests SET status=?,executed=NULL,last_error=?,"
                    "unverified_at=?,updated_at=? WHERE request_id=? AND status=?",
                    (models.REQ_UNVERIFIED,
                     f"等待节点受理回执超过 {config.INFER_ACK_TIMEOUT:.0f}s，是否执行待核",
                     now(), now(), req["request_id"], models.REQ_SENDING),
                )
                _log(conn, req["request_id"], "INFER_ACK_TIMEOUT",
                     "受理回执超时，转待核；恢复后向原节点回取，不重发",
                     req["deployment_id"], req["node_id"])

    # 2) 回取：执行中 / 待核（只查询，不重发）
    rows = db.query(
        "SELECT * FROM inference_requests WHERE status IN (?,?) ORDER BY updated_at",
        (models.REQ_ACCEPTED, models.REQ_UNVERIFIED),
    )
    for req in rows:
        try:
            await fetch_result(req["request_id"])
        except HTTPException:
            continue


async def reconcile(deployment_id: str | None = None,
                    request_id: str | None = None) -> list[dict]:
    """手动对账入口：对指定部署（或全部）的未终结请求逐个回取。"""
    if request_id:
        return [await fetch_result(request_id)]
    params: list[Any] = [models.REQ_ACCEPTED, models.REQ_UNVERIFIED]
    sql = "SELECT * FROM inference_requests WHERE status IN (?,?)"
    if deployment_id:
        sql += " AND deployment_id=?"
        params.append(deployment_id)
    out = []
    for req in db.query(sql, tuple(params)):
        out.append(await fetch_result(req["request_id"]))
    return out


# ---------------------------------------------------------------- 查询
def list_requests(deployment_id: str | None = None, limit: int = 100) -> list[dict]:
    if deployment_id:
        rows = db.query(
            "SELECT * FROM inference_requests WHERE deployment_id=? "
            "ORDER BY created_at DESC, id DESC LIMIT ?", (deployment_id, limit))
    else:
        rows = db.query(
            "SELECT * FROM inference_requests ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,))
    return [_public(r) for r in rows]


def get_request(request_id: str) -> dict:
    row = db.query_one("SELECT * FROM inference_requests WHERE request_id=?", (request_id,))
    if not row:
        raise HTTPException(404, "推理请求不存在")
    return _public(row)
