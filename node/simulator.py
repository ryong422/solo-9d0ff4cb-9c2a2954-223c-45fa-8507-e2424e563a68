"""本地推理节点模拟器（应用工厂，每个节点拥有独立状态）。

模拟能力：
- 固定显存容量（仅作信息上报，调度器以自身账本为准做预留）
- 可配置加载/卸载延迟、回执延迟（模拟慢节点与迟到回执）
- 故障模式：normal / slow（高延迟）/ fail（HTTP 503 故障）/ unreachable（超时失联）
- load_fail：加载请求直接返回 500
- 每条副本记录带 epoch，旧 epoch 的迟到回调不会覆盖新状态（防复活）
- 推理请求按 request_id 幂等：先落受理记录再执行，同编号同文本只执行一次，
  同编号不同文本返回 409；受理记录与副本生命周期解耦，卸载/重置后仍可回取结果。
"""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


class ControlBody(BaseModel):
    mode: str | None = Field(None, pattern="^(normal|slow|fail|unreachable)$")
    load_delay: float | None = Field(None, ge=0, le=60)
    unload_delay: float | None = Field(None, ge=0, le=60)
    ack_delay: float | None = Field(None, ge=0, le=60)
    load_fail: bool | None = None
    infer_delay: float | None = Field(None, ge=0, le=60)
    infer_fail: bool | None = None


class InferBody(BaseModel):
    input_text: str = Field(min_length=1, max_length=2000)


def create_app(
    node_id: str,
    name: str,
    capacity_mb: int,
    default_load_delay: float = 0.4,
    default_unload_delay: float = 0.2,
    unreachable_sleep: float = 3600.0,
    default_infer_delay: float = 0.5,
) -> FastAPI:
    app = FastAPI(title=f"节点模拟器 {node_id}")

    # rid -> {model, mem_mb, epoch, status: loading|loaded|unloaded|failed}
    replicas: Dict[str, Dict[str, Any]] = {}
    # request_id -> 受理/执行记录（与副本记录分开，副本撤销后仍可回取已完成结果）
    inferences: Dict[str, Dict[str, Any]] = {}
    control: Dict[str, Any] = {
        "mode": "normal",
        "load_delay": default_load_delay,
        "unload_delay": default_unload_delay,
        "ack_delay": 0.0,
        "load_fail": False,
        "infer_delay": default_infer_delay,
        "infer_fail": False,
    }
    tasks: set[asyncio.Task] = set()

    def schedule(delay: float, coro):
        task = asyncio.create_task(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    @app.middleware("http")
    async def fault_middleware(request: Request, call_next):
        path = request.url.path
        # 控制与带外健康通道在任何故障模式下都保持可用（模拟独立管理网口），
        # 否则健康监测无法观测到“失联 -> 恢复”的状态边沿
        if path in ("/control", "/reset", "/health", "/docs", "/openapi.json"):
            return await call_next(request)

        mode = control["mode"]
        if mode == "unreachable":
            # 模拟数据面失联：挂起不响应，直到客户端超时（真实服务器下中间件抛异常
            # 会被兜底成 500，无法区分于显式故障；长挂起才能稳定复现超时语义）。
            # unreachable_sleep<=0 时退化为直接抛连接异常（ASGI 测试传输用）。
            if unreachable_sleep <= 0:
                raise ConnectionError(f"节点 {node_id} 模拟失联：连接被拒绝")
            await asyncio.sleep(unreachable_sleep)
            raise ConnectionError(f"节点 {node_id} 模拟失联：无响应后连接中断")
        if mode == "fail":
            return JSONResponse({"detail": f"节点 {node_id} 处于故障模式"}, status_code=503)
        if mode == "slow":
            await asyncio.sleep(max(control["load_delay"], 1.5))
        return await call_next(request)

    @app.get("/health")
    async def health():
        # 健康端点反映数据面故障模式：
        # unreachable -> 长挂起直至探测超时（与数据面失联语义一致）；
        # fail -> 503 显式故障；控制通道(/control /reset)始终独立可用
        if control["mode"] == "unreachable":
            if unreachable_sleep <= 0:
                raise ConnectionError(f"节点 {node_id} 健康探测失败：数据面失联")
            await asyncio.sleep(unreachable_sleep)
            raise ConnectionError(f"节点 {node_id} 健康探测失败：数据面失联")
        if control["mode"] == "fail":
            return JSONResponse(
                {"node_id": node_id, "name": name, "status": "error",
                 "capacity_mb": capacity_mb, "mode": control["mode"]}, status_code=503)
        return {
            "node_id": node_id, "name": name, "status": "online",
            "capacity_mb": capacity_mb, "mode": control["mode"], "ts": time.time(),
        }

    async def finish_load(rid: str, epoch: int, delay: float):
        await asyncio.sleep(delay)
        rec = replicas.get(rid)
        # 关键：仅当记录仍属于本次 epoch 且仍在 loading 时才落地，迟到回调不复活旧副本
        if rec and rec["epoch"] == epoch and rec["status"] == "loading":
            rec["status"] = "loaded"

    async def finish_unload(rid: str, epoch: int, delay: float):
        await asyncio.sleep(delay)
        rec = replicas.get(rid)
        if rec and rec["epoch"] == epoch and rec["status"] != "unloaded":
            rec["status"] = "unloaded"

    @app.post("/models/{model_name}/load")
    async def load(model_name: str, request: Request):
        params = request.query_params
        rid = params.get("replica")
        epoch = int(params.get("epoch", "1"))
        mem_mb = int(params.get("mem_mb", "0"))
        if not rid:
            return JSONResponse({"detail": "缺少 replica 参数"}, status_code=400)

        if control["load_fail"]:
            replicas[rid] = {
                "model": model_name, "mem_mb": mem_mb, "epoch": epoch, "status": "failed",
            }
            await asyncio.sleep(control["ack_delay"])
            return JSONResponse(
                {"detail": "节点模拟加载失败", "replica": rid}, status_code=500
            )

        existing = replicas.get(rid)
        if existing and existing["epoch"] == epoch and existing["status"] == "loaded":
            return {"replica": rid, "epoch": epoch, "status": "loaded"}

        # 同一 rid 的新 epoch 直接覆盖，节点已“忘记”旧副本
        replicas[rid] = {
            "model": model_name, "mem_mb": mem_mb, "epoch": epoch, "status": "loading",
        }
        schedule(control["load_delay"], finish_load(rid, epoch, control["load_delay"]))
        await asyncio.sleep(control["ack_delay"])
        return JSONResponse(
            {"replica": rid, "epoch": epoch, "status": "loading"}, status_code=202
        )

    @app.post("/models/{model_name}/unload")
    async def unload(model_name: str, request: Request):
        rid = request.query_params.get("replica")
        epoch = int(request.query_params.get("epoch", "1"))
        rec = replicas.get(rid)
        if not rec or rec["epoch"] != epoch:
            # 节点已无该 epoch 的记录（重启/已释放），对账时可直接视为不存在
            return {"replica": rid, "epoch": epoch, "status": "unknown"}
        if rec["status"] in ("loaded", "loading"):
            rec["status"] = "unloading"
            schedule(control["unload_delay"],
                     finish_unload(rid, epoch, control["unload_delay"]))
        await asyncio.sleep(control["ack_delay"])
        return JSONResponse(
            {"replica": rid, "epoch": epoch, "status": "unloading"}, status_code=202
        )

    @app.get("/models/by-replica/{rid}")
    async def query_replica(rid: str, epoch: int = 1):
        rec = replicas.get(rid)
        if not rec or rec["epoch"] != epoch:
            return JSONResponse(
                {"replica": rid, "epoch": epoch, "status": "unknown"}, status_code=404
            )
        return {"replica": rid, "epoch": epoch, **rec}

    @app.get("/state")
    async def full_state():
        return {"node_id": node_id, "control": control, "replicas": replicas,
                "inferences": inferences}

    async def finish_infer(request_id: str) -> None:
        await asyncio.sleep(control["infer_delay"])
        rec = inferences.get(request_id)
        if rec and rec["status"] == "running":
            if control["infer_fail"]:
                rec["status"] = "failed"
                rec["error"] = "节点模拟推理失败"
            else:
                text = rec["input_text"]
                rec["status"] = "succeeded"
                rec["result"] = {
                    "output": f"[{name}] 模拟推理结果：收到 {len(text)} 字，"
                              f"回显「{text[:80]}」",
                    "tokens": max(1, len(text)),
                }
            rec["completed_at"] = time.time()

    @app.post("/models/{model_name}/infer")
    async def infer(model_name: str, body: InferBody, request: Request):
        """幂等推理入口。

        - 同 request_id + 同文本：无论已完成/执行中，都返回既有受理记录，不再执行；
        - 同 request_id + 不同文本：409 冲突；
        - 受理即持久记录（node_id/replica_id/deployment_epoch 绑定），
          节点随后异步执行；调度器可凭 request_id 回取结果。
        注意这里不校验副本是否仍加载：副本撤销/部署重试后，已完成结果仍归属
        原请求，但新轮请求必须使用新副本，不会命中旧记录。
        """
        rid = request.query_params.get("replica") or ""
        request_id = request.query_params.get("request_id") or ""
        if not request_id:
            return JSONResponse({"detail": "缺少 request_id"}, status_code=400)
        try:
            dep_epoch = int(request.query_params.get("epoch", "0"))
        except ValueError:
            return JSONResponse({"detail": "epoch 非法"}, status_code=400)

        rec = inferences.get(request_id)
        if rec:
            if rec["input_text"] != body.input_text:
                return JSONResponse(
                    {"detail": "request_id 冲突：同编号已受理不同文本",
                     "request_id": request_id, "status": rec["status"]},
                    status_code=409,
                )
            rec["query_count"] = rec.get("query_count", 0) + 1
            return JSONResponse(
                {"request_id": request_id, "status": rec["status"],
                 "executed": True, "duplicate": True, **public_infer(rec)},
                status_code=200,
            )

        # 新请求必须落在仍处于 loaded 的指定副本上（平台已固定轮次与副本）；
        # 副本已撤销/未加载则拒绝，避免旧副本上的请求被当作本轮成功。
        repl = replicas.get(rid)
        if not repl or repl["epoch"] != dep_epoch or repl["status"] != "loaded":
            return JSONResponse(
                {"detail": "目标副本未处于已加载状态，拒绝执行",
                 "replica": rid, "deployment_epoch": dep_epoch},
                status_code=409,
            )

        rec = {
            "request_id": request_id,
            "model": model_name,
            "replica": rid,
            "deployment_epoch": dep_epoch,
            "input_text": body.input_text,
            "status": "running",
            "executed": True,
            "result": None,
            "error": None,
            "accepted_at": time.time(),
            "completed_at": None,
        }
        inferences[request_id] = rec
        schedule(control["infer_delay"], finish_infer(request_id))
        # 回执延迟：记录已落地后才延迟返回，用于模拟“节点已受理但回执超时丢失”
        if control["ack_delay"]:
            await asyncio.sleep(control["ack_delay"])
        return JSONResponse(
            {"request_id": request_id, "status": "running", "executed": True,
             "duplicate": False},
            status_code=202,
        )

    def public_infer(rec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": rec["status"],
            "result": rec["result"],
            "error": rec["error"],
            "model": rec["model"],
            "replica": rec["replica"],
            "deployment_epoch": rec["deployment_epoch"],
            "accepted_at": rec["accepted_at"],
            "completed_at": rec["completed_at"],
        }

    @app.get("/inferences/{request_id}")
    async def query_inference(request_id: str):
        rec = inferences.get(request_id)
        if not rec:
            return JSONResponse(
                {"request_id": request_id, "status": "unknown", "executed": False},
                status_code=404,
            )
        return {"request_id": request_id, **public_infer(rec)}

    @app.post("/control")
    async def set_control(body: ControlBody):
        for key, value in body.model_dump(exclude_none=True).items():
            control[key] = value
        return {"node_id": node_id, "control": control}

    @app.post("/reset")
    async def reset():
        replicas.clear()
        inferences.clear()
        control.update(
            mode="normal",
            load_delay=default_load_delay,
            unload_delay=default_unload_delay,
            ack_delay=0.0,
            load_fail=False,
            infer_delay=default_infer_delay,
            infer_fail=False,
        )
        return {"node_id": node_id, "reset": True}

    # 暴露内部句柄，供测试直接检查/重置
    app.state.replicas = replicas
    app.state.inferences = inferences
    app.state.control = control
    return app


# uvicorn node.simulator:app 入口：单节点容器按环境变量构建
app = create_app(
    node_id=os.environ.get("NODE_ID", "node-a"),
    name=os.environ.get("NODE_NAME", "模拟节点"),
    capacity_mb=int(os.environ.get("CAPACITY_MB", "8192")),
    default_load_delay=float(os.environ.get("DEFAULT_LOAD_DELAY", "0.4")),
    default_unload_delay=float(os.environ.get("DEFAULT_UNLOAD_DELAY", "0.2")),
    unreachable_sleep=float(os.environ.get("UNREACHABLE_SLEEP", "3600")),
    default_infer_delay=float(os.environ.get("DEFAULT_INFER_DELAY", "0.8")),
)
