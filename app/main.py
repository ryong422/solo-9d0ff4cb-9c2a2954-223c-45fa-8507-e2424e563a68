"""FastAPI 入口：REST API、后台轮询、节点故障注入代理、网页界面。"""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db, inference, models, node_client, service


class DeployBody(BaseModel):
    model_name: str = Field(min_length=1, max_length=64)
    mem_per_replica_mb: int = Field(gt=0, le=1_000_000)
    replica_count: Literal[1, 2]


class ControlBody(BaseModel):
    mode: Literal["normal", "slow", "fail", "unreachable"] | None = None
    load_delay: float | None = Field(default=None, ge=0, le=60)
    unload_delay: float | None = Field(default=None, ge=0, le=60)
    ack_delay: float | None = Field(default=None, ge=0, le=60)
    load_fail: bool | None = None
    infer_delay: float | None = Field(default=None, ge=0, le=60)
    infer_fail: bool | None = None


class InferenceBody(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    input_text: str = Field(min_length=1, max_length=2000)


async def _poll_loop() -> None:
    while True:
        try:
            await service.poll_loading()
            await service.poll_releasing()
            await inference.poll_once()
        except Exception as exc:  # 后台循环不能因单次异常退出
            print(f"[poll] {exc.__class__.__name__}: {exc}")
        await asyncio.sleep(config.POLL_INTERVAL)


async def _health_loop() -> None:
    while True:
        try:
            await service.health_monitor_once()
        except Exception as exc:
            print(f"[health] {exc.__class__.__name__}: {exc}")
        await asyncio.sleep(config.HEALTH_INTERVAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.init_db()
    poller = asyncio.create_task(_poll_loop())
    health = asyncio.create_task(_health_loop())
    # 启动即做一次健康探测
    await service.health_monitor_once()
    yield
    poller.cancel()
    health.cancel()
    await node_client.close()


app = FastAPI(title="推理平台副本调度值班台", lifespan=lifespan)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/nodes")
async def get_nodes():
    return service.node_book()


@app.post("/api/deployments", status_code=201)
async def create_deployment(body: DeployBody):
    return service.create_deployment(
        body.model_name.strip(), body.mem_per_replica_mb, body.replica_count
    )


@app.get("/api/deployments")
async def list_deployments():
    return service.list_deployments()


@app.get("/api/deployments/{dep_id}")
async def get_deployment(dep_id: str):
    return service.get_deployment(dep_id)


@app.post("/api/deployments/{dep_id}/retry")
async def retry_deployment(dep_id: str):
    return service.retry_deployment(dep_id)


@app.post("/api/deployments/{dep_id}/reconcile")
async def reconcile(dep_id: str):
    return await service.reconcile(dep_id)


@app.get("/api/events")
async def events(limit: int = 30):
    return service.recent_events(limit)


# ---------------------------------------------------------------- 推理请求
@app.post("/api/deployments/{dep_id}/inference")
async def create_inference(dep_id: str, body: InferenceBody, response: Response):
    """提交模拟推理请求。同编号同文本幂等复用（200）；文本不同返回 409。

    受理时即固定部署轮次与副本；下发使用配置的短超时，回执超时/节点失联
    不会阻塞请求，直接以“待核”返回，由后台按 request_id 回取结果。
    """
    req, created = inference.create_request(body.request_id, dep_id, body.input_text)
    req["duplicate"] = not created
    if created:
        req = await inference.send_request(req["request_id"])
        req["duplicate"] = False
        response.status_code = 201
    else:
        response.status_code = 200
    return req


@app.get("/api/inference-requests")
async def list_inference_requests(deployment_id: str | None = None, limit: int = 100):
    return inference.list_requests(deployment_id, limit)


@app.get("/api/inference-requests/{request_id}")
async def get_inference_request(request_id: str):
    return inference.get_request(request_id)


@app.post("/api/inference-requests/{request_id}/fetch")
async def fetch_inference_request(request_id: str):
    """手动回取：只向原节点查询结果，不重发。"""
    return (await inference.reconcile(request_id=request_id))[0]


@app.post("/api/deployments/{dep_id}/inference-reconcile")
async def reconcile_inference(dep_id: str):
    if not service.get_deployment(dep_id):
        raise HTTPException(404, "部署不存在")
    return await inference.reconcile(deployment_id=dep_id)


@app.get("/api/inference-summary")
async def inference_summary():
    """按状态与执行归属汇总，便于值班快速核对。"""
    rows = db.query(
        "SELECT status, COUNT(*) AS n FROM inference_requests GROUP BY status")
    executed = db.query(
        "SELECT executed, COUNT(*) AS n FROM inference_requests GROUP BY executed")
    return {
        "by_status": {r["status"]: r["n"] for r in rows},
        "by_executed": {models.EXECUTED_CN[r["executed"]]: r["n"] for r in executed},
    }



@app.post("/api/nodes/{node_id}/control")
async def node_control(node_id: str, body: ControlBody):
    """代理故障注入到对应模拟节点。"""
    if node_id not in config.NODE_MAP:
        raise HTTPException(404, "节点不存在")
    url = config.NODE_MAP[node_id].base_url + "/control"
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        c = await node_client.client()
        r = await c.post(url, json=payload)
        return r.json()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"控制指令送达失败：{exc.__class__.__name__}")


@app.post("/api/nodes/{node_id}/reset")
async def node_reset(node_id: str):
    if node_id not in config.NODE_MAP:
        raise HTTPException(404, "节点不存在")
    url = config.NODE_MAP[node_id].base_url + "/reset"
    try:
        c = await node_client.client()
        r = await c.post(url)
        return r.json()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"重置指令送达失败：{exc.__class__.__name__}")
