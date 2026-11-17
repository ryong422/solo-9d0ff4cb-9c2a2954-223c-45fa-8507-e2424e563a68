# 推理平台副本调度值班台

值班员用于在两台共享推理节点上安排模型副本，核心目标是**避免加载超时后重复占用显存**，
并能在部署完成后**安全地向单副本模型试流量**：同一请求编号只执行一次，回执超时/节点
失联时如实显示“待核”，恢复后向原节点取回结果而绝不盲目重发。
FastAPI + SQLite 实现，Docker Compose 一键启动 1 个调度平台 + 2 台可注入故障的本地节点。

## 一、快速启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

| 服务 | 端口 | 说明 |
| --- | --- | --- |
| platform | 8000 | 调度平台（网页 + REST API + 后台轮询/健康监测） |
| node-a | 9101 | 模拟节点 A，固定显存 8192MB |
| node-b | 9102 | 模拟节点 B，固定显存 8192MB |

不使用 Docker 时的本地运行方式：

```bash
pip install -r requirements.txt
# 终端 1/2：两个节点
NODE_ID=node-a NODE_NAME=模拟节点A CAPACITY_MB=8192 \
  uvicorn node.simulator:app --port 9101
NODE_ID=node-b NODE_NAME=模拟节点B CAPACITY_MB=8192 \
  uvicorn node.simulator:app --port 9102
# 终端 3：调度平台
PLATFORM_NODES="node-a|模拟节点A|http://127.0.0.1:9101|8192,node-b|模拟节点B|http://127.0.0.1:9102|8192" \
  uvicorn app.main:app --port 8000
```

## 二、网页操作

- **提交部署**：模型名、每副本显存（MB）、副本数（1～2）。
- **节点账本**：实时显示每台节点容量、已预留、剩余显存与在线状态。
- **部署列表**：每个部署的副本分配（节点、epoch、状态、错误原因）与事件流水。
- **故障注入**：对每台节点一键切换 正常 / 延迟 / 失败(503) / 失联(挂起超时)，
  以及“下次加载失败”“迟到回执”“重置节点”。
- **提交模拟推理请求**：选择“可用”的单副本部署，填写请求编号与输入文本。
- **推理请求列表**：显示受理时钉住的部署轮次/副本、执行归属（已执行/未执行/待核）、
  结果与“回取结果”按钮；重复提交会标注“重复提交”，部署重试后的旧轮请求会标注
  “旧轮请求”，明确不算新轮推理成功。
- **手动对账 / 重试**：部署行内按钮；页面 2 秒自动刷新。

### 推理链路（单副本试流量）

1. 仅 `AVAILABLE` 的**单副本**部署可受理推理；受理时即**固定部署轮次（epoch）与副本**，
   后续下发、回取都只针对该轮该副本，不会改投新副本。
2. **请求编号全局唯一**：同编号同文本重复提交（含并发）复用同一请求，节点只执行一次；
   同编号不同文本（或不同部署）返回 409 冲突。
3. 节点先落 `request_id` 受理记录再异步执行，因此**回执超时/节点失联时请求仍可能在途**：
   平台转“待核”（执行归属=待核），**只按编号向原节点回取，不自动重发**。
4. 恢复后取回的已完成结果照常收敛为“已完成”；节点可达但无记录时也不臆断未执行：
   在途窗口内保持待核不重发，超过窗口仍无记录则保持待核并提示换新编号重提
   （节点记录在内存，重启可能丢失，无法断言未执行）。
5. 轮次归属：请求行保存受理时的 epoch/副本。部署重试或副本撤销后，旧轮结果只归属
   原请求（列表标注“旧轮请求”），不会被计为新轮推理成功；新请求必须绑定新轮副本。

## 三、核心调度规则（与需求逐条对应）

1. **副本分散**：同一部署的 2 个副本必须落在不同节点（按剩余显存降序选节点）。
2. **全部确认才可用**：所有副本都被节点确认 `loaded` 后部署才标记 `AVAILABLE`。
3. **并发不超额预留**：预留检查与插入在同一个 SQLite 写事务内串行执行，
   显存账本只统计仍占用的副本（`PENDING/LOADING/LOADED/TIMEOUT/UNVERIFIED/RELEASING`），
   不足时整个部署返回 409，不会产生半分配。
4. **超时/失联保留占用待核**：
   - 传输层错误（超时、连接失败）→ 节点真实状态不可知 → 副本转 `TIMEOUT`，**显存继续占用**；
   - 显式 HTTP 失败（4xx/5xx）→ 节点确认未占用 → 副本转 `LOAD_FAILED` 并释放预留。
5. **恢复对账**：节点恢复后由健康监测或业务调用成功联动触发自动对账，也可手动对账：
   - 节点无残留 → 副本确认 `RELEASED`，显存才可重新分配；
   - 节点其实已加载 → 同一 epoch 内补确认（合法，不算复活）；
   - 节点仍持有旧加载 → 重新下发卸载，直到确认释放；
   - 对账时节点仍失联 → 保持待核并在原因/备注中说明，绝不擅自释放。
6. **迟到回执不复活旧副本**：副本带 `epoch` 标识；重试开启新 epoch，
   节点侧与调度器侧都只接受当前 epoch 的状态，旧 epoch 回执被丢弃。
7. **失败可重试**：仅 `FAILED` 部署允许重试，重试前校验旧副本全部不再占显存，
   旧副本记录保留为终态用于审计。

## 四、状态机

部署：`PENDING（调度中）→ AVAILABLE（可用）/ FAILED（失败可重试）/ UNVERIFIED（待核）`

副本：
`PENDING → LOADING → LOADED`；异常分支 `TIMEOUT/UNVERIFIED → RELEASING → RELEASED`，
显式失败为 `LOAD_FAILED`（终态，不占显存）。

推理请求：
`SENDING（下发中）→ ACCEPTED（节点已受理，执行中）→ SUCCEEDED / FAILED`；
回执超时/失联分支 `SENDING → UNVERIFIED（待核，执行归属未知）`，恢复后回取收敛；
显式拒绝/编号冲突直接 `FAILED`（执行归属=未执行）。
“执行归属”独立记录：`未知 / 已执行 / 未执行`，待核时绝不再改口为“未执行”。

## 五、REST API 摘要

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/api/deployments` | 提交部署 `{model_name, mem_per_replica_mb, replica_count}` |
| GET | `/api/deployments` / `/api/deployments/{id}` | 部署列表/详情（含副本与事件） |
| POST | `/api/deployments/{id}/retry` | 失败部署重试（新 epoch） |
| POST | `/api/deployments/{id}/reconcile` | 手动对账，返回逐条处置说明 |
| POST | `/api/deployments/{id}/inference` | 提交推理 `{request_id, input_text}`；新建 201、幂等复用 200、编号冲突 409 |
| POST | `/api/deployments/{id}/inference-reconcile` | 对该部署未终结请求逐个向原节点回取（不重发） |
| GET | `/api/inference-requests` / `/{request_id}` | 推理请求列表/详情（含固定轮次、执行归属、结果） |
| POST | `/api/inference-requests/{request_id}/fetch` | 单条回取结果（只读查询，不重发） |
| GET | `/api/inference-summary` | 推理请求按状态/执行归属汇总 |
| GET | `/api/nodes` | 节点显存账本与在线状态 |
| POST | `/api/nodes/{id}/control` | 故障注入（mode/延迟/load_fail/infer_delay/infer_fail） |
| POST | `/api/nodes/{id}/reset` | 重置节点模拟器 |
| GET | `/api/events` | 最近事件流水 |

节点侧新增：`POST /models/{model}/infer?replica=&epoch=&request_id=`（幂等执行，
受理 202/重复 200/编号文本冲突 409/副本未加载 409）与 `GET /inferences/{request_id}`
（按编号回取受理/结果记录，未知 404）。

## 六、自测

```bash
pip install -r requirements.txt pytest pytest-asyncio
pytest -q
```

`tests/conftest.py` 基于 ASGI 传输同时拉起调度器与两台独立节点；`tests/test_platform.py`
覆盖部署调度（完整流程、并发超额预留、显式失败释放与重试、失联超时保留占用、
恢复对账撤销旧加载、迟到回执不复活旧 epoch、对账失败保持待核）；
`tests/test_inference.py` 覆盖推理链路（成功并钉住轮次/副本、同编号同文本只执行一次与
并发去重、文本不同 409、回执超时转待核且不重发后取回结果、失联期间不重发、
部署重试后旧轮结果只归属原请求、非可用/非单副本部署拒绝）。

## 七、目录结构
```
app/            调度平台
  config.py     环境配置（节点、超时、轮次窗口、轮询间隔）
  db.py         SQLite 访问层（WAL + 写锁事务，含推理请求表）
  models.py     状态常量与中文映射
  node_client.py 节点 HTTP 客户端（区分传输失败与显式 HTTP 失败）
  service.py    调度核心：预留/加载/超时/对账/重试/健康监测
  inference.py  推理链路：幂等受理、固定轮次/副本、待核回取、结果归属
  main.py       FastAPI 入口、后台任务、故障注入代理
  static/index.html 值班网页
node/
  simulator.py  节点模拟器（应用工厂，支持延迟/失败/失联/迟到回执/幂等推理）
tests/          端到端自测（conftest 公共夹具 + 部署/推理两组用例）
docker-compose.yml / Dockerfile
```

## 八、关键环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PLATFORM_NODES` | 两台 8192MB 节点 | `id|名称|url|容量MB`，逗号分隔 |
| `PLATFORM_DB` | `data/platform.db` | SQLite 路径 |
| `NODE_CALL_TIMEOUT` | `1.5` 秒 | 单次节点 HTTP 调用超时（含推理下发） |
| `LOAD_TIMEOUT` | `30` 秒 | 等待加载确认上限，超时转待核 |
| `INFER_ACK_TIMEOUT` | `5` 秒 | 等待推理受理回执上限，超时转待核（不重发） |
| `INFER_RETRY_WINDOW` | `20` 秒 | 待核请求的在途窗口；窗口内/外均不自动重发，仅在提示中区分 |
| `DEFAULT_INFER_DELAY` | `0.8` 秒 | 节点模拟推理耗时（节点侧变量） |
| `POLL_INTERVAL` / `HEALTH_INTERVAL` | `1` / `10` 秒 | 轮询与健康探测间隔 |
