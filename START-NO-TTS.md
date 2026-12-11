# 无 TTS 一键启动（db / algo / api / web）

> TTS(:8002) 加载模型要吃约 12 GB 提交内存，日常调试与答辩彩排的**文本链路**用不到它。
> 这个启动器只拉四端，比 `start-all.mjs` 省一大截内存，也不会有"TTS 抢内存导致算法服务原生崩溃"的问题。
> 需要语音时仍用 `node start-all.mjs`。

首次配置见 [参赛版构建与演示](docs/contest-build.md)。

## 一键启动

双击 `start-no-tts.cmd`，或在终端里：

```powershell
node start-no-tts.mjs
```

跑完打开 **http://localhost:5173**；演示账号 `admin@mental.com` / `consultant@mental.com` / `patient@mental.com`，密码 `123456`。

## 参数

| 参数 | 作用 |
|---|---|
| （无） | 启动四端；已在跑的服务自动跳过 |
| `--status` | 只看四端状态 |
| `--stop` | 停止 8001 / 3000 / 5173（数据库容器保留） |
| `--force` | 端口被占用时先 `taskkill` 占用者再启动 |
| `--dry-run` | 只打印将要执行的命令，不动任何进程 |
| `--skip-db` | 跳过 Docker 管理，使用已配置的 PostgreSQL |

PowerShell 用户可以用 `.\start-no-tts.ps1 -Status` / `-Stop` / `-Force` / `-DryRun` / `-SkipDb`，效果相同。

## 它按什么顺序做什么

| 步骤 | 端口 | 动作 | 就绪判据 | 超时 |
|---|---|---|---|---|
| ① PostgreSQL | 5432 | 必要时启动 Docker Desktop、`docker start mh-postgres`（容器不存在则按默认参数新建） | `psql -c "SELECT 1"` 返回 `1` | 120 s（等 Docker daemon 默认 300 s，可用 `AIC_DOCKER_WAIT_SEC` 改） |
| ② 算法服务 | 8001 | `.venv\Scripts\python.exe -m uvicorn main:app`，工作目录 `algorithm/`，强制 `CUDA_VISIBLE_DEVICES=-1` | 端口监听 + `/health` | 180 s |
| ③ Node 后端 | 3000 | `tsx watch src/app.ts`，工作目录 `server/` | `/api/health` 返回 `status: ok` | 90 s |
| ④ Vite 前端 | 5173 | `vite --port 5173 --strictPort`，工作目录 `client/` | 端口监听 | 90 s |

本启动器默认按需加载算法模型，以便在演示机上更快返回健康检查。可设置 `ALGORITHM_PRELOAD=1` 使用原来的预加载流程。

日志写在 `logs/no-tts/<服务>.log` 与 `<服务>.err.log`；某个服务启动后 3 秒内非零退出，会立即打印最后 12 行错误，而不是干等超时。

## 前置条件

- Node v24（`node --version`）
- Docker Desktop（数据库容器 `mh-postgres`、库 `mental_health`、密码 `postgres123`，可用 `AIC_DB_CONTAINER` / `AIC_DB_NAME` / `AIC_DB_PASSWORD` 覆盖）
- 项目根目录下的解释器 `.venv\Scripts\python.exe`（可用 `ALGORITHM_PYTHON` 覆盖）
- `server/node_modules`（tsx）与 `client/node_modules`（vite）已安装

### Windows 答辩机的 CPU 推理依赖

有需要时可以为算法服务安装独立的 CPU 版 PyTorch。两个启动器会在虚拟环境中找到 `aic-cpu-inference` 时自动使用它，以降低 Windows 加载 CUDA DLL 时的提交内存压力。全功能启动器可用 `AIC_ALGO_USE_GPU=1` 改用虚拟环境中的 GPU 版。

在同版本 Python 环境的答辩机上，可用 PyTorch 官方 CPU 源安装到虚拟环境下的独立目录。安装后重新启动算法服务。

```powershell
uv pip install --python '.venv/Scripts/python.exe' --target '.venv/aic-cpu-inference' --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu' 'torchaudio==2.11.0+cpu'
```

## 常见问题

- **数据库起不来**：先手动打开 Docker Desktop，等托盘图标变绿再跑；容器没了会自动新建，但首次拉 `postgres:16` 镜像要几分钟。
- **5173 已被占用**：`node start-no-tts.mjs --force`，或先 `--stop`。
- **已自行启动 PostgreSQL**：使用 `node start-no-tts.mjs --skip-db`，并确保后端的 `DATABASE_URL` 指向已经初始化的数据库。
- **想看算法服务为什么起不来**：`logs/no-tts/algo.err.log` 最后几十行基本都会说明是缺依赖还是显存/内存问题。
- **内存不够**：这个启动器已经不含 TTS；如果算法服务仍崩溃且没有任何 Python 回溯，多半是页面文件太小（提交上限约 36 GB），按 `start-all.mjs` 里的说明把虚拟内存改成"自动管理"。

## 与 start-all.mjs 的区别

| | `start-all.mjs` | `start-no-tts.mjs` |
|---|---|---|
| TTS :8002 | 启动 | **不启动** |
| 启动顺序 | db → TTS → algo → api → web（受内存约束） | db → algo → api → web |
| 常驻托管 | 前台托管 + 每 20 s 健康巡检自动拉起 | 拉起后退出，服务在后台运行 |
| 内存占用 | 约 +12 GB（TTS） | 只有文本链路 |
