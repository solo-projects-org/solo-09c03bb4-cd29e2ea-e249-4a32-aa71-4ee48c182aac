# 字幕切句特征复查台（Subtitle Feature Review Workstation）

给只拿到零星标注的长录音字幕训练员使用的网页工具：

1. 在网页载入 **六列录音特征**（`theme, pitch, energy, silence, smile, partial`，每行一帧，帧号从 0 开始）。
2. 分两组填写标注帧号：**切句 = 1**、**非切句 = 0**（支持逗号/空格/换行分隔与 `a-b` 范围）。
3. 直接使用仓库提供的 `model.py` 两层时序卷积模型评分，**沿用原录音帧号与边界上下文**。
4. 计算全部标注帧 MSE 对每个原始特征值 `g[帧][列]` 的解析导数，按 `|导数|` 降序列出最大的 10 个非零项，显示**帧号、列号、带符号导数**；同幅度按帧号、列号排序。
5. 页面展示**第一层实际计算的帧数**（只计算标注评分依赖的层 1 行，而不是整段录音）。
6. 整批提交与打乱后重新分组的结果名单、顺序完全一致，导数绝对差为 0（容差 1e-6）。
7. 重复或越界标注会返回错误并指出帧号；前端保留上一次成功结果。

## 启动（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

如主机 8000 端口被占用：

```bash
APP_PORT=8080 docker compose up --build   # 然后访问 http://localhost:8080
```

健康检查：`curl http://localhost:8000/api/health`。

## 本地裸跑（仅需 Python 3.11 标准库）

```bash
python3 server.py            # 监听 0.0.0.0:8000，可用 PORT 环境变量改端口
```

## 数据格式

六列特征 CSV/TSV/TXT，每行 6 个有限数值，可带一行表头，例如：

```csv
theme,pitch,energy,silence,smile,partial
-0.12,0.41,0.55,0.02,0.60,0.20
0.34,0.52,0.48,0.11,0.55,0.73
```

可下载内置确定性示范录音（由 `model.make_features` 生成）：

```bash
curl -O http://localhost:8000/api/sample.csv?n=720
```

## HTTP API

### `POST /api/analyze`

JSON 请求（推荐）：

```json
{
  "features": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]],
  "cut_frames": [52, 112],
  "noncut_frames": [10, 30],
  "threshold": 0.25
}
```

也接受 `csv` 字符串代替 `features`，或 `annotations: [{"frame": 52, "label": 1}, ...]`、
`groups: {"cut": [...], "noncut": [...]}`；同时支持 `multipart/form-data`
（文件字段 `features`）与原始 CSV body（标注放 query：`?cut_frames=52,112&noncut_frames=10,30`）。

成功响应关键字段：

```json
{
  "ok": true,
  "n": 720,
  "annotation_count": 36,
  "mse": 0.123,
  "layer1_computed": 42,
  "layer2_computed": 18,
  "layer1_rows": [16, 18],
  "top_derivatives": [
    {"rank": 1, "frame": 13, "column": 1, "column_name": "pitch",
     "derivative": -0.1756, "abs_derivative": 0.1756}
  ],
  "annotations": [{"frame": 52, "label": 1, "score": 0.42, "residual": -0.58,
                   "candidate": true}]
}
```

校验失败返回 HTTP 400：

```json
{"ok": false, "error": "重复标注帧号：10；越界标注帧号：999（载入录音共 300 帧，合法帧号为 0..299）",
 "duplicate_frames": [10], "out_of_range_frames": [999], "n": 300}
```

## 计算口径

- MSE：`(1/m) Σ_{f∈A} (s_f − y_f)²`，`m` 为去重后的标注帧数，`y∈{0,1}`。
- 评分路径与 `model.py` 完全一致：`s_f = u[f//2]`；`u[t]` 依赖
  `z[t−2..t+2] = y1[2(t−2)..2(t+2)]`，即每个标注评分最多需要 5 个偶数层 1 行；
  边界外特征/层 2 输入按零填充。
- 梯度为逐算子解析反向传播（tanh 导数、卷积权重乘加），并按帧号、列号确定性累加；
  服务端始终按帧号排序后计算，因此提交顺序/分组不影响结果。
- 计数 `layer1_computed` 是本次分析**实际求值的层 1 输出行数（去重并集）**。
  在两个相距较远的标注区之间插入偶数个未标注帧、且各区标注上下文保持不变时，
  所需层 1 行集合的基数不变，故该计数不增加。

## 文件

| 文件 | 作用 |
| --- | --- |
| `model.py` | 提供的确定性两层卷积模型（权重、前向、内置录音），未改动 |
| `stream_engine.py` | 提供的流式引擎（本网页的稀疏分析复用同一套语义与常量） |
| `analysis.py` | 特征/标注校验、稀疏前向、解析梯度、Top 10 排序 |
| `server.py` | 纯标准库 HTTP 服务与 API |
| `static/index.html` / `app.js` / `styles.css` | 工作台页面 |
| `Dockerfile` / `docker-compose.yml` | 容器化启动 |
