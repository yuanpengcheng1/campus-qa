# 基于 FastAPI 的校园智能问答系统

面向校园学生的 RAG(检索增强生成)智能问答系统:

1. **数据采集** —— 从学校官网(本仓库默认配置广州新华学院 `www.xhsysu.edu.cn`、招生办、新闻中心)抓取公开信息,也内置了演示数据供离线开发。
2. **知识库构建** —— 文本清洗 → 分块 → 向量化 → 存入 ChromaDB 向量数据库。
3. **语义检索** —— 把学生问题向量化,检索知识库中最相关的资料片段。
4. **大模型生成** —— 调用 DeepSeek API,基于检索到的资料生成自然语言回答。
5. **拒答兜底** —— 检索不到相关资料时,不调用大模型,明确告知学生信息暂缺并建议官方渠道,防止 AI 编造。

## 技术栈

| 层 | 技术 |
| --- | --- |
| 后端 | Python 3.11、FastAPI、Uvicorn |
| 向量库 | ChromaDB(余弦相似度) |
| 向量化 | jieba + TF-IDF(离线零依赖) / BAAI/bge-small-zh-v1.5(本地语义向量,效果更好,可选) |
| 大模型 | DeepSeek API(OpenAI 兼容接口,可离线演示) |
| 前端 | 原生 HTML / CSS / JavaScript(单页问答界面,支持流式输出与多轮对话) |

> 向量化后端由 `EMBED_BACKEND` 控制,默认 `auto`(自动尝试语义模型,未安装时静默回退 TF-IDF),详见下文[配置逻辑详解](#配置逻辑详解env)。

## 工作原理(一次提问的完整链路)

```
学生提问
   │
   ▼
① 向量化问题  ── 用与知识库相同的向量化器(EMBED_BACKEND)把问题转成向量
   │
   ▼
② 语义检索    ── 在 ChromaDB 中按余弦相似度取 TOP_K 个最相关的文本块(RETRIEVE_TOP_K)
   │
   ▼
③ 相似度打分  ── 最高分 < RETRIEVE_MIN_SCORE → 拒答兜底(不调用大模型)
   │
   ▼
④ 大模型生成  ── DeepSeek 基于检索到的资料生成回答(未配置 Key 时走本地规则回答)
   │
   ▼
⑤ 流式返回    ── SSE 流式输出到前端,回答中带 [1][2] 角标,可点击查看来源
```

**配置参数在链路中的位置**:向量化器决定①②的"语言理解能力",阈值③决定"会不会拒答",大模型④决定"回答质量"。想调优系统,按这个顺序找参数。

## 目录结构

```
.
├── main.py                 # FastAPI 入口(启动时自动构建知识库)
├── app/
│   ├── config.py           # 全局配置(环境变量,所有参数集中在这里)
│   ├── scraper.py          # 数据采集:真实官网抓取 + 内置演示数据
│   ├── cleaning.py         # 文本清洗与分块
│   ├── embedding.py        # 向量化(可插拔后端:tfidf / bge-local)
│   ├── knowledge_base.py   # ChromaDB 知识库
│   ├── retriever.py        # 语义检索
│   ├── llm.py              # DeepSeek 大模型调用(含拒答提示词与本地规则回答)
│   ├── rag.py              # RAG 主流程(检索->生成/拒答)
│   ├── kb_builder.py       # 知识库构建管线
│   └── routers/            # FastAPI 路由与依赖
├── static/                 # 前端页面(原生 HTML/CSS/JS)
├── scripts/
│   ├── verify_config.py    # 校验 .env 配置是否正确加载
│   ├── probe_site.py       # 探测官网栏目结构
│   ├── build_kb.py         # 命令行构建知识库(支持 --real 真实抓取)
│   ├── smoke_test.py       # 离线冒烟测试(不需要 Key)
│   └── test_questions.py   # 线上问答测试(需要服务已启动)
├── data/
│   ├── site_sections.json  # 官网栏目配置(真实抓取时使用)
│   ├── demo/               # 可放入自定义演示数据 *.json
│   └── processed/          # 构建结果落盘
├── vector_db/              # ChromaDB 持久化目录
├── requirements.txt        # 核心依赖(必装)
├── requirements-embed.txt  # 可选:语义向量模型依赖(装不装取决于 EMBED_BACKEND)
└── .env.example            # 配置模板(复制为 .env 后按需修改)
```

## 快速开始

```bash
# 1. 安装核心依赖(注意:与"语义向量"依赖是两回事,见下方说明)
pip install -r requirements.txt

# 2. 复制配置模板并编辑
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
#    填入 DEEPSEEK_API_KEY=sk-xxxx(可选:不配置也能以离线模式跑通)

# 3. 校验配置是否正确加载(会打印关键配置项)
python scripts/verify_config.py

# 4. 启动
python main.py

# 5. 打开浏览器
#    http://127.0.0.1:8000
```

首次启动会自动构建知识库,页面右上角会显示文本块数量。点「重建知识库」可随时重新构建。

### 第一次安装的注意事项

- **Python 版本**:建议 **3.11+**(代码使用了 `str | None` 等新语法,至少需要 3.10)。可用 `python --version` 确认。
- **建议使用虚拟环境**,避免污染全局环境:
  ```bash
  python -m venv .venv
  .venv\Scripts\activate        # Windows
  # source .venv/bin/activate   # macOS / Linux
  pip install -r requirements.txt
  ```
- **两个 requirements 文件的分工**:
  | 文件 | 作用 | 什么时候装 |
  | --- | --- | --- |
  | `requirements.txt` | FastAPI、ChromaDB、jieba、scikit-learn 等核心依赖 | **必装** |
  | `requirements-embed.txt` | `sentence-transformers`(间接安装 transformers + torch,约几百 MB) | 想用语义向量化(`EMBED_BACKEND=bge-local`)时**才需要**;只用 TF-IDF 可以不装 |
- **国内网络建议用镜像源加速**:
  ```bash
  pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
- **pip 太旧会导致个别包安装失败**,先 `python -m pip install --upgrade pip`。
- **BGE 语义模型**默认从 HuggingFace 下载(~100MB),国内网络可能失败,见[常见问题](#常见问题)。

## 配置说明(.env)

所有配置都从 `.env` 读取(见 `app/config.py`),不配置时使用代码内置默认值,系统依然能跑。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 空 | DeepSeek API Key,在 [platform.deepseek.com](https://platform.deepseek.com) 申请。**留空时大模型不可用**,走本地规则回答/拒答 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | API 地址(兼容 OpenAI 接口,理论上可换其他服务) |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 模型名 |
| `EMBED_BACKEND` | `auto` | 向量化后端:`tfidf`(词频,离线零依赖) / `bge-local`(本地语义向量) / `auto`、`semantic`(bge-local 的别名,尝试语义、失败自动回退 TF-IDF) |
| `LOCAL_MODEL_PATH` | 空 | 本地 BGE 模型目录。不设置则自动从 HuggingFace 下载 `BAAI/bge-small-zh-v1.5` |
| `RETRIEVE_TOP_K` | `5` | 每次检索返回的候选文本块数(喂给大模型的资料条数) |
| `RETRIEVE_MIN_SCORE` | `0.15` | 相似度阈值,最高分低于该值时视为「无相关资料」,触发拒答兜底。**阈值越高越容易拒答** |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | 知识库文本分块大小与相邻块重叠字数。**修改后需重建知识库** |
| `DEMO_MODE` | `true` | `true` 用内置演示数据(离线可跑);`false` 抓取真实官网(`data/site_sections.json` 配置栏目)。模板给了 `false`,不配置时才是 `true` |
| `SCRAPE_MAX_PER_SECTION` / `SCRAPE_MAX_TOTAL` | `300` / `3000` | 真实抓取时:每个栏目最多详情页数、整站最多文档总数 |
| `SCRAPE_WORKERS` | `6` | 抓取并发线程数(对目标站点请保持适度,避免给对方服务器压力) |
| `HISTORY_MAX_TURNS` / `HISTORY_MAX_CHARS` | `8` / `2000` | 多轮对话:传给大模型的最近 N 轮对话、总字符上限 |
| `CHROMA_COLLECTION` | `campus_knowledge` | ChromaDB 集合名(一般不用改) |

## 配置逻辑详解(.env)

### 1. 大模型配置(DeepSeek)

- 系统通过 OpenAI 兼容接口调用 DeepSeek,`DEEPSEEK_API_KEY` 有值且不是模板值 `sk-你的key` 时,`llm_ready=True`。
- **未配置 Key 不是报错**:检索正常进行,回答环节退回纯本地规则回答(离线可演示全流程)。页面右上角状态栏悬停可看到「大模型未配置」。
- 只改 `DEEPSEEK_*` 无需重建知识库(不影响检索)。

### 2. 向量化后端(EMBED_BACKEND)—— 最影响检索效果的一项

| 取值 | 效果 | 依赖 |
| --- | --- | --- |
| `tfidf` | jieba 分词 + 词频统计,离线零依赖,对同义词理解有限 | 无 |
| `bge-local` | 本地中文语义向量(BAAI/bge-small-zh-v1.5,384 维),理解同义表述,检索更准 | `requirements-embed.txt` |
| `auto`(默认) | 优先尝试 `bge-local`,未安装依赖/模型加载失败时**静默回退 TF-IDF**,保证系统不因配置崩掉 | 视情况 |

**⚠️ 切换 `EMBED_BACKEND` 或更换模型后,必须重建知识库**(`POST /api/kb/rebuild` 或页面右上角点「重建知识库」)。因为新旧向量维度/分布不同,混合入库会导致检索结果混乱。未重建时 `/api/kb/stats` 会提示「嵌入器不一致」。

**模型下载**:不设置 `LOCAL_MODEL_PATH` 时,首次使用自动从 HuggingFace 下载 `BAAI/bge-small-zh-v1.5`。建议提前下载到本地目录(如 `models/bge-small-zh-v1.5`),然后在 `.env` 里指定:
```
LOCAL_MODEL_PATH=models/bge-small-zh-v1.5
```
离线环境也能用。

### 3. 检索与拒答(RETRIEVE_TOP_K / RETRIEVE_MIN_SCORE)

- `RETRIEVE_TOP_K` 决定每次提问取几条资料喂给大模型,越大回答资料越全,但也可能混入不相关内容。
- `RETRIEVE_MIN_SCORE` 是安全阀:相似度太低说明知识库里没有相关内容,此时**不调用大模型**,直接拒答并建议官方渠道——这是防止 AI 编造的关键设计。
- 调优建议:出现「未检索到相关资料」但你觉得知识库里明明有 → 把阈值调低(示例值 0.15);回答总引用无关资料 → 调高阈值。

### 4. 知识库构建(CHUNK_* / DEMO_MODE)

- `CHUNK_SIZE`/`CHUNK_OVERLAP` 控制文本怎么切块:块太小检索粒度细但上下文可能不完整,块太大容易把无关内容混在一起。改这两个参数后**必须重建知识库**。
- `DEMO_MODE=true`(默认)时,启动自动用 `app/scraper.py` 内置的虚构演示文档建库,不开真实网站也能体验完整功能。接真实数据见下文。

### 5. 多轮对话(HISTORY_*)

- 前端会把最近几轮对话随问题一起发给后端,后端按 `HISTORY_MAX_TURNS`/`HISTORY_MAX_CHARS` 截断后拼进大模型上下文。调大可以提升追问连贯性,但更费 token。

## 接入真实官网

1. 编辑 `data/site_sections.json`,按「栏目名 -> 页面路径列表」配置(已预置广州新华学院主站/招生办/新闻中心栏目)。
2. 列表页(如 `zsxx/zsdt.htm`)会自动深度抓取其下的详情页;单页(如 `xxgk/xxjj.htm`)直接作为一篇文档入库。
3. 将 `.env` 中 `DEMO_MODE` 设为 `false`,然后:

```bash
python scripts/build_kb.py --real
```

抓取结果会落盘到 `data/processed/pages_*.json`,便于复查。也可以直接进网页点「重建知识库」。

> 注意:抓取学校官网请控制频率(脚本已内置 0.25s/页限速),并仅用于论文研究用途。

## 提升检索质量(可选)

TF-IDF 是词频统计,对同义词、口语化表述理解有限。安装语义向量模型后可显著提升检索效果:

```bash
pip install -r requirements-embed.txt
```

随后在 `.env` 设置 `EMBED_BACKEND=bge-local`(建议同时设置 `LOCAL_MODEL_PATH` 指向本地模型目录),并**重建知识库**。

## API 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/chat` | 智能问答:`{"question": "学校什么时候放暑假?"}` |
| POST | `/api/chat/stream` | 流式问答(SSE,前端默认走这个) |
| POST | `/api/kb/rebuild` | 重建知识库(重新采集 + 向量化 + 入库) |
| GET | `/api/kb/stats` | 知识库统计(文本块数、栏目分布、向量化后端等) |
| GET | `/api/health` | 健康检查 |
| GET | `/` , `/static/*` | 前端页面 |

交互式文档(启动后): <http://127.0.0.1:8000/docs>

## 测试

```bash
# 校验配置是否正确加载
python scripts/verify_config.py

# 离线冒烟测试:构建知识库 + 语义检索 + RAG 问答 + 拒答兜底(不需要 Key)
python scripts/smoke_test.py

# 线上问答测试:需先启动服务
python main.py
# 另开一个终端:
python scripts/test_questions.py
```

## 常见问题

**Q1:启动时报 `未安装 transformers/torch` 或语义模型加载失败**
`EMBED_BACKEND` 默认 `auto`,会尝试加载语义模型。两种解法:
- 想用语义向量:执行 `pip install -r requirements-embed.txt`(若网络差,模型下载见 Q5);
- 不想装:`.env` 里设 `EMBED_BACKEND=tfidf` 强制用 TF-IDF。`auto` 模式下即使加载失败也会自动回退 TF-IDF,一般不影响启动。

**Q2:切换向量化后端后,页面提示「嵌入器不一致,请重建知识库」**
正常现象。旧知识库的向量是用别的后端生成的,维度/分布不同,直接混用会导致检索错乱。点页面右上角「重建知识库」或 `POST /api/kb/rebuild` 即可。

**Q3:回答总是「未检索到相关资料」**
- 检查 `RETRIEVE_MIN_SCORE` 是否过高(本仓库 `.env` 里是 `0.62`,明显高于默认 `0.15`),调低后重启;
- 确认知识库里确实有相关内容(右上角看文本块数,或 `/api/kb/stats`);
- 若刚切换过向量化后端,先重建知识库(见 Q2)。

**Q4:回答是固定的模板话术,不像大模型生成的**
说明 `DEEPSEEK_API_KEY` 没配置或无效,系统走了「未配置 Key 时的本地规则回答」。检查 `.env` 里的 Key 是否为空或仍是 `sk-你的key`,然后重启;`python scripts/verify_config.py` 会直接告诉你 `llm_ready` 是真是假。

**Q5:BGE 模型从 HuggingFace 下载失败/极慢(国内网络)**
- 方案一:用镜像,下载前设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`;
- 方案二:手动下载 `BAAI/bge-small-zh-v1.5` 到本地目录(可用 `huggingface-cli download` 或直接从镜像站下文件),然后在 `.env` 设置 `LOCAL_MODEL_PATH=你的本地目录`。

**Q6:端口 8000 被占用**
改启动端口:`uvicorn main:app --port 8001`,或改 `main.py` 末尾的 `port=8000`。前端请求的是相对路径 `/api/...`,换端口无需改前端。

**Q7:首次启动特别慢**
正常。首次启动要加载向量化模型(语义模型约 1-2 分钟)并构建知识库。日志显示 `Application startup complete` 即就绪;之后再启动会快很多。

**Q8:Windows 命令行中文乱码**
控制台编码问题,不影响程序。执行 `chcp 65001` 切换 UTF-8 后再运行,或把日志重定向到文件查看。

**Q9:修改了 `CHUNK_SIZE` 等知识库参数,但检索结果没变**
分块参数只在**构建知识库时**生效,修改后必须重建知识库(见 Q2)。

