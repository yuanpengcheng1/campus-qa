# 基于 FastAPI 的校园智能问答系统

面向校园学生的 **RAG(检索增强生成)智能问答系统**:从学校官网采集公开信息,构建向量知识库,学生提问后系统检索最相关的资料并调用大模型生成回答。检索不到时明确拒答并建议官方渠道,防止 AI 编造。

**核心亮点:两阶段混合检索优化** —— BM25 关键词检索与向量语义检索双路并行,RRF 融合后由本地 cross-encoder 模型精排,并把完整的检索过程可视化展示给用户。

## 功能特性

1. **数据采集** —— 从学校官网(默认配置广州新华学院 `www.xhsysu.edu.cn`、招生办、教务、新闻中心等栏目)抓取公开信息;内置演示数据供离线开发。
2. **知识库构建** —— 文本清洗 → 分块 → 向量化 → 存入 ChromaDB,同步构建 BM25 稀疏索引;支持从抓取缓存一键重建。
3. **混合检索** —— 问题同时走 **BM25 关键词检索(稀疏路)** 与 **向量语义检索(稠密路)**,经 **RRF(Reciprocal Rank Fusion)** 融合得到候选集。
4. **重排序** —— 本地 cross-encoder 模型 `gte-reranker-modernbert-base` 对候选精排,把最相关的资料排到最前(未配置模型时自动降级)。
5. **大模型生成** —— 通过 OpenAI 兼容接口调用大模型(DeepSeek / mimo 均可),基于检索资料生成带来源角标 `[1][2]` 的回答;支持流式输出与多轮对话。
6. **拒答兜底** —— 检索相似度低于阈值时不调用大模型,明确告知信息暂缺并建议官方渠道。
7. **过程可解释** —— 前端回答下方可展开「检索过程」面板,查看双路检索分数、重排前后排名变化与各阶段耗时,是论文实验与答辩演示的直观素材。

## 技术栈

| 层 | 技术 |
| --- | --- |
| 后端 | Python 3.11、FastAPI、Uvicorn |
| 向量库 | ChromaDB(余弦相似度) |
| 向量化 | jieba + TF-IDF(离线零依赖) / BAAI/bge-small-zh-v1.5(本地语义向量,可选) |
| 稀疏检索 | BM25(jieba 分词自实现,零新增依赖) |
| 重排序 | Alibaba-NLP/gte-reranker-modernbert-base(本地 cross-encoder,可选) |
| 大模型 | DeepSeek / mimo 等 OpenAI 兼容接口(不配置 Key 也可离线演示) |
| 前端 | 原生 HTML / CSS / JavaScript(无第三方前端依赖) |

## 系统架构与工作原理

```
学生提问
   │
   ▼
① 向量化问题  ── 用与知识库相同的向量化器(EMBED_BACKEND)把问题转成向量
   │
   ▼
② 双路并行检索 ──
   ├─ 稀疏路:BM25 关键词检索(jieba 分词,精确匹配专有名词/编号)
   └─ 稠密路:ChromaDB 余弦相似度(理解同义/口语化表述)
   │
   ▼
③ RRF 融合    ── 按排名加权 1/(k+rank) 融合两路结果,取 TOP_CANDIDATES 个候选
   │
   ▼
④ 重排序      ── gte-reranker 交叉编码器对候选精排,取 TOP_K(RETRIEVE_TOP_K)
   │
   ▼
⑤ 相似度打分  ── 最高分 < RETRIEVE_MIN_SCORE → 拒答兜底(不调用大模型)
   │
   ▼
⑥ 大模型生成  ── 基于检索资料生成回答(未配置 Key 时走本地规则回答)
   │
   ▼
⑦ 流式返回    ── SSE 流式输出,回答带 [1][2] 来源角标;附「检索过程」面板
```

## 目录结构

```
.
├── main.py                 # FastAPI 入口(启动时自动构建知识库)
├── app/
│   ├── config.py           # 全局配置(环境变量,所有参数集中在这里)
│   ├── scraper.py          # 数据采集:真实官网抓取 + 内置演示数据
│   ├── cleaning.py         # 文本清洗与分块
│   ├── embedding.py        # 向量化(可插拔后端:tfidf / bge-local)
│   ├── knowledge_base.py   # ChromaDB 知识库封装
│   ├── bm25.py             # BM25 稀疏检索(关键词路,索引持久化)
│   ├── fusion.py           # RRF 融合(稀疏/稠密结果按排名加权合并)
│   ├── reranker.py         # 本地 cross-encoder 重排(懒加载 + 降级)
│   ├── retriever.py        # 检索器(单路 / 混合检索,含 trace 构造)
│   ├── llm.py              # 大模型调用(OpenAI 兼容,含拒答提示词与本地兜底)
│   ├── rag.py              # RAG 主流程(检索 -> 生成 / 拒答)
│   ├── kb_builder.py       # 知识库构建管线(同步重建 BM25 索引)
│   └── routers/            # FastAPI 路由与依赖注入
├── static/                 # 前端页面(原生 HTML/CSS/JS)
├── scripts/
│   ├── verify_config.py    # 校验 .env 配置是否正确加载
│   ├── probe_site.py       # 探测官网栏目结构
│   ├── build_kb.py         # 命令行抓取官网并构建知识库(--real)
│   ├── build_from_cache.py # 从抓取缓存重建知识库(避免重复抓取,支持 --limit)
│   ├── smoke_test.py       # 离线冒烟测试(不需要 Key)
│   └── test_questions.py   # 线上问答测试(需要服务已启动)
├── data/
│   ├── site_sections.json  # 官网栏目配置(真实抓取时使用)
│   ├── processed/          # 抓取/构建结果落盘(pages_*.json)
│   └── bm25_index.pkl      # BM25 稀疏索引(构建知识库时生成)
├── vector_db/              # ChromaDB 持久化目录
├── tests/                  # pytest 测试(30 个用例)
├── requirements.txt        # 核心依赖(必装)
├── requirements-embed.txt  # 可选:语义向量模型依赖
└── .env.example            # 配置模板(复制为 .env 后按需修改)
```

## 快速开始

```bash
# 1. 安装核心依赖(建议虚拟环境 + 国内镜像)
python -m venv .venv
.venv\Scripts\activate            # Windows;macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 复制配置模板并编辑(填入大模型 API Key,可留空离线运行)
copy .env.example .env           # Windows;macOS/Linux 用 cp

# 3. 校验配置
python scripts/verify_config.py

# 4. 启动服务
python main.py

# 5. 浏览器访问
#    http://127.0.0.1:8000
```

首次启动若知识库为空会自动构建(演示数据)。页面右上角显示文本块数量,点「重建知识库」可重新构建。

> 建议 Python 3.11+(代码使用 `str | None` 等语法,最低 3.10)。

## 配置说明(.env)

所有配置从 `.env` 读取(见 `app/config.py`),不配置时使用默认值,系统依然能跑。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 空 | 大模型 API Key(OpenAI 兼容)。**留空时大模型不可用**,走本地规则回答/拒答 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | API 地址,可换其他兼容服务(如 `https://api.nengpa.com/v1`) |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 模型名(如 `mimo-v2.5`) |
| `EMBED_BACKEND` | `auto` | 向量化后端:`tfidf` / `bge-local` / `auto`(尝试语义、失败回退 TF-IDF) |
| `LOCAL_MODEL_PATH` | 空 | 本地 BGE 模型目录(不设置则从 HuggingFace 下载) |
| `RETRIEVE_TOP_K` | `5` | 重排后喂给大模型的资料条数 |
| `RETRIEVE_MIN_SCORE` | `0.15` | 相似度阈值,低于该值触发拒答兜底。**阈值越高越容易拒答** |
| `HYBRID_ENABLED` | `true` | 混合检索总开关(`false` 退回单路向量检索) |
| `RRF_K` | `60` | RRF 融合常数(越小排名靠前的文档权重越大) |
| `RETRIEVE_CANDIDATES` | `20` | RRF 融合后送入重排的候选数 |
| `RERANK_ENABLED` | `true` | 本地重排开关 |
| `RERANK_LOCAL_PATH` | 空 | 本地重排模型目录(`gte-reranker-modernbert-base`),**仅支持本地路径**,不配置则跳过重排 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | 文本分块大小与重叠。**修改后需重建知识库** |
| `DEMO_MODE` | `true` | `true` 用内置演示数据;`false` 抓取真实官网 |
| `SCRAPE_MAX_PER_SECTION` / `SCRAPE_MAX_TOTAL` | `300` / `3000` | 真实抓取:每栏目最多页数、整站最多文档数 |
| `SCRAPE_WORKERS` | `6` | 抓取并发线程数(对目标站点请保持适度) |
| `HISTORY_MAX_TURNS` / `HISTORY_MAX_CHARS` | `8` / `2000` | 多轮对话:传给大模型的最近轮数与字符上限 |
| `CHROMA_COLLECTION` | `campus_knowledge` | ChromaDB 集合名(一般不用改) |

### 配置要点

- **大模型**:`llm_ready=True` 时未命中资料会尝试大模型常识回答;未配置 Key 时检索照常,回答退回本地规则。
- **向量化后端切换后必须重建知识库**(新旧向量维度/分布不同)。未重建时 `/api/kb/stats` 会提示「嵌入器不一致」。
- **调优**:频繁「未检索到相关资料」→ 调低 `RETRIEVE_MIN_SCORE`;回答总引用无关资料 → 调高。

## 知识库构建

### 方式一:抓取真实官网(慢,数据新)

```bash
python scripts/build_kb.py --real    # 需要 .env 中 DEMO_MODE=false
```

抓取结果落盘到 `data/processed/pages_*.json`。也可在网页点「重建知识库」。

### 方式二:从抓取缓存重建(快,推荐)

官网改版或重复抓取成本高时,直接用已落盘的缓存数据重建,无需重新抓取:

```bash
python scripts/build_from_cache.py           # 全部缓存(按 url 去重)
python scripts/build_from_cache.py --limit 500   # 只取前 500 篇快速试跑
```

> 抓取学校官网请控制频率(脚本已内置 0.25s/页限速),仅用于论文研究用途。

## 混合检索与重排序

系统默认开启两阶段混合检索,相比单路向量检索:

- **召回互补**:专有名词、编号、简称(如"教务系统"、"2026 招生计划")由稀疏路精确召回;同义词、口语化表述由稠密路语义召回;
- **精排提准**:重排把最相关的资料排到最前,减少不相关内容混入大模型上下文;
- **过程可见**:前端「检索过程」面板展示双路分数、重排前后排名变化(↑↓)与各阶段耗时。

启用本地重排:

```bash
# 1. 下载 gte-reranker-modernbert-base(约 575MB,从 HuggingFace 或镜像站)
# 2. .env 配置:
#    RERANK_ENABLED=true
#    RERANK_LOCAL_PATH=C:\path\to\gte-reranker-modernbert-base
# 3. 重启服务
```

> 未配置 `RERANK_LOCAL_PATH` 时重排自动跳过(退化为"混合检索不重排");`HYBRID_ENABLED=false` 完全退回单路向量检索。重排模型懒加载,首次提问加载约 1-2 秒,CPU 下每次重排约 2-3 秒。

## 前端交互

- **流式输出**:SSE 逐字渲染,可随时「停止生成」;
- **多轮对话**:前端自动携带最近 8 轮历史,追问"那什么时候开学?"也能理解;
- **来源角标**:回答中的 `[1][2]` 可点击展开来源列表(标题、栏目、相似度、原文链接);
- **检索过程面板**:每轮回答下方可展开,查看检索全链路(见上文)。

## API 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/chat` | 智能问答(非流式),返回 `answer`、`sources`、`trace` |
| POST | `/api/chat/stream` | 流式问答(SSE,前端默认走这个) |
| POST | `/api/kb/rebuild` | 重建知识库(重新采集 + 向量化 + 入库) |
| GET | `/api/kb/stats` | 知识库统计(块数、栏目分布、向量化后端、一致性告警) |
| GET | `/api/health` | 健康检查 |

`/api/chat` 响应中的 `trace` 字段为检索过程明细(各阶段耗时、候选文档分数、重排模式),是前端「检索过程」面板的数据来源,也可用于论文实验数据采集。

## 测试

```bash
python -m pytest tests/ -q        # 30 个用例,全部通过
python scripts/smoke_test.py      # 离线冒烟测试(构建->检索->问答->拒答全流程)
python scripts/test_questions.py  # 线上问答测试(需服务已启动)
```

测试覆盖:文本清洗分块、BM25 索引、RRF 融合、重排降级链、RAG 主流程、API 接口(trace 字段)等。测试环境强制使用 TF-IDF 并禁用重排,无需下载模型即可运行。

## 论文写作参考(毕业设计)

本系统为毕业设计论文提供了完整的技术主线与实验素材,以下内容可直接作为论文摘要、绪论、实验章节的写作依据。

### 创新点提炼(可直接用于摘要/绪论)

1. **两阶段混合检索优化** —— 针对单一向量检索对专有名词、编号、简称召回不稳定的问题,提出 **BM25 稀疏检索 + 向量稠密检索双路并行、RRF(Reciprocal Rank Fusion)融合** 的召回策略。稀疏路精确匹配关键词,稠密路理解语义近义,两者互补提升召回覆盖;
2. **交叉编码器重排序** —— 在融合召回的基础上,引入本地 cross-encoder 模型 `gte-reranker-modernbert-base` 对候选做二次精排,将最相关文档提升至上下文前列,改善大模型输入质量(实测中相关文档排名可从第 3 位提升至第 1 位);
3. **检索过程可视化(可解释性)** —— 前端「检索过程」面板完整展示双路检索分数、RRF 融合、重排前后排名变化与各阶段耗时,使 RAG 系统的检索链路透明可追溯,是传统黑盒问答系统不具备的可解释性设计;
4. **拒答兜底防幻觉机制** —— 相似度低于阈值时不调用大模型、明确建议官方渠道,从工程上规避大模型"编造校园信息"的风险,是面向校园场景的实用安全设计。

### 论文章节结构建议

| 章节 | 主要内容 | 可用的系统素材 |
| --- | --- | --- |
| 第一章 绪论 | 研究背景与意义、国内外研究现状(RAG / 向量检索 / 重排序)、论文结构 | 本 README「功能特性」「创新点」 |
| 第二章 相关技术 | 大语言模型、RAG 原理、向量检索与 BM25、交叉编码器、FastAPI | 「技术栈」「系统架构」 |
| 第三章 需求分析与总体设计 | 功能需求、非功能需求、总体架构、模块划分 | 「系统架构与工作原理」「目录结构」 |
| 第四章 详细设计与实现 | 数据采集、知识库构建、混合检索、重排序、问答生成、前端 | 各模块代码 + 检索链路图 |
| 第五章 系统测试与分析 | 功能测试、检索质量对比实验、性能分析、拒答测试 | 见下方「实验设计」 |
| 第六章 总结与展望 | 工作总结、不足与改进方向(如引入评估体系、知识图谱等) | —— |

### 实验设计与数据采集

**对比实验(检索质量)**:人工构造 20-30 个典型问题(招生、教务、放假、专业介绍等),分别用三种配置检索,人工判定 top-5 中是否命中正确答案:

| 配置 | 设置方法 | 考察点 |
| --- | --- | --- |
| 单路向量检索(基线) | `.env` 设 `HYBRID_ENABLED=false`、`RERANK_ENABLED=false` | 基线召回 |
| 混合检索(不重排) | `HYBRID_ENABLED=true`、`RERANK_ENABLED=false` | RRF 融合的贡献 |
| 混合检索 + 重排 | 全部默认开启 | 重排的贡献 |

- **证据采集**:提问后展开前端「检索过程」面板截图,展示重排前后排名变化(↑↓ 箭头、绿色高亮);
- **数据导出**:`/api/chat` 响应的 `trace` 字段包含各阶段耗时与候选分数,可批量采集做性能对比表;
- **拒答验证**:用知识库中不存在的问题(如"2027 年食堂招标价格")验证拒答兜底,截图回答文案。

**性能分析**:`trace.stages` 中记录了向量化 / BM25 / 向量检索 / RRF 融合 / 重排各阶段毫秒级耗时,可直接整理为性能表格。

### 论文可直接引用的素材清单

- 系统架构图、检索链路图(本 README「系统架构与工作原理」)
- 问答界面截图(流式输出、来源角标、多轮对话)
- 检索过程面板截图(混合检索可视化)
- 线上测试输出(`python scripts/test_questions.py` 的 PASS/FAIL 记录)
- 测试报告(`python -m pytest tests/ -q` 的 30 用例全绿结果)

## 常见问题

**Q1:启动报错 `No module named 'xxx'`**
未安装依赖。`pip install -r requirements.txt`;要用语义向量还需 `pip install -r requirements-embed.txt`。

**Q2:修改了 `CHUNK_SIZE` / `EMBED_BACKEND` 但没效果**
分块与向量化参数只在**构建知识库时**生效,修改后必须重建知识库(见「知识库构建」)。

**Q3:页面右上角提示「嵌入器已变更」**
当前向量化后端与知识库构建时不一致,重建知识库即可(见「配置要点」)。

**Q4:检索不到资料、总是拒答**
调低 `RETRIEVE_MIN_SCORE`(默认 0.15);或确认知识库已用真实数据构建而非空库/演示数据。

**Q5:点「查看原文」部分页面打不开**
官网改版会导致历史抓取的栏目页链接失效(详情页 `info/xxx/xxx.htm` 一般仍有效)。重新抓取官网可更新链接;个别来源无链接是抓取时未记录到 url,属正常现象。

**Q6:大模型回答是"演示模式"文案**
未配置 `DEEPSEEK_API_KEY` 或 Key 是模板值。配置有效 Key 后重启。

**Q7:Windows 命令行中文乱码**
控制台编码问题,不影响程序。执行 `chcp 65001` 后运行,或把日志重定向到文件查看。

**Q8:端口 8000 被占用**
`uvicorn main:app --port 8001`,或改 `main.py` 末尾的 `port=8000`。前端请求相对路径,换端口无需改前端。


