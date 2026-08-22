/* 校园智能问答系统 —— 前端交互逻辑 v2
   P0: 内联来源角标、消息操作条(复制/重新生成/点赞点踩)
   P1: 多行输入框、流式停止按钮
   P2-7: 运维降噪(重建按钮隐藏、告警不向学生暴露)
*/
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);

  const form = $("#chat-form");
  const input = $("#question");
  const sendBtn = $("#send-btn");
  const thread = $("#thread");
  const empty = $("#empty");
  const toast = $("#toast");
  const kbPill = $("#kb-pill");
  const kbStatus = $("#kb-status");
  const rebuildBtn = $("#btn-rebuild");

  const HISTORY_MAX_TURNS = 8;
  let history = [];
  let busy = false;
  let abortController = null; // P1: 用于停止流式

  /* ---------- 工具 ---------- */
  const escapeHtml = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // P0-1: 把回答里的 [1][2] 角标渲染成可点击的上标
  function renderInlineRefs(text, sources) {
    if (!sources || !sources.length) return text;
    return text.replace(
      /\[(\d+)\]/g,
      (m, num) => {
        const idx = parseInt(num) - 1;
        if (idx < 0 || idx >= sources.length) return m;
        const title = escapeHtml(sources[idx].title || `来源${num}`);
        return `<sup class="ref-cite" data-idx="${idx}">${num}</sup>`;
      }
    );
  }

  function renderInline(text, sources) {
    let s = text
      .replace(
        /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener">$1</a>'
      )
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
    s = renderInlineRefs(s, sources);
    return s;
  }

  function renderBlock(block, sources) {
    const lines = block.split("\n");
    const h = lines[0].match(/^(#{1,4})\s+(.*)/);
    if (h && lines.length === 1) {
      const lv = h[1].length;
      return `<h${lv}>${renderInline(h[2], sources)}</h${lv}>`;
    }
    if (lines.length > 1 && lines.every((l) => /^\s*[-*]\s+/.test(l))) {
      return `<ul>${lines
        .map((l) => `<li>${renderInline(l.replace(/^\s*[-*]\s+/, ""), sources)}</li>`)
        .join("")}</ul>`;
    }
    if (lines.length > 1 && lines.every((l) => /^\s*\d+\.\s+/.test(l))) {
      return `<ol>${lines
        .map((l) => `<li>${renderInline(l.replace(/^\s*\d+\.\s+/, ""), sources)}</li>`)
        .join("")}</ol>`;
    }
    if (lines.every((l) => /^&gt;\s?/.test(l))) {
      return `<blockquote>${renderInline(
        lines.map((l) => l.replace(/^&gt;\s?/, "")).join("<br>"), sources
      )}</blockquote>`;
    }
    return renderInline(lines.join("\n"), sources).replace(/\n/g, "<br>");
  }

  function renderMarkdown(text, sources) {
    const esc = escapeHtml(text);
    return esc
      .split(/\n{2,}/)
      .map((b) => renderBlock(b, sources))
      .join("<br><br>");
  }

  function showToast(msg) {
    toast.textContent = msg;
    toast.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => (toast.hidden = true), 4000);
  }

  /* ---------- P0-2: 来源面板(内联, 按钮组下面) ---------- */
  function buildSourcesPanel(sources) {
    if (!sources || !sources.length) return "";
    const items = sources
      .map((s, i) => {
        const title = escapeHtml(s.title || "未命名");
        const cat = escapeHtml(s.category || "");
        const score = (s.score * 100).toFixed(0);
        const link = s.url
          ? ` <a href="${escapeHtml(s.url)}" target="_blank" rel="noopener" class="src-link">查看原文</a>`
          : "";
        return `<div class="src-item">
          <span class="src-num">${i + 1}</span>
          <span class="src-body"><b>${title}</b>${cat ? " · " + cat : ""} · ${score}%${link}</span>
        </div>`;
      })
      .join("");
    return `<div class="src-panel">${items}</div>`;
  }

  /* ---------- P0-2: 操作条 ---------- */
  function buildActionBar(msgDiv, answerText, sources, question) {
    const bar = document.createElement("div");
    bar.className = "action-bar";

    // 复制
    const copyBtn = document.createElement("button");
    copyBtn.className = "act-btn";
    copyBtn.title = "复制回答";
    copyBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/></svg>`;
    copyBtn.onclick = () => {
      if (copyBtn.classList.contains("copied")) return; // 已复制状态忽略重复点击
      navigator.clipboard
        .writeText(answerText)
        .then(() => {
          copyBtn.classList.add("copied");
          copyBtn.dataset.origHtml = copyBtn.innerHTML;
          copyBtn.innerHTML = "已复制";
          clearTimeout(copyBtn._resetT);
          copyBtn._resetT = setTimeout(() => {
            copyBtn.classList.remove("copied");
            copyBtn.innerHTML = copyBtn.dataset.origHtml;
            copyBtn.title = "复制回答";
          }, 1500);
        })
        .catch(() => showToast("复制失败,请重试"));
    };

    // 重新生成
    const regenBtn = document.createElement("button");
    regenBtn.className = "act-btn";
    regenBtn.title = "重新生成";
    regenBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M1 4v6h6"/><path d="M23 20v-6h-6"/><path d="M20.49 9A9 9 0 005.64 5.64L1 10m22 4l-4.64 4.36A9 9 0 013.51 15"/></svg>`;
    regenBtn.onclick = () => {
      if (busy) return; // 上一次请求未完成时忽略,避免并发请求
      msgDiv.remove();
      ask(question, true); // fromRegen=true: 不重复写入用户消息、不清空输入框
    };

    // 点赞
    const likeBtn = document.createElement("button");
    likeBtn.className = "act-btn";
    likeBtn.title = "有帮助";
    likeBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M14 9V5a3 3 0 00-6 0v1H3a1 1 0 00-1 1v10a1 1 0 001 1h11l3-7h-1z"/></svg>`;
    likeBtn.onclick = () => { likeBtn.classList.toggle("active"); showToast("感谢反馈"); };

    // 点踩
    const dislikeBtn = document.createElement("button");
    dislikeBtn.className = "act-btn";
    dislikeBtn.title = "不准确";
    dislikeBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M10 15V19a3 3 0 006 0v-1h5a1 1 0 001-1V8a1 1 0 00-1-1h-11l-3 7h1z"/></svg>`;
    dislikeBtn.onclick = () => { dislikeBtn.classList.toggle("active"); showToast("感谢反馈"); };

    bar.append(copyBtn, regenBtn, likeBtn, dislikeBtn);
    return bar;
  }

  /* ---------- 检索过程面板(混合检索可视化) ---------- */
  const STAGE_NAMES = {
    vectorize: "向量化",
    vector: "向量检索",
    bm25: "关键词检索(BM25)",
    rrf_fusion: "结果融合(RRF)",
    rerank: "重排序",
  };
  const RERANK_MODES = {
    local: "本地模型重排",
    skipped_no_model: "未配置重排模型,已跳过",
    skipped_error: "重排失败,已降级",
    disabled: "重排未启用",
  };

  function buildTracePanel(trace) {
    const stages = (trace && trace.stages) || [];
    const cands = (trace && trace.candidates) || [];
    if (!stages.length && !cands.length) return "";
    const totalMs = stages.reduce((a, s) => a + (s.elapsed_ms || 0), 0) || 1;

    const stageRows = stages
      .map((s) => {
        const name = STAGE_NAMES[s.name] || s.name;
        const w = Math.max(2, Math.round(((s.elapsed_ms || 0) / totalMs) * 100));
        const extra =
          s.hits != null
            ? `${s.hits} 条`
            : s.candidates != null
              ? `${s.candidates} 条`
              : "";
        return `<div class="trace-stage">
          <span class="trace-stage-name">${name}${extra ? `<em>${extra}</em>` : ""}</span>
          <span class="trace-stage-bar"><i style="width:${w}%"></i></span>
          <span class="trace-stage-ms">${s.elapsed_ms}ms</span>
        </div>`;
      })
      .join("");

    const modeText = RERANK_MODES[trace.rerank_mode] || trace.rerank_mode || "";
    const modeBadge = modeText
      ? `<div class="trace-mode">重排:${escapeHtml(modeText)}</div>`
      : "";

    const candRows = cands
      .map((c) => {
        const rb = c.rank_before;
        const ra = c.rank_after;
        let move = "";
        if (rb != null && ra != null) {
          if (ra < rb) move = '<span class="trace-up" title="排名上升">↑</span>';
          else if (ra > rb) move = '<span class="trace-down" title="排名下降">↓</span>';
          else move = '<span class="trace-eq">=</span>';
        }
        const hit = rb != null && ra != null && ra <= 5 && rb > 5 ? " trace-top" : "";
        return `<tr class="${hit}">
          <td class="trace-rank">${rb != null ? `${rb}→${ra}` : "-"} ${move}</td>
          <td class="trace-title">${escapeHtml(c.title || "")}</td>
          <td>${c.score_dense != null ? c.score_dense.toFixed(2) : "-"}</td>
          <td>${c.score_sparse != null ? c.score_sparse.toFixed(1) : "-"}</td>
          <td>${c.score_rrf != null ? c.score_rrf.toFixed(4) : "-"}</td>
        </tr>`;
      })
      .join("");

    return `<details class="trace-panel">
      <summary>检索过程 <span class="trace-total">共 ${totalMs}ms</span></summary>
      ${modeBadge}
      <div class="trace-stages">${stageRows}</div>
      ${
        candRows
          ? `<table class="trace-table">
          <thead><tr><th>排名</th><th>候选文档</th><th>向量分</th><th>关键词分</th><th>RRF 分</th></tr></thead>
          <tbody>${candRows}</tbody>
        </table>`
          : ""
      }
    </details>`;
  }

  /* ---------- 消息渲染 ---------- */
  function addMessage(role, html, meta) {
    empty.hidden = true;
    thread.hidden = false;
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.innerHTML = `
      <div class="avatar">${role === "user" ? "你" : "答"}</div>
      <div class="bubble">${html}${
        meta ? `<div class="meta">${escapeHtml(meta)}</div>` : ""
      }</div>`;
    thread.appendChild(div);
    scrollBottom();
    return div;
  }

  function addTyping() {
    const div = document.createElement("div");
    div.className = "msg bot";
    div.innerHTML = `
      <div class="avatar">答</div>
      <div class="bubble"><span class="typing-dots"><span></span><span></span><span></span></span></div>`;
    thread.appendChild(div);
    scrollBottom();
    return div;
  }

  function scrollBottom() {
    requestAnimationFrame(() => {
      // 整页滚动:滚到文档底部,最新消息出现在吸底输入框上方
      window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
    });
  }

  function setBusy(v) {
    busy = v;
    input.disabled = v;
    sendBtn.disabled = v;
  }

  // P1: 自动增高 textarea
  function autoResize() {
    input.style.height = "auto";
    const maxH = 120;
    input.style.height = Math.min(input.scrollHeight, maxH) + "px";
  }

  /* ---------- SSE 流式(支持 AbortController 停止) ---------- */
  async function streamChat(payload, onDelta, signal) {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    if (!resp.body) throw new Error("浏览器不支持流式读取");
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let doneEvent = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const part of parts) {
        for (const line of part.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const ev = JSON.parse(line.slice(5).trim());
          if (ev.delta != null) onDelta(ev.delta);
          else if (ev.error) throw new Error(ev.error);
          else if (ev.done) doneEvent = ev;
        }
      }
    }
    return doneEvent;
  }

  async function plainChat(payload) {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  /* ---------- 问答 ---------- */
  async function ask(question, fromRegen) {
    if (busy) return;
    const q = (question || input.value).trim();
    if (!q) return;
    if (!fromRegen) {
      input.value = "";
      addMessage("user", escapeHtml(q));
    }
    autoResize();
    setBusy(true);

    const typing = addTyping();
    const bubble = typing.querySelector(".bubble");
    let acc = "";
    let stopped = false;
    const payload = { question: q, history: history.slice(-HISTORY_MAX_TURNS) };

    // P1: 创建 AbortController + 停止按钮
    abortController = new AbortController();
    const stopBtn = document.createElement("button");
    stopBtn.className = "stop-btn";
    stopBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="4" y="4" width="16" height="16" rx="2"/></svg> 停止生成`;
    stopBtn.onclick = () => {
      stopped = true;
      abortController.abort();
    };
    typing.appendChild(stopBtn);

    let lastSources = [];
    let lastTrace = null;

    try {
      let mode = "";
      let sources = [];
      try {
        const done = await streamChat(
          payload,
          (deltaText) => {
            acc += deltaText;
            bubble.innerHTML = renderMarkdown(acc, lastSources) + '<span class="stream-caret"></span>';
            scrollBottom();
          },
          abortController.signal
        );
        if (done) {
          mode = done.mode || "";
          sources = done.sources || [];
          lastSources = sources;
          lastTrace = done.trace || null;
        }
      } catch (streamErr) {
        if (stopped || streamErr.name === "AbortError") {
          // 用户手动停止 — 保留已收到的部分回答
          mode = "stopped";
          sources = lastSources;
        } else {
          // 流式不可用 → 回退非流式
          const data = await plainChat(payload);
          acc = data.answer;
          mode = data.mode || "";
          sources = data.sources || [];
          lastSources = sources;
          lastTrace = data.trace || null;
        }
      }

      // 最终渲染(带来源角标)
      bubble.innerHTML = renderMarkdown(acc, lastSources);

      // meta + 来源面板 + 操作条（都放在 bubble 旁边）
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = mode + (mode === "stopped" ? " · 已停止" : "");
      typing.appendChild(meta);

      // 来源面板（点击角标可展开）
      const srcPanel = buildSourcesPanel(lastSources);
      if (srcPanel) {
        typing.insertAdjacentHTML("beforeend", srcPanel);
        bubble.querySelectorAll(".ref-cite").forEach((el) => {
          el.addEventListener("click", () => {
            const panel = typing.querySelector(".src-panel");
            if (panel) panel.classList.toggle("open");
          });
        });
      }

      // 检索过程面板（混合检索可视化,默认折叠）
      const traceHtml = buildTracePanel(lastTrace);
      if (traceHtml) typing.insertAdjacentHTML("beforeend", traceHtml);

      // 操作条（放在 bubble 旁边, 不塞进 bubble 里）
      const bar = buildActionBar(typing, acc, lastSources, q);
      typing.appendChild(bar);

      if (!fromRegen) history.push({ role: "user", content: q });
      history.push({ role: "assistant", content: acc });
      history = history.slice(-HISTORY_MAX_TURNS * 2);
    } catch (err) {
      typing.remove();
      addMessage("bot", "请求失败,请确认后端服务正常运行。", "网络错误");
      showToast("请求失败:" + err.message);
    } finally {
      stopBtn.remove();
      abortController = null;
      setBusy(false);
      scrollBottom();
    }
  }

  /* ---------- 知识库状态 ---------- */
  async function loadStats() {
    try {
      const resp = await fetch("/api/kb/stats");
      if (!resp.ok) throw new Error();
      const s = await resp.json();
      // P2-7: 只显示块数,隐藏内部细节;告警不向学生暴露
      let label = `${s.chunk_count} 个文本块`;
      kbStatus.textContent = label;
      kbPill.title = s.llm_ready ? "大模型已配置" : "大模型未配置";
      if (s.warning) {
        // 告警只在控制台,不向学生展示
        console.warn("[KB]", s.warning);
      }
    } catch {
      kbStatus.textContent = "服务未连接";
    }
  }

  // P2-7: 重建按钮(默认隐藏, 点状态栏可见)
  rebuildBtn.style.display = "none";
  kbPill.style.cursor = "pointer";
  kbPill.addEventListener("click", () => {
    if (rebuildBtn.style.display === "none") {
      rebuildBtn.style.display = "";
    } else {
      rebuildBtn.style.display = "none";
    }
  });

  async function rebuild() {
    if (rebuildBtn.disabled) return;
    rebuildBtn.disabled = true;
    rebuildBtn.textContent = "构建中…";
    try {
      const resp = await fetch("/api/kb/rebuild", { method: "POST" });
      const data = await resp.json().catch(() => ({}));
      if (resp.status === 409) {
        showToast(data.detail || "知识库正在构建中,请稍后再试");
      } else if (data.ok) {
        showToast(data.message);
      } else {
        showToast(data.message || data.detail || "知识库构建失败");
      }
    } catch (err) {
      showToast("知识库构建失败:" + err.message);
    } finally {
      rebuildBtn.disabled = false;
      rebuildBtn.textContent = "重建知识库";
      rebuildBtn.style.display = "none";
      loadStats();
    }
  }

  /* ---------- 事件 ---------- */
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    ask();
  });

  // P1: Enter 发送, Shift+Enter 换行; 自动增高
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!busy) ask();
    }
  });
  input.addEventListener("input", autoResize);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => ask(chip.dataset.q));
  });

  rebuildBtn.addEventListener("click", rebuild);

  loadStats();
  setInterval(loadStats, 30000);
})();
