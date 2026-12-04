# ADR-0018：关键概念页（concepts.html）

- 状态：**Accepted → 已实施**（2026-12-04）
- 触发：用户问 DCP、GQA 的原理，提议把这些技术点单独做一页。
- 影响：新增 `concepts.html`；侧边栏「计算说明」与模型页页脚链接改指向它（原先指向首页底部的四个 GitHub 链接，那四个链接也搬进了概念页底部，首页的保留）；`styles.css` 加一段 `.cx-*`；`verify-app.js` 加 `runConcepts()`。
- 相关：[ADR-0002](0002-page-per-model.md)（零构建、data 用 `.js`）、[ADR-0015](0015-ui-languages-zh-hans-zh-hant-en.md)（三语）、[ADR-0017](0017-dcp-and-kimi-k3.1-pro.md)（DCP）

## 1. 范围

用户选了三块（2026-12-04）：并行维度（TP / DP / PP / EP / DCP）、attention 类型（MHA / MQA / GQA / MLA / DSA / 线性注意力）、显存账怎么算。roofline 那一块这次没做。示意图用 HTML/CSS 画，跟首页的切分示意同一套样式，不引入图片或图表库。

## 2. 数字一律现算，并与引擎对账

页面上举例用的数（每 token KV、复制份数、显存账的八步）全部由 data 文件在打开时算出，不手写。写死的数迟早会与模型页对不上，这个项目已经出过「按钮标 325 路、页面显示 44 路」的事（ADR-0008 §9）。

概念页为了举例，自己实现了三个 family（gqa / mla / dsa）每 token 的字节数和显存账的八步，这跟「公式只有一份实现」有冲突。处理办法是对账而不是共享：页面导出 `window.CONCEPT_CHECKS`，`verify-app.js` 把每一项当成普通用例丢进引擎跑，B/token 与路数必须逐个相等。引擎口径一改、概念页没跟上，verify 当场失败。

## 3. 三语

正文由 inline script 生成，全部走 `L(简, 英)`；静态标记照旧带 `data-en`。verify 在英文 / 繁体下各渲染一次，查英文里不剩汉字、繁体里不剩简体字。
