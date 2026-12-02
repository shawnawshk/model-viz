# ADR-0016：GQA 滑窗层（gqa_swa）、非 expert 里不按 TP 切的子集、expert 矩阵数可配；收录 Amazon Ergo

- 状态：**Accepted → 已在 `app.html` + `sidebar.js` + `data/models/ergo.js` 实施**（2026-12-02）
- 触发：用户要求加 `Amazon-FMR/Ergo`（2026-12-01 发布）
- 影响：
  - `FAMILY` 表新增 `gqa_swa`，带新钩子 `windowShards(g, tp)`；`M.headWindowBytesPerReq` 是「只随并发涨」的第三类。
  - `weights` 可带 `nonExpertReplicatedBf16Params` / `nonExpertReplicatedFixedBytes`（缺省 0），data 契约新增 `nonExpertReplicatedDesc(En)`。
  - `moe` 可带 `matrices`（缺省 3）。
  - `computeDtype` 把 `mxfp8` 归到 FP8 那一行。
  - 原有 43 条用例的期望值一条没变；新增 11 条 Ergo 用例，期望值来自独立手算脚本，第一次跑就跟引擎对上。
- 相关：[ADR-0009](0009-third-weight-bucket-and-csa2.md) §5（共享 latent 的滑窗环 TP 切不掉）、[ADR-0012](0012-gqa-family-and-dense-models.md)（`kvShards`）、[ADR-0005](0005-validator-not-solver-and-instance-list.md) §2

## 1. `gqa_swa`：按 kv head 切的滑窗层

Ergo 有 64 层，全是 GQA（64 q / 8 kv head，head_dim 128）。每 4 层里有 3 层是 512 token 的滑窗（RoPE），第 4 层是全局层（NoPE）。

现有的 `swa` family 是 DSv4.1 那种所有 head 共用的 latent 环，TP 切不掉。Ergo 的滑窗层存的是普通的 per-head K/V，**按 kv head 切**，规则跟 `gqa` 的主 KV 一样。所以它不能塞进 `swa`，也不能当 `stateShardableByTp` 用：后者是 ÷TP，TP 超过 n_kv_heads 以后就不对了。

- 每请求 = `window × 2 × kvHeads × headDim × windowBytesPerElem`，Ergo 是 48 层 × 512 × 2 × 8 × 128 × 2 B = 96 MiB（一份）。单卡份额 ÷ `min(TP, n_kv_heads)`，decode 读取用同一个规则。
- dtype 由层组自己定，不跟 KV dtype 开关走。vLLM recipe 开 FP8 KV 时用 `--kv-cache-dtype-skip-layers sliding_window`，让这些层保持 BF16。
- 按窗口长度算，不含引擎的分页取整：vLLM 按 block 分配，SGLang 按 `--swa-full-tokens-ratio` 分配池子。所以这一项是下限，标「估算」。

## 2. 非 expert 里不按 TP 切的子集

vLLM recipe 原文：「the BF16 shared expert replicated on every GPU」。残差流按 token 切到各 TP rank，MoE 层不需要 TP 集合通信。所以 shared expert 的显存不 ÷TP，算力照样 ÷TP（每个 rank 只算自己那几个 token）。

只算 shared expert 对不上实测。recipe 实测 MXFP8 在 8×B300 TP8/EP8 上「加载后每卡 157.8 GiB」，只算 shared expert 得 149.7 GiB，差 8.1 GiB。把第 0 层 dense FFN 和 F32 embedding 也算成每卡一份，得到 **157.53 GiB（差 0.17%）**。用户 2026-12-02 选了后一种口径。这两项是反推出来的，不是源码依据。

字段拆成 BF16 参数 + 固定字节，跟整桶的拆法一样，所以「非 expert → FP8」开关会同步作用到这部分。单卡 = `(整桶 − 子集) ÷ TP ÷ PP + 子集 ÷ PP`。

## 3. `moe.matrices`

Ergo 的 expert 是 non-gated ReLU²，每个只有 up + down 两个矩阵。用默认的 × 3 去算，`1,082,331,758,592 ÷ (256 × 3 × 8192 × 4096)` 恰好也是整数（42），所以加载时的整数层数检查抓不到这个错。这里改成数据声明矩阵数。

## 4. Ergo 的结论

- 候选机型（用户 2026-12-02 确认）：p6-b300、p6-b200、p5en、p5e。p5 一台装不下，两台卡在预算线上，不放。默认机型 b300，切分 TP8/EP8，即 vLLM recipe 的默认 preset。
- 8 个 kv head 意味着 TP 开到 8 都不复制 KV，而 DP 会把每卡一份的 24.75 GiB 再复制一遍，所以每个候选机型上都是 TP8 最高。128K/BF16 KV 下：b300 TP8 133 路、TP1×DP8 112 路，p5en TP8 只有 20 路。
- 两个引擎都不支持 PP（`ppUnsupported`）。DSpark 投机解码的 draft 模型没建模，开了以后实际路数会更少。

## 5. 机型不支持当前 expert 格式时：引导用户选回支持的格式（2026-12-02 追加）

用户要求：p5/p5en 及以下不支持 FP4，换机型时页面要考虑机器本身的限制，**引导用户把权重选回这台机器支持的格式**。

- 以前只检查**原生格式**在机型上有没有原生支持，告警写死成「dequant 到 FP8，或者切成 FP8」。这有两个问题：用户手动换的格式（比如 H200 上的 MXFP8）完全不检查；Ergo 也根本没有 FP8 这一档。
- 现在检查的是**当前选的** expert 格式（`fmtNativeOn(id)` = `nativeDtypes.includes(id)`）。不支持时出一条告警，带两组按钮：本机原生支持的格式（`data-set-expfmt`，点了就切格式），以及原生支持当前格式的其他候选机型（`data-set-inst`，点了就切机型）。
- `instances.js` 加了 `mxfp8` 这个词：只有 Blackwell 有 MX 张量核，Hopper 有 FP8，但没有 MX block scale。
- 模型可以写 `nonNativeSupport[格式] = { runs, computeDtype, note }`，说明非原生机型上引擎实际怎么跑：
  - `runs: false` 时告警变成红字「起不来」
  - `computeDtype` 决定 roofline 算力那一行按什么 dtype 算，缺省仍按 ADR-0010 的 dequant 到 FP8
- Ergo 在 H200 上的情况：
  - MXFP4 能跑（vLLM 用 Marlin，4 bit 存、BF16 算），roofline 按 BF16 算
  - MXFP8 两个引擎都起不来
  - 新加 BF16 一档（官方 Ergo-bf16，2 B/参数，实测）。这是 Hopper 上唯一原生支持的格式，p5en 要 4 台 EP32 才装得下，而且没有引擎在 Hopper 上验证过这条路
- 其他模型没写 `nonNativeSupport`，走通用文案，数字一个没变。

### 5.1 提醒放在哪（2026-12-02 用户反馈后改）

第一版把这条提醒放在 banner 列表的第四条。用户的反馈是：不读到那里的人，会直接看下面的显存分配，等于在错误的基础上继续往下走。所以改成在输入和结果两头都拦：

- **结果区最上面放一条拦截条**（`#fmtGate`），不再进 banner 列表：
  - 起不来（`runs: false`）：红色。下面的 banner、tiles、显存分布、明细表、roofline 整片变灰，不能点
  - 能跑但不是原生（`runs: true`）：黄色。标题写明 alternative 的名字（`via`，Ergo 是 Marlin），并分成两格：「显存：可信」「速度：打折，按 `computeDtype` 算」
- **hero 大数字旁加一个标签**（`.hero-chip`）。
- **expert 下拉框就地标注**：非原生的选项后面带「✗ 无原生」；当前选的不支持时，框变红或变黄，下面跟一行提示（`#expFmtHint`）和切换按钮。
- 拦截条里的按钮分三组：本机原生支持的格式、本机靠 fallback 能跑的格式、原生支持当前格式的候选机型。

不自动切换格式：Ergo 在 H200 上自动切到 BF16，一台机器会变成 0 路，反而把人带偏。
