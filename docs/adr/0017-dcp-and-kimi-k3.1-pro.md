# ADR-0017：DCP（decode context parallelism）提为输入；收录 Kimi K3.1 Pro

- 状态：**Accepted → 已在 `app.html` + `data/models/kimi-k3.1-pro.js` + `data/models/kimi-k3.js` 实施**（2026-12-04）
- 触发：用户要求加 `moonshotai/Kimi-K3.1-Pro`。它的 vLLM recipe 主推 DCP，用户选了「这次就建模 DCP」，没选「只写进 notes」。
- 影响：
  - `FAMILY` 的 `mla` / `dsa` 加 `dcpShardable: true`；`kvBytesPerTokenOnGpu` / `decodeReadOnGpu` 多一个 `dcp` 参数（缺省取 `S.dcp`）。
  - data 契约新增顶层 `dcp: true`（开放这个输入）、层组 `heads`（DCP 通信量用）、预设与 `defaultParallel` 可带 `dcp`（缺省 1）。
  - 界面多一个 DCP 下拉框，只在 `dcp: true` 的模型上显示。
  - 没开放 DCP 的 6 个模型：每个用例的渲染输出与改动前逐字相同（去掉空白与恒为 `data-dcp="1"` 的属性后比对）。K3 多了 DCP 的 banner、通信表一行、roofline 表一行，原有断言的数一个没变。
  - verify 58 → 68 条。新增期望值来自独立手算脚本，第一次跑就跟引擎对上。
- 相关：[ADR-0007](0007-kv-dtype-is-an-input.md)（引擎参数提为输入）、[ADR-0008](0008-two-bucket-measured-weights-and-dsa.md)（DSA）、[ADR-0010](0010-decode-roofline-lower-bound.md)、[ADR-0011](0011-bounded-counterfactual-advisor.md)、[ADR-0013](0013-lookup-placement-is-an-input.md)

## 1. DCP 是什么，为什么是输入

MLA / DSA 的 latent 被所有 head 共享，TP 组里每张卡各存一份完整副本（ADR-0001 起的口径）。vLLM 的 `--decode-context-parallel-size` 把 KV 按 token 切到 DCP 组的各卡上：

- 复用 TP 的卡，不增加卡数。`vllm/config/parallel.py`：没有 PCP 时 `tp % dcp != 0` 直接报错。所以 DCP 不进 `TP × DP × PP = 卡数`，下拉框的选项是 TP 的约数，TP 变了就夹到不超过原值的最大约数。
- 切的是 latent **和** indexer key（recipe：「shards the MLA latent and indexer-key caches」）。所以 `dcpShardable` 的层组整项（`perTokenElems × dtype + perTokenFixedBytes`）÷ DCP。KDA state 本来就按 head 切，DCP 不动它。
- 它跟 KV dtype、查表放置一样，是引擎启动参数，不是模型属性，而且量级大：同一台 b300 TP8、128K 下 12 路 → 92 路。所以提为输入（同 ADR-0007 / 0013 的理由）。

## 2. 只在有 recipe 依据的模型上开放

`mla` / `dsa` 两个 family 在引擎层面都能 ÷ DCP，但**开不开放是数据文件声明的**（`dcp: true`），不是按 family 自动推出来：

- Kimi-K3 recipe 有 DCP8 / DCP16（GB200 / GB300 / MI355X），K3.1 recipe 主推 DCP8 → 两页开放。
- GLM-5.3、GLM-5.3-Flash、DeepSeek-V4.1-Flash 三个 recipe 里没有出现 DCP → 不开放。等哪天 recipe 给了，再加一行 `dcp: true` 和层组的 `heads`。
- GQA 系（Qwen、Ergo）vLLM 也有 DCP，但语义是「切复制出来的那部分 kv head」，与 latent 系不同，本 ADR 不处理。

## 3. roofline 侧

- **读取**：每卡只持有 1/DCP 的 token，indexer 只扫自己那份，top-k 也按份读，整项 ÷ DCP。这是下界口径。
- **通信**：`vllm/v1/attention/ops/dcp.py` 里每个 latent 层多一次 q 的 all-gather 和一次输出合并（LSE reduce，all-to-all 或 reduce-scatter）。本页按
  `层数 × token × (DCP−1)/DCP × (每卡 head × DCP) × (q 的 kv_lora + rope + 输出的 kv_lora) × 2 B`
  计入通信项，链路按 DCP 组是否出 NVLink 域选。标「估算」。这就是层组要有 `heads` 的原因（加载时硬断言）。
- **延迟没算**。DCP 的代价主要是每层两次集合通信的延迟，而 ADR-0010 的下界不含延迟。结果是 roofline 上 DCP 的下界**变低**（K3.1 b300 TP8、8 路、128K：5.62 → 5.19 ms），而 recipe 实测 DCP8 decode 比 TP8 **慢 7–25%**。页面在 DCP banner 里直接说「下界变低不代表更快，DCP 买的是容量」。

## 4. 建议器（ADR-0011）

DCP 只在「增加容量」目标下进搜索（取 TP 的约数）。「降低延迟」「提高吞吐」两个目标下 DCP 固定为当前值：它在下界上的好处是真的，代价却在没建模的延迟里，让这两个目标去搜 DCP，就是让搜索器利用缺项给出假优化 —— 与 ADR-0011 固定 PP 是同一个理由。

## 5. Kimi K3.1 Pro 的结论

- **结构**：从 K3 后训练。config 只多了 `dsa_config` 和 `quantization_config.ignore` 里两条正则；checkpoint 多 120 个张量，全是 24 层 × 5 个 `indexer.*`。BF16 参数多 178,526,208 = 24 × 7,438,592，`total_size` 多 357,052,416 B。expert 桶与 K3 逐字节相同。
- **KV**：24 层 × (576 × 2 + 132) = 30,816 B/token（BF16），比 K3 的 27,648 多 11.5%。indexer key 132 B 取自 vLLM `vllm/models/kimi_k3/common/dsa_cache.py`（FP8 + 4 B scale；`indexer_kv_dtype: mxfp4` 时 68 B，未建模）。24 层都有自己的 indexer（`index_topk_freq = 1`），没有 IndexCache。
- **decode 读取**：128K 下每请求每步约 0.44 GiB，K3 全读 latent 是 3.38 GiB，约 7.7 倍。显存不省，省的是带宽（ADR-0008）。
- **候选机型**（用户 2026-12-04 确认）：b300 / b200 / p5en，与 K3 页相同。recipe 在这三个里只验证了 b300。默认 b300 一台 TP8（recipe 基线）。
- **对账**：recipe 自报 8×B300、FP8 KV 时 TP8 约 2.6M token、DCP8 约 18.5M（约 7 倍）。本页同口径（util 0.90、不扣 state）是 3.03M 与 24.3M（8 倍）。recipe 没给 util 与 overhead，state 在统一池里怎么摊也没拆开，所以只记录、不反解。
- **未建模**：DSpark draft 模型及其 KV；NVFP4 latent（352 B/层）；MXFP4 indexer key；host KV offload；P/D 分离。
