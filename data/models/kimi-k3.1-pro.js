// Kimi K3.1 Pro —— moonshotai/Kimi-K3.1-Pro
//
// 数据分级(见 docs/glossary.md 的 provenance 五级):
//   结构参数          derived —— config.json(text_config)
//   权重字节数/参数量  derived —— HF API safetensors.parameters + index.json metadata.total_size,
//                               与 K3 逐项对账(见 notes 第 1 条)
//   indexer key cache estimated —— 布局取自 vLLM 源码(vllm/models/kimi_k3/common/dsa_cache.py:FP8 128 B + 4 B scale),
//                               是引擎实现,不在 checkpoint 里
//   KDA state dtype   estimated —— 结构由 config 推出,dtype 按 FP32 假设(与 K3 同)
//   KV cache dtype    不属于模型 —— 引擎运行时选项,已提为界面输入,见 kvDtypes 与 ADR-0007
//   DCP               不属于模型 —— 引擎启动参数(--decode-context-parallel-size),已提为界面输入,见 ADR-0017
//
// 与 K3 的关系:从 K3 后训练而来,结构上只改了一件事 —— 24 个 full attention 层从 Gated MLA 换成 Gated DSA
// (每层多一个 lightning indexer)。expert 桶与 K3 逐字节相同。

REG.models["kimi-k3.1-pro"] = {
  name: "Kimi K3.1 Pro",
  hf: "moonshotai/Kimi-K3.1-Pro",
  vllmRecipe: "https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro",
  sglangCookbook: "https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro",
  // 官方模型卡:natively multimodal;pipeline_tag = image-text-to-text;processor 与 K3 相同(图像 + 视频)。
  modalities: {
    input: ["text", "image", "video"], output: ["text"],
    sources: ["https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/README.md"],
  },
  blurb: "2.7801T 总参数 · 从 K3 后训练 · 93 层混合注意力(69 KDA + 24 Gated DSA)· 896 routed experts / top-16 · 1M 上下文",
  blurbEn: "2.7801T total params · post-trained from K3 · 93-layer hybrid attention (69 KDA + 24 Gated DSA) · 896 routed experts / top-16 · 1M context",
  hidden: 7168,                              // hidden_size,只用于 PP 的 send/recv 激活量

  // ---- 层结构 ----
  // dsa_config.dsa_layers 与 linear_attn_config.full_attn_layers 是同一组 24 层(1 起计:4, 8, …, 92, 93),
  // checkpoint 里 24 层都带 indexer.wk(0 起计:3, 7, …, 91, 92)—— index_topk_freq = 1,每层自己算 top-k,没有 IndexCache。
  layers: [
    { count: 24, family: "dsa", kvLoraRank: 512, qkRopeDim: 64,
      indexerElems: 128, indexerBytes: 1, indexerScaleBytes: 4,   // vLLM dsa_cache.py:head_dim 128(FP8)+ 一个 4 B scale = 132 B
      indexTopk: 2048,          // dsa_config.index_topk;只影响 decode 读取量(ADR-0010),不影响显存
      heads: 96,                // num_attention_heads;只用于 DCP 的 q gather / 输出合并通信量(ADR-0017)
      note: "Gated DSA = K3 的 Gated MLA latent + lightning indexer。latent 被所有 head 共享 → TP 内每卡各存一份完整副本,"
          + "DCP 把它与 indexer key 按 token 切到 DCP 组的各卡上" },
    { count: 69, family: "linear", heads: 96, headDim: 128, stateDtypeBytes: 4,
      note: "KDA 线性注意力,与 K3 相同。recurrent state 与序列长度无关,per-head 可按 TP 切分,不复制;DCP 不动它" },
  ],
  totalLayers: 93,

  // 边界声明里 indexer key cache 那一条的后半句(前半句由引擎拼)
  indexerAsm: `布局取自 vLLM 源码(每层 128 B FP8 + 4 B scale,24 层都存)—— 是引擎实现,不在 checkpoint 里;`
    + `显式开 <code>indexer_kv_dtype: mxfp4</code>(仅 Blackwell)是 68 B,KV 少约 7%,本页未建模`,
  indexerAsmEn: `layout taken from vLLM source (128 B FP8 + 4 B scale per layer, stored in all 24 layers) — an engine implementation detail, not in the checkpoint; `
    + `explicitly enabling <code>indexer_kv_dtype: mxfp4</code> (Blackwell only) makes it 68 B, about 7% less KV, not modeled on this page`,

  // ---- KV cache 的 dtype:引擎运行时选项(--kv-cache-dtype),理由同 K3,见 ADR-0007。第一项即默认值。
  // 这个开关不影响 indexer key(recipe:「The indexer keys stay FP8」)。
  kvDtypes: [
    { id: "bf16", label: "BF16(引擎默认)",   labelEn: "BF16 (engine default)", bytes: 2 },
    { id: "fp8",  label: "FP8(需显式开启)", labelEn: "FP8 (opt-in)",          bytes: 1 },
  ],

  // ---- DCP(ADR-0017):vLLM recipe 对 K3 / K3.1 都给了 DCP 配置,所以本页开放这个输入。
  dcp: true,

  moe: {
    layers: 92,            // first_k_dense_replace = 1
    experts: 896, topk: 16, sharedExperts: 2,
    latent: 3584, inter: 3072,
  },

  // ---- 权重:两桶实测字节 + 两个参数量(口径见 ADR-0008)----
  weights: {
    totalBytes:   1_561_217_377_280,   // index.json metadata.total_size
    expertBytes:  1_446_456_066_048,   // = 1347.0 GiB,与 K3 逐字节相同(U8 档参数量也相同)
    expertParams:     2_722_740_830_208,   // 92 × 896 × 3 × 3584 × 3072
    nonExpertParams:     57_369_533_184,   // HF safetensors.parameters:BF16 57,358,410,752 + F32 11,122,432
    nonExpertBf16Params: 57_358_410_752,   // 其中可被「非 expert 权重」开关切成 FP8 的那部分
    nonExpertFixedBytes:     44_489_728,   // F32 11,122,432 × 4 B,与 K3 相同
    // 闭合校验:57,358,410,752 × 2 + 44,489,728 = 114,761,311,232 B = totalBytes − expertBytes ✓
    // 比 K3 多 178,526,208 个 BF16 参数 = 24 层 × 7,438,592(indexer 的 wq_b 1536×4096 + wk 7168×128
    //   + weights_proj 7168×32 + k_norm 2×128),total_size 恰好多 2 倍 = 357,052,416 B ✓
  },

  // ---- 量化:与 K3 相同。quantization_config.ignore 比 K3 多两条正则(router gate 与 latent MoE 投影),
  // 但这两类在 K3 里本来就是 BF16(K3 的 BF16 计数已含它们),所以 expert 桶不变。
  quantFormat: "mxfp4",
  quantExcludes: "attention(含 indexer)/ shared experts / MLP projections / router / latent MoE 投影 / lm_head / vision",
  expertFormats: [
    { id: "mxfp4", label: "MXFP4(原生)", labelEn: "MXFP4 (native)", bytesPerParam: null },
    { id: "fp8",   label: "FP8",         labelEn: "FP8",           bytesPerParam: 1 },
    { id: "bf16",  label: "BF16",        labelEn: "BF16",          bytesPerParam: 2 },
  ],
  nonExpertFormats: [
    { id: "bf16", label: "BF16(实际)", labelEn: "BF16 (as stored)", bf16Bytes: 2 },
    { id: "fp8",  label: "FP8",        labelEn: "FP8",              bf16Bytes: 1 },
  ],

  // ---- 候选实例:业务判断,与用户逐个确认(ADR-0005 §2)。2026-12-04 确认:与 K3 页相同(b300 / b200 / p5en)。
  // vLLM recipe 在这三个里只验证了 b300(一台 TP8);b200 一台装不下(每卡权重约 181.7 GiB > 预算 161.2),要两台;
  // p5en 没有原生 MXFP4,与 K3 页同样带着这条告警。
  candidateInstances: [
    "p6-b300.48xlarge", "p6-b200.48xlarge", "p5en.48xlarge",
  ],
  defaultInstance: "p6-b300.48xlarge",
  // 起始切分 = vLLM recipe 的 B300 基线:一台 TP8。
  defaultParallel: { n: 1, tp: 8, dp: 1, pp: 1, ep: 8, dcp: 1 },

  presets: [
    { name: "b300 一台 TP8(recipe 基线)",   nameEn: "One b300 node TP8 (recipe baseline)", inst: "p6-b300.48xlarge", n: 1, tp: 8, dp: 1, pp: 1, ep: 8, dcp: 1 },
    { name: "b300 一台 TP8 + DCP8",          nameEn: "One b300 node TP8 + DCP8",            inst: "p6-b300.48xlarge", n: 1, tp: 8, dp: 1, pp: 1, ep: 8, dcp: 8 },
    { name: "b300 一台 TP4×DP2",             nameEn: "One b300 node TP4×DP2",               inst: "p6-b300.48xlarge", n: 1, tp: 4, dp: 2, pp: 1, ep: 8, dcp: 1 },
    { name: "b200 两台 TP8×DP2/EP16",        nameEn: "Two b200 nodes TP8×DP2/EP16",         inst: "p6-b200.48xlarge", n: 2, tp: 8, dp: 2, pp: 1, ep: 16, dcp: 1 },
    { name: "b200 两台 TP8×DP2 + DCP8",      nameEn: "Two b200 nodes TP8×DP2 + DCP8",       inst: "p6-b200.48xlarge", n: 2, tp: 8, dp: 2, pp: 1, ep: 16, dcp: 8 },
    { name: "p5en 四台 TP8×DP4/EP32",        nameEn: "Four p5en nodes TP8×DP4/EP32",        inst: "p5en.48xlarge",    n: 4, tp: 8, dp: 4, pp: 1, ep: 32, dcp: 1 },
    { name: "p5en 四台 TP8×DP4 + DCP8",      nameEn: "Four p5en nodes TP8×DP4 + DCP8",      inst: "p5en.48xlarge",    n: 4, tp: 8, dp: 4, pp: 1, ep: 32, dcp: 8 },
  ],

  notes: [
    `<b>与 K3 只差 24 个 indexer。</b>config 的差别只有 <code>dsa_config</code> 一块和 <code>quantization_config.ignore</code> 多出的两条正则;`
    + `<code>index.json</code> 多出 120 个张量,全是 24 层 × 5 个 <code>indexer.*</code>。HF API 的 BF16 参数比 K3 多 <code>178,526,208</code> = `
    + `24 × <code>7,438,592</code>(<code>wq_b</code> 1536×4096 + <code>wk</code> 7168×128 + <code>weights_proj</code> 7168×32 + <code>k_norm</code> 2×128),`
    + `<code>total_size</code> 恰好多 2 倍即 <code>357,052,416 B</code>。U8 档(MXFP4 expert)的参数量与 K3 相同,所以 expert 桶 1347.0 GiB 逐字节不变,`
    + `非 expert 从 106.5 GiB 变成 106.9 GiB。`,

    `<b>KV 每 token 比 K3 多 11.5%,decode 读取却少得多。</b>BF16 下每层 latent 576 × 2 = 1,152 B,再加 indexer key 132 B,`
    + `<code>24 × 1,284 = 30,816 B</code>(K3 是 <code>24 × 1,152 = 27,648 B</code>)。indexer key 的布局取自 vLLM 的 `
    + `<code>vllm/models/kimi_k3/common/dsa_cache.py</code>:默认 FP8 128 B + 一个 4 B scale;24 层都带自己的 indexer(<code>index_topk_freq = 1</code>),`
    + `不像 GLM-5.3 那样有层复用 top-k。<br>`
    + `decode 时 indexer 扫全部 key,latent 只读 top-2048 个:128K 上下文下每请求每步读 <code>24 × (132 × 131,072 + 2,048 × 1,152)</code> ≈ 0.44 GiB,`
    + `K3 是全读 latent 的 3.38 GiB,约 7.7 倍。显存不省(稀疏不省显存,ADR-0008),省的是带宽。`,

    `<b>DCP(decode context parallelism)是这一页的新输入(ADR-0017)。</b>vLLM 的 <code>--decode-context-parallel-size</code> 复用 TP 的卡、不增加卡数,`
    + `要求 <code>TP % DCP == 0</code>(<code>vllm/config/parallel.py</code>)。它把 latent 与 indexer key 按 token 切到 DCP 组的各卡上,`
    + `于是 KV 在 TP 组内的复制份数从 TP 变成 TP ÷ DCP;KDA state 本来就按 head 切,DCP 不动它。<br>`
    + `代价是每个 DSA 层多一次 q 的 all-gather 和一次输出合并(<code>vllm/v1/attention/ops/dcp.py</code>),本页按 `
    + `<code>(DCP−1)/DCP × 每卡 head 数 × DCP × (576 + 512) × 2 B</code> 计入通信项,是估算。recipe 实测 DCP8 的 decode 比 TP8 慢 7–25%。<br>`
    + `recipe 自报 8×B300、FP8 KV:TP8 约 2.6M token,DCP8 约 18.5M token(约 7 倍)。本页同口径(util 0.90、不扣 state)是 3.03M 与 24.3M(8 倍);`
    + `recipe 没给 util 与 overhead,state 在 vLLM 的统一池里怎么摊也没拆开,所以没有拿它反解。`,

    `MXFP4 在 Hopper(H200)上<b>没有原生张量核支持</b>,引擎走 dequant 到 BF16/FP8 的路径:`
    + `显存节省保留,算力加速拿不到。vLLM recipe 也没有给 H200 / H100 的配置。`,

    `<b>未建模:</b>DSpark draft 模型及其 KV;NVFP4 latent(recipe:每层 352 B 而不是 576 B,约多 1.5 倍 token);`
    + `MXFP4 indexer key(68 B);host KV offload(<code>SimpleCPUOffloadConnector</code>);Prefill/Decode 分离。`,
  ],
  notesEn: [
    `<b>It differs from K3 only by 24 indexers.</b> The only config differences are the <code>dsa_config</code> block and two extra regexes in <code>quantization_config.ignore</code>; `
    + `<code>index.json</code> has 120 more tensors, all of them 24 layers × 5 <code>indexer.*</code>. The HF API's BF16 count is <code>178,526,208</code> higher than K3 = `
    + `24 × <code>7,438,592</code> (<code>wq_b</code> 1536×4096 + <code>wk</code> 7168×128 + <code>weights_proj</code> 7168×32 + <code>k_norm</code> 2×128), `
    + `and <code>total_size</code> is higher by exactly 2 times that, <code>357,052,416 B</code>. The U8 tier (MXFP4 experts) has the same param count as K3, so the 1347.0 GiB expert bucket is unchanged byte for byte, `
    + `and the non-expert part goes from 106.5 GiB to 106.9 GiB.`,

    `<b>KV per token is 11.5% larger than K3, yet decode reads far less.</b> In BF16 each layer's latent is 576 × 2 = 1,152 B, plus a 132 B indexer key: `
    + `<code>24 × 1,284 = 30,816 B</code> (K3: <code>24 × 1,152 = 27,648 B</code>). The indexer key layout comes from vLLM's `
    + `<code>vllm/models/kimi_k3/common/dsa_cache.py</code>: FP8 128 B plus one 4 B scale by default; all 24 layers have their own indexer (<code>index_topk_freq = 1</code>), `
    + `with no layers reusing a top-k as in GLM-5.3.<br>`
    + `At decode the indexer scans every key and only the top-2048 latents are read: at 128K context each request reads <code>24 × (132 × 131,072 + 2,048 × 1,152)</code> ≈ 0.44 GiB per step, `
    + `against 3.38 GiB for K3, which reads the whole latent — about 7.7 times. Sparsity saves no GPU memory (ADR-0008); it saves bandwidth.`,

    `<b>DCP (decode context parallelism) is a new input on this page (ADR-0017).</b> vLLM's <code>--decode-context-parallel-size</code> reuses the TP GPUs and adds none, `
    + `and requires <code>TP % DCP == 0</code> (<code>vllm/config/parallel.py</code>). It splits the latent and the indexer keys by token across the GPUs of the DCP group, `
    + `so the number of KV copies inside the TP group drops from TP to TP ÷ DCP; the KDA state is already split by head and DCP leaves it alone.<br>`
    + `The cost is one extra q all-gather and one output merge per DSA layer (<code>vllm/v1/attention/ops/dcp.py</code>); this page adds `
    + `<code>(DCP−1)/DCP × heads per GPU × DCP × (576 + 512) × 2 B</code> to the communication term, as an estimate. The recipe measured DCP8 decode at 7–25% slower than TP8.<br>`
    + `The recipe reports, on 8×B300 with FP8 KV: about 2.6M tokens at TP8 and about 18.5M tokens at DCP8 (about 7 times). On the same basis (util 0.90, state not deducted) this page gives 3.03M and 24.3M (8 times); `
    + `the recipe gives neither util nor overhead, and does not break down how vLLM's unified pool spreads the state, so it was not used to back-solve anything.`,

    `MXFP4 has <b>no native tensor core support</b> on Hopper (H200); the engine takes the path of dequantizing to BF16/FP8: `
    + `the GPU memory saving is kept, and the compute speedup is not available. The vLLM recipe gives no H200 / H100 configuration either.`,

    `<b>Not modeled:</b> the DSpark draft model and its KV; the NVFP4 latent (recipe: 352 B per layer instead of 576 B, about 1.5 times as many tokens); `
    + `the MXFP4 indexer key (68 B); host KV offload (<code>SimpleCPUOffloadConnector</code>); prefill/decode disaggregation.`,
  ],
};
