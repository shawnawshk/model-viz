// Amazon Ergo —— Amazon-FMR/Ergo(MXFP4,官方主 checkpoint)
//
// 数据分级(见 docs/glossary.md 的 provenance 五级):
//   结构参数              derived  —— config.json + vLLM recipe / SGLang cookbook 的结构描述(三方一致)
//   权重字节数/参数量      derived  —— 逐张量读 65 个 shard 的 safetensors header 求和,
//                                    与 index.json 的 total_size、HF API 的 parameters 三方精确对账
//   MXFP8 那一档的字节数   derived  —— 官方 Amazon-FMR/Ergo-mxfp8 的 index.json total_size 实测(expert 每参数正好 1 + 1/32)
//   哪些非 expert 权重每卡一份  estimated —— shared expert 有 recipe 原文;dense 层与 embedding 是用 recipe 实测的
//                                    「MXFP8 加载后每卡 157.8 GiB」反推的(本页算出 157.53,差 0.17%),见 ADR-0016
//   滑窗层 KV 的 dtype     derived  —— vLLM recipe 的 --kv-cache-dtype-skip-layers sliding_window(开 FP8 KV 时这些层仍是 BF16)
//   全局层 KV dtype        不属于模型 —— 引擎运行时选项,已提为界面输入,见 kvDtypes 与 ADR-0007
//
// 本模型逼出了三件事,见 ADR-0016:按 kv head 切的 GQA 滑窗层(gqa_swa)、非 expert 里不按 TP 切的子集、
// 不带 gate 的 expert(每个 expert 2 个矩阵,不是 3 个)。
// 注意 index.json 必须走 resolve 端点,raw 只返回 git-lfs 指针。

REG.models["ergo"] = {
  name: "Amazon Ergo",
  hf: "Amazon-FMR/Ergo",
  vllmRecipe: "https://recipes.vllm.ai/Amazon-FMR/Ergo",
  sglangCookbook: "https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo",
  // 官方模型卡 Bias, Risks and Limitations:「Text only: Amazon Ergo cannot read images ... in this release」
  modalities: {
    input: ["text"], output: ["text"],
    sources: ["https://huggingface.co/Amazon-FMR/Ergo/blob/main/README.md"],
  },
  blurb: "1.1T 总参数 · 55B 激活 · 64 层 GQA(16 全局 + 48 个 512 token 滑窗,3:1)· 64 q / 8 kv head"
       + " · 256 routed experts / top-8 + 1 shared · expert 原生 MXFP4 · 1M 上下文",
  blurbEn: "1.1T total params · 55B activated · 64-layer GQA (16 global + 48 sliding-window of 512 tokens, 3:1) · 64 q / 8 kv heads"
         + " · 256 routed experts / top-8 + 1 shared · native MXFP4 experts · 1M context",
  hidden: 8192,                              // hidden_size,只用于 PP 的 send/recv 激活量

  // ---- 层结构 ----
  // config:global_attention_every_n_layers 4、local_attention_window 512、num_key_value_heads 8、head_dim 128。
  // recipe:「three of every four layers use a 512-token sliding window with RoPE, every fourth layer is global and NoPE」。
  // 两组层的 head 数相同(wqkv 每层都是 [10240, 8192] = 64×128 q + 8×128 k + 8×128 v)。
  layers: [
    { count: 16, family: "gqa", qHeads: 64, kvHeads: 8, headDim: 128,
      note: "全局层(NoPE)。KV 按 kv head 切:TP ≤ 8 时每卡只存自己那 8/TP 个 head,TP 组合起来恰好一份。"
          + "16 层 × 2 × 8 × 128 = 32,768 元素/token,BF16 65,536 B —— SGLang cookbook 写的「FP8 时一条 1M 序列约 32 GiB」与此吻合" },
    { count: 48, family: "gqa_swa", qHeads: 64, kvHeads: 8, headDim: 128, window: 512, windowBytesPerElem: 2,
      note: "512 token 滑窗层(RoPE)。只存最近 512 个 token 的 K/V,与上下文长度无关;按 kv head 切,与全局层同一个规则。"
          + "dtype 按 BF16:vLLM recipe 开 FP8 KV 时用 --kv-cache-dtype-skip-layers sliding_window 让这些层保持 BF16" },
  ],
  totalLayers: 64,

  // ---- KV cache 的 dtype:不是模型属性,是引擎的运行时选项(--kv-cache-dtype),只作用于 16 个全局层 ----
  // 第一项即默认值(auto = BF16,ADR-0007)。recipe 的 Blackwell 配置开 FP8,H200 配置用 BF16。
  kvDtypes: [
    { id: "bf16", label: "BF16(引擎默认)",   labelEn: "BF16 (engine default)", bytes: 2 },
    { id: "fp8",  label: "FP8(需显式开启)", labelEn: "FP8 (opt-in)",          bytes: 1 },
  ],

  moe: {
    layers: 63,            // num_dense_blocks 1:第 0 层是 dense ReLU² FFN(first_dense_intermediate_size 32768),其余 63 层是 MoE
    experts: 256, topk: 8, sharedExperts: 1,
    latent: 8192, inter: 4096,   // moe_latent_size 0 = expert 直接吃 hidden
    matrices: 2,           // non-gated ReLU²:每个 expert 只有 up + down,没有 gate(up_proj [256, 4096, 8192/2] 是 4096 行,不是 8192)
  },

  // ---- 权重:实测字节 ----
  weights: {
    totalBytes:  625_993_710_592,      // 1,275 个张量逐个求和,与 index.json 的 metadata.total_size 精确相等
    // routed experts:63 层 × (up_proj + down_proj,U8 打包的 E2M1)+ 各自的 UE8M0 scale(每 32 元素一个)
    expertBytes: 574_988_746_752,      // = 535.50 GiB(FP4 504.00 + scale 31.50)
    expertParams: 1_082_331_758_592,   // 63 × 256 × 2 × 8192 × 4096,与 HF API 的 safetensors.parameters.U8 精确相等
    // 其余全部:BF16 20,935,868,416 参数 + F32 2,283,306,752 参数
    nonExpertParams:     23_219_175_168,
    nonExpertBf16Params: 20_935_868_416,   // attention wqkv / wo、shared expert、第 0 层 dense FFN、router、lm_head(output.weight 是 BF16)
    nonExpertFixedBytes:  9_133_227_008,   // F32:embedding 8,589,934,592 + norms / 残差门 / router bias / 每专家输出 norm scale
    // 闭合校验(引擎加载时会硬断言):
    //   20,935,868,416 × 2 + 9,133,227,008 = 51,004,963,840 = totalBytes − expertBytes ✓
    //   1,082,331,758,592 ÷ (256 × 2 × 8192 × 4096) = 63 ✓
    //   1,082,331,758,592 + 23,219,175,168 = 1,105,550,933,760 = HF API 的 safetensors.total ✓
    //   574,988,746,752 ÷ 1,082,331,758,592 = 0.53125 = MXFP4(4 bit + 每 32 元素一个 8 bit scale)✓
    //
    // 非 expert 里每卡一份完整副本、不按 TP 切的子集(ADR-0016):
    //   shared expert  2 × 63 × 8192 × 8192 = 8,455,716,864 BF16 参数  —— recipe 原文「the BF16 shared expert replicated on every GPU」
    //   第 0 层 dense  2 × 32768 × 8192    =   536,870,912 BF16 参数  —— 反推
    //   embedding      262144 × 8192 F32   = 8,589,934,592 B          —— 反推(残差流按 token 切到各 TP rank,每个 rank 自己查自己的 token)
    // 合计 26,575,110,144 B = 24.75 GiB。按此口径 MXFP8 在 8×B300 TP8/EP8 上每卡 = 1,116,154,626,048 ÷ 8 + 24.75 + 余下 22.75 ÷ 8
    //   = 157.53 GiB,recipe 实测「157.8 GiB per GPU measured after load」,差 0.17%;只算 shared expert 一项则是 149.7,差 8.1 GiB。
    nonExpertReplicatedBf16Params: 8_992_587_776,
    nonExpertReplicatedFixedBytes: 8_589_934_592,
    nonMatmulParams: 2_147_483_648,     // embedding:查表不做矩阵乘,只用于标注算力行的高估比例
  },
  nonExpertReplicatedDesc: "shared expert + 第 0 层 dense FFN + F32 embedding",
  nonExpertReplicatedDescEn: "shared expert + layer-0 dense FFN + F32 embedding",
  nonExpertFixedDesc: "F32 的 embedding 与 norms / 残差门 / router bias / 每专家输出 norm scale",
  nonExpertFixedDescEn: "F32 embedding plus norms / residual gates / router bias / per-expert output norm scales",
  nonExpertFixedDtype: "bf16",          // F32 部分按 BF16 行算(没有 FP32 行;方向是让算力下界更松,不会更紧)

  // ---- 引擎不支持的 PP ----
  ppUnsupported: `SGLang cookbook「Known deployment boundaries」:Ergo 不支持 pipeline / context parallelism,只能用 TP / EP / attention DP 扩展;vLLM recipe 也只给 TP / DP / EP 的配置。`,
  ppUnsupportedEn: `SGLang cookbook, "Known deployment boundaries": Ergo has no pipeline or context parallelism and scales only with TP / EP / attention DP; the vLLM recipe likewise gives only TP / DP / EP configurations.`,

  // ---- 量化 ----
  // config 的 quantization_config 只有 { quant_method: "mxfp4" }。recipe:「MXFP4 routed experts (1x32, UE8M0), everything else BF16,
  // FP32 embedding and LM head」—— 但 checkpoint 里 output.weight 实测是 BF16,只有 tok_embeddings 是 F32(本页按实测)。
  quantFormat: "mxfp4",
  quantExcludes: "只有 routed expert 是 MXFP4;attention / shared expert / dense FFN / router / lm_head 是 BF16,embedding 与 norms 是 F32",

  // expert 权重可选格式。MXFP8 一档就是官方 Amazon-FMR/Ergo-mxfp8:total_size 1,167,159,589,888 − 非 expert 51,004,963,840
  //   = 1,116,154,626,048 B = 1,082,331,758,592 × (1 + 1/32),精确。
  // BF16 一档是官方 Amazon-FMR/Ergo-bf16:total_size 2,215,668,481,024 − 51,004,963,840 = 2,164,663,517,184 B = 1,082,331,758,592 × 2,精确;
  //   HF API 的 BF16 参数 1,103,267,627,008 = 非 expert BF16 20,935,868,416 + expert 1,082,331,758,592,F32 档与 MXFP4 版相同。
  //   它是 H100 / H200 上唯一原生支持的格式(Hopper 没有 FP4 / MX 张量核),所以「机型不支持当前格式」的 banner 会把人引到这一档。
  //   但要注意:recipe 只在 Blackwell 上用它,而且是加载时在线转成 MXFP8;在 Hopper 上以 BF16 直接跑没有任何一手件验证过。
  expertFormats: [
    { id: "mxfp4", label: "MXFP4 E2M1(原生)", labelEn: "MXFP4 E2M1 (native)", bytesPerParam: null },
    { id: "mxfp8", label: "MXFP8(官方 Ergo-mxfp8 checkpoint)", labelEn: "MXFP8 (official Ergo-mxfp8 checkpoint)",
      bytesPerParam: 1.03125, measured: true },
    { id: "bf16",  label: "BF16(官方 Ergo-bf16 checkpoint)", labelEn: "BF16 (official Ergo-bf16 checkpoint)",
      bytesPerParam: 2, measured: true },
  ],
  // 机型没有某个格式的原生张量核时,引擎实际怎么办(只对候选里的非原生机型 = H200 写;一手件见 note)。
  //   runs:false → 红字「起不来」;computeDtype → roofline 算力行按这个 dtype 算(缺省按 ADR-0010 的 dequant 到 FP8)。
  nonNativeSupport: {
    mxfp4: { runs: true, computeDtype: "bf16", via: "Marlin",
      note: "vLLM recipe 在 8×H200 上验证过(<code>h200_dep2_tp4</code>,<code>--moe-backend marlin</code>):MXFP4 expert 走 Marlin,4 bit 存、反量化到 BF16 算。"
          + "所以显存按 MXFP4 算没错,但算力只有 BF16 那一档,roofline 也按 BF16 算。SGLang 不行:它的 MXFP4 / MXFP8 MoE kernel 要 SM100+(Blackwell)。"
          + "想在 H200 上用原生张量核,只能换 BF16 checkpoint:expert 2,016 GiB,p5en 要 4 台(TP8 × DP4 / EP32)才装得下,而且没有引擎在 Hopper 上验证过这条路。",
      noteEn: "The vLLM recipe has verified this on 8×H200 (<code>h200_dep2_tp4</code>, <code>--moe-backend marlin</code>): MXFP4 experts run on Marlin, stored in 4 bits and dequantized to BF16 for compute. "
          + "So counting memory as MXFP4 is right, but compute only gets the BF16 rate, and the roofline counts it as BF16. SGLang cannot: its MXFP4 / MXFP8 MoE kernels need SM100+ (Blackwell). "
          + "To get native tensor cores on H200 you can only switch to the BF16 checkpoint: 2,016 GiB of experts, which needs 4 p5en nodes (TP8 × DP4 / EP32) to fit, and no engine has verified this path on Hopper." },
    mxfp8: { runs: false,
      note: "两个引擎都不支持:vLLM recipe 只在 Blackwell(gb300 / gb200 / b300)上给 MXFP8,SGLang 的 MXFP8 MoE kernel 要 SM100+。下面的数字只是机械除法。",
      noteEn: "Neither engine supports it: the vLLM recipe offers MXFP8 only on Blackwell (gb300 / gb200 / b300), and SGLang's MXFP8 MoE kernel needs SM100+. The numbers below are plain division." },
  },
  // 非 expert 的第二档是推算(没有官方 checkpoint),留着只为与另几个模型的同名开关对齐。
  nonExpertFormats: [
    { id: "native", label: "原生 BF16 + F32(实测)", labelEn: "Native BF16 + F32 (measured)", bf16Bytes: 2 },
    { id: "fp8",    label: "BF16 部分也压成 FP8(推算)", labelEn: "BF16 part also quantized to FP8 (extrapolated)", bf16Bytes: 1, dtype: "fp8" },
  ],

  // ---- 候选实例:业务判断,与用户逐个确认(ADR-0005 §2)。2026-12-02 确认:P 系这 4 个。
  // p5(H100 80GB)不放:一台装不下(每卡光权重就约 94.5 GiB),两台 EP16 每卡约 73 GiB,压在 72 GiB 预算线上。
  // 2026-12-03 去掉 p5e(与 p5en 同为 H200 141 GiB,用户要求以后所有模型页都不放)。
  candidateInstances: [
    "p6-b300.48xlarge", "p6-b200.48xlarge", "p5en.48xlarge",
  ],
  defaultInstance: "p6-b300.48xlarge",
  // 起始切分取 vLLM recipe 的默认 preset b300_tp8:一台 8×B300,attention TP8、routed expert EP8。
  defaultParallel: { n: 1, tp: 8, dp: 1, pp: 1, ep: 8 },

  // 每个预设都绑定机型 —— 点它会连机型一起切过去,所以 UI 上必须把机型显示出来。
  // 名字里「不要」写绝对路数,也「不要」写「推荐 / 最优」(ADR-0008 §9 / ADR-0005),路数由 markPreset() 现算。
  // 手算(BF16 KV、原生 MXFP4、每卡 12 GiB overhead;路数,依次为下面七个预设):
  //                b300 TP8  b300 TP4×DP2  b300 TP1×DP8  b200 TP8  2×b200 TP8/DP2  p5en TP8  p5en TP4×DP2
  //   1K/0.90        6922        6776          5896        2796        9020          1042        896
  //   128K/0.90       133         130           112          53         174            20         16
  //   1M/0.90          16          16             8           6          20             2          2
  // 切分故事与 GLM 相反、与 Qwen3.8-27B 同向但更彻底:8 个 kv head 意味着 TP 开到 8 都不复制 KV,
  // 而 DP 会把每卡一份的 24.75 GiB 再乘一遍 —— 所以在每个候选机型上 TP8 都最高。
  // 但 TP 省的也比看上去少:非 expert 每卡从 TP1 的 47.50 GiB 只降到 TP8 的 27.59,因为 shared expert 不跟 TP 切。
  presets: [
    { name: "b300 TP8/EP8(vLLM recipe 默认)", nameEn: "b300 TP8/EP8 (vLLM recipe default)", inst: "p6-b300.48xlarge", n: 1, tp: 8, dp: 1, pp: 1, ep: 8 },
    { name: "b300 TP4×DP2/EP8",               nameEn: "b300 TP4×DP2/EP8",                    inst: "p6-b300.48xlarge", n: 1, tp: 4, dp: 2, pp: 1, ep: 8 },
    { name: "b300 TP1×DP8(非 expert 存 8 份)", nameEn: "b300 TP1×DP8 (non-expert stored 8 times)", inst: "p6-b300.48xlarge", n: 1, tp: 1, dp: 8, pp: 1, ep: 8 },
    { name: "b200 TP8/EP8",                   nameEn: "b200 TP8/EP8",                        inst: "p6-b200.48xlarge", n: 1, tp: 8, dp: 1, pp: 1, ep: 8 },
    { name: "两台 b200 TP8/DP2/EP16",          nameEn: "Two b200 nodes TP8/DP2/EP16",         inst: "p6-b200.48xlarge", n: 2, tp: 8, dp: 2, pp: 1, ep: 16 },
    { name: "p5en TP8/EP8",                   nameEn: "p5en TP8/EP8",                        inst: "p5en.48xlarge",    n: 1, tp: 8, dp: 1, pp: 1, ep: 8 },
    { name: "p5en TP4×DP2/EP8(vLLM recipe 的 H200 配置)", nameEn: "p5en TP4×DP2/EP8 (vLLM recipe H200 config)", inst: "p5en.48xlarge", n: 1, tp: 4, dp: 2, pp: 1, ep: 8 },
  ],

  // ---- 本模型专属的口径说明,渲染进「计算口径与假设」里 ----
  notes: [
    `<b>权重全部是实测值,三方对账。</b>对 65 个 shard 逐个发 Range 请求读 safetensors header,把 1,275 个张量的 `
    + `<code>dtype / shape / data_offsets</code> 求和:字节合计 <code>625,993,710,592</code>,与 <code>index.json</code> 的 `
    + `<code>metadata.total_size</code> <b>精确相等</b> = 583.00 GiB;参数合计 <code>1,105,550,933,760</code>,与 HF API 的 `
    + `<code>safetensors.total</code> <b>精确相等</b>(HF 的 U8 档 <code>1,082,331,758,592</code> 是 expert 的逻辑参数量,不含 scale)。<br>`
    + `构成:routed expert <b>535.50 GiB(91.9%)</b>,其中 FP4 本体 504.00、UE8M0 scale 31.50;其余 <b>47.50 GiB</b>:`
    + `attention 18.00、shared expert 15.75、F32 embedding 8.00、lm_head 4.00、第 0 层 dense FFN 1.00、router + norms 等 0.75 GiB。`,

    `<b>expert 是不带 gate 的 ReLU²,每个只有 2 个矩阵。</b>recipe 写的是「256 non-gated ReLU² experts」,张量形状也对得上:`
    + `<code>up_proj [256, 4096, 4096]</code>(U8 打包,即 4096 × 8192 个 FP4)、<code>down_proj [256, 8192, 2048]</code>(8192 × 4096 个 FP4),`
    + `没有 gate。所以逻辑参数量是 <code>63 × 256 × 2 × 8192 × 4096</code>,不是 gated MLP 的 × 3 —— 那样算会多出一半`
    + `(而且恰好也能整除,得到 42 层这种错数,加载时的整数层数检查抓不到)。激活参数 55B 也按 × 2 才对得上:`
    + `attention 9.66 + shared 8.46 + 8 个 routed 33.8 + dense 0.54 + lm_head 2.15 ≈ 54.6B。`,

    `<b>shared expert 不按 TP 切,每张卡存一份完整的。</b>vLLM recipe 原文:「the BF16 shared expert replicated on every GPU」;`
    + `残差流按 token 切到各 TP rank(「The residual stream is token-sharded over the TP ranks, so a MoE layer runs no TP collective」),`
    + `所以每个 rank 只用完整的 shared expert 算自己那几个 token,算力照样 ÷TP,<b>显存不 ÷TP</b>。<br>`
    + `recipe 只点名了 shared expert。本页另把第 0 层 dense FFN 与 F32 embedding 也算成每卡一份,依据是 recipe 的实测:`
    + `MXFP8 在 8×B300 TP8/EP8 上「157.8 GiB per GPU measured after load」。按本页口径算出 <b>157.53 GiB</b>(差 0.17%);`
    + `只算 shared expert 则是 149.7,差 8.1 GiB。这两项是<b>反推</b>,不是源码依据,所以标 <span class="pv pv-e">估算</span>。见 <code>docs/adr/0016</code>。`,

    `<b>滑窗层与 DSv4.1 的滑窗环切法相反。</b>Ergo 的 48 个滑窗层是普通 GQA,存的是 per-head 的 K/V,所以和全局层一样按 kv head 切;`
    + `DSv4.1 的滑窗环存的是所有 head 共享的 latent,TP 切不掉。每请求 <code>48 × 512 × 2 × 8 × 128 × 2 B = 96 MiB</code>(一份),`
    + `等于 1,536 个 token 的全局层 KV(BF16)—— 上下文短于这个长度时,它比 16 个全局层占得多。<br>`
    + `两个引擎都不是正好按 512 个 token 留:vLLM 按 block 分配(至少多出一个 block),SGLang 用一个固定比例的滑窗池(<code>--swa-full-tokens-ratio</code>,`
    + `默认 0.8,cookbook 建议 1M 上下文用 0.03)。所以这一项是下限。`,

    `<b>H200 能跑,但走的是 Marlin dequant。</b>vLLM recipe 有 8×H200 的 TP4 × DP2 / EP8 配置(MXFP4 expert 走 Marlin,即 4 bit 存、反量化到 BF16 算),`
    + `MXFP8 那一档只在 Blackwell 上支持;SGLang cookbook 则说 MXFP4 / MXFP8 的 MoE kernel 都要 SM100+(Blackwell)。`
    + `所以在 p5en 上把 expert 切成 MXFP8,页面上的账能算,但两个引擎都起不来。`,

    `<b>MXFP8 在一台 b200 上装不装得下,取决于那个 12 GiB 的猜测。</b>每卡权重 MXFP8 ÷8 = 129.94 + 非 expert 27.59 = 157.53 GiB,`
    + `b200 预算 179.06 × 0.90 = 161.15 —— 再扣 12 GiB overhead 就是负数,本页判「装不下」;而 SGLang cookbook 把 8×B200 列为 MXFP8 的最小配置。`
    + `util 拉到 1.00 时剩 9.5 GiB,短上下文能放下一些请求。这不是谁对谁错,是 overhead 没有实测就答不了。`,

    `<b>没建模的:DSpark 投机解码的 draft 模型。</b>recipe 的所有 preset 都开着 <code>Amazon-FMR/Ergo-dspark</code>(3.24B BF16,6.03 GiB,5 个 32K 滑窗层),`
    + `它有自己的权重和自己的 KV 池(vLLM <code>--draft-kv-pool</code>;SGLang 说 draft KV 池约占 KV 预算的 24%)。本页的路数是<b>不开投机解码</b>的口径,`
    + `开了以后会更少。另外 recipe 在 Blackwell 上默认 <code>--max-num-seqs 64</code>、H200 上 32,SGLang 开 DSpark 时默认最多 48 路 —— `
    + `本页的「最大并发」是显存上限,不是这些调度上限。`,
  ],
  notesEn: [
    `<b>All weights are measured and reconciled three ways.</b> A Range request per shard read the safetensors header of all 65 shards, and the `
    + `<code>dtype / shape / data_offsets</code> of the 1,275 tensors were summed: <code>625,993,710,592</code> bytes in total, <b>exactly equal</b> to `
    + `<code>metadata.total_size</code> in <code>index.json</code> = 583.00 GiB; <code>1,105,550,933,760</code> parameters in total, <b>exactly equal</b> to `
    + `<code>safetensors.total</code> from the HF API (HF's U8 bucket of <code>1,082,331,758,592</code> is the experts' logical parameter count, without scales).<br>`
    + `Breakdown: routed experts <b>535.50 GiB (91.9%)</b>, of which the FP4 payload is 504.00 and the UE8M0 scales 31.50; the rest is <b>47.50 GiB</b>: `
    + `attention 18.00, shared expert 15.75, F32 embedding 8.00, lm_head 4.00, layer-0 dense FFN 1.00, router + norms etc. 0.75 GiB.`,

    `<b>The experts are non-gated ReLU², with only 2 matrices each.</b> The recipe says "256 non-gated ReLU² experts", and the tensor shapes agree: `
    + `<code>up_proj [256, 4096, 4096]</code> (U8-packed, i.e. 4096 × 8192 FP4 values), <code>down_proj [256, 8192, 2048]</code> (8192 × 4096 FP4 values), `
    + `and no gate. So the logical parameter count is <code>63 × 256 × 2 × 8192 × 4096</code>, not the × 3 of a gated MLP — that would add half again `
    + `(and it happens to divide evenly too, giving a wrong 42 layers that the integer-layer check at load time cannot catch). The 55B activated parameters only add up with × 2: `
    + `attention 9.66 + shared 8.46 + 8 routed 33.8 + dense 0.54 + lm_head 2.15 ≈ 54.6B.`,

    `<b>The shared expert is not split by TP; every GPU stores a full copy.</b> The vLLM recipe says: "the BF16 shared expert replicated on every GPU"; `
    + `the residual stream is split by token over the TP ranks ("The residual stream is token-sharded over the TP ranks, so a MoE layer runs no TP collective"), `
    + `so each rank runs the full shared expert on its own tokens only: compute is still ÷TP, <b>memory is not ÷TP</b>.<br>`
    + `The recipe names only the shared expert. This page also counts the layer-0 dense FFN and the F32 embedding as one copy per GPU, based on the recipe's measurement: `
    + `MXFP8 on 8×B300 TP8/EP8, "157.8 GiB per GPU measured after load". This page's basis gives <b>157.53 GiB</b> (0.17% off); `
    + `counting only the shared expert gives 149.7, 8.1 GiB off. These two items are <b>backed out</b>, not taken from source code, so they are marked <span class="pv pv-e">estimated</span>. See <code>docs/adr/0016</code>.`,

    `<b>The sliding-window layers split the opposite way from DSv4.1's sliding-window ring.</b> Ergo's 48 sliding-window layers are ordinary GQA and store per-head K/V, so they are split by kv head like the global layers; `
    + `DSv4.1's ring stores a latent shared by all heads, which TP cannot split. Per request it is <code>48 × 512 × 2 × 8 × 128 × 2 B = 96 MiB</code> (one copy), `
    + `the same as 1,536 tokens of global-layer KV (BF16) — below that context length it takes more than the 16 global layers.<br>`
    + `Neither engine keeps exactly 512 tokens: vLLM allocates in blocks (at least one extra block), and SGLang uses a sliding-window pool of fixed proportion (<code>--swa-full-tokens-ratio</code>, `
    + `default 0.8; the cookbook suggests 0.03 for 1M context). So this term is a lower bound.`,

    `<b>H200 works, but through Marlin dequantization.</b> The vLLM recipe has a TP4 × DP2 / EP8 configuration for 8×H200 (MXFP4 experts on Marlin, i.e. stored in 4 bits and dequantized to BF16 for compute); `
    + `the MXFP8 option is supported only on Blackwell. The SGLang cookbook says the MXFP4 / MXFP8 MoE kernels both need SM100+ (Blackwell). `
    + `So if you switch the experts to MXFP8 on p5en, the page still does the arithmetic, but neither engine will start.`,

    `<b>Whether MXFP8 fits on one b200 depends on the 12 GiB guess.</b> Weights per GPU: MXFP8 ÷8 = 129.94 + non-expert 27.59 = 157.53 GiB; `
    + `the b200 budget is 179.06 × 0.90 = 161.15 — minus the 12 GiB overhead it goes negative, so this page says "does not fit", while the SGLang cookbook lists 8×B200 as the minimum for MXFP8. `
    + `At util 1.00 there are 9.5 GiB left and some requests fit at short context. Neither side is wrong; without a measured overhead the question cannot be answered.`,

    `<b>Not modelled: the DSpark speculative-decoding draft model.</b> Every recipe preset enables <code>Amazon-FMR/Ergo-dspark</code> (3.24B BF16, 6.03 GiB, 5 sliding-window layers of 32K), `
    + `which has its own weights and its own KV pool (vLLM <code>--draft-kv-pool</code>; SGLang says the draft KV pool takes about 24% of the KV budget). This page counts concurrency <b>without speculative decoding</b>; `
    + `with it the number is lower. Also, the recipe defaults to <code>--max-num-seqs 64</code> on Blackwell and 32 on H200, and SGLang caps at 48 requests by default with DSpark — `
    + `this page's "max concurrency" is the memory limit, not these scheduler limits.`,
  ],
};
