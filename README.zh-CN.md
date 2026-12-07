# rccl-coccl-dcu

**海光 DCU（gfx936）上 RCCL 2.22.3 的集合通信压缩层。**

本仓库提供 COCCL 压缩运行时，以及面向海光 `custom-rccl` 源码树的版本化集成
补丁。它是**源码级扩展**，不是 `LD_PRELOAD` 库：COCCL 需要 RCCL 内部状态
（`ncclComm`、group 深度、层级子通信域），这些都无法从公开 API 获得。

> 状态：早期公开版本。已在 2 节点 × 4 DCU（8 rank）上验证；无损路径
> （`dietgpu`、`p2p`）在该拓扑上达到可部署形态。更大规模代码路径支持，
> 但尚未在本环境实测。

---

## 快速开始：构建并开启无损压缩

```bash
# 1. 获取匹配的 RCCL 源码（海光 custom-rccl，r-coccl-2.22.3 分支）
git clone http://developer.sourcefind.cn/codes/OpenDAS/custom-rccl.git \
    -b r-coccl-2.22.3 rccl

# 2. 打集成补丁并放入运行时
./scripts/prepare.sh rccl

# 3. 编译
cd rccl && make -j"$(nproc)" new
```

运行任意 NCCL/RCCL 程序：

```bash
export COCCL_ENABLE=1
export COCCL_CONFIG_FILE=/opt/coccl/configs/2n8r-lossless.toml
export LD_LIBRARY_PATH=/path/to/rccl/build-extend:/opt/coccl/plugins:$LD_LIBRARY_PATH
```

所有节点的所有 rank 必须看到相同的 `COCCL_CONFIG_FILE`、相同的 `librccl.so`、
相同的插件 `.so`，以及相同的 `NCCL_NCHANNELS_PER_PEER`。

---

## 兼容性

| 组件 | 版本 |
|---|---|
| RCCL 基线 | 海光 `custom-rccl`，分支 `r-coccl-2.22.3`，commit `75036cd`（AMD RCCL 2.22.3 + DTK 补丁） |
| DTK | 26.04 |
| ROCm / HIP | 6.3.x |
| GPU 架构 | gfx936 |
| 压缩器插件 ABI | **9** |
| 已验证拓扑 | 1 节点 × 4 DCU；2 节点 × 4 DCU（每节点 rank 数一致） |

精确基线记录在 [`BASE`](BASE)；`scripts/prepare.sh` 打补丁前会检查，不匹配
直接报错。

---

## 架构

```
L0  custom-rccl r-coccl-2.22.3      AMD RCCL + 海光 DTK 补丁（不在本仓库）
L1  patches/*.patch                 集成钩子 + DCU graph 修复
L2  src/coccl-extend/               压缩运行时、策略、pipeline、缓冲管理、
                                    公开插件 SDK（ABI 9）
L3  外部插件 .so                     可选 codec（dietgpu 等），dlopen 加载
```

为什么必须打补丁：运行时在集合通信入口拦截 `ncclAllGather`、
`ncclReduceScatter`、`ncclAllReduce`、`ncclAllToAll` 及其 grouped 形式，用
压缩流水线替换传输，并需要 `comm->nNodes`、`comm->localRanks`、
`comm->nodeRanks`、group 深度和 intra/inter 子通信域。这些都不是导出符号。

---

## 从源码构建

依赖：DTK 26.04 工具链、`hipcc`、C++17 编译器，以及 RCCL 本身的构建依赖。

```bash
./scripts/prepare.sh /path/to/rccl      # 打补丁 + 安装 src/coccl-extend
cd /path/to/rccl
make -j"$(nproc)" new
```

产物：

| 路径 | 内容 |
|---|---|
| `build-extend/librccl.so.1.0` | 带 COCCL 入口钩子的 RCCL |
| `build-extend/coccl_plugins/libraw.so` | 树内直通 codec |
| `build-extend/coccl_plugins/libp2p.so` | 树内分帧透传 codec |
| `build-extend/coccl_plugins/lib*.so` | 安装到该目录的外部插件 |

外部 codec 来自配套的 `coccl-codecs-dcu` 仓库。在该仓库构建插件后，把
so 复制到插件目录：

```bash
cp /path/to/libdietgpu.so /path/to/rccl/build-extend/coccl_plugins/
```

文件名必须是 `lib<name>.so`，其中 `<name>` 就是
`compressor_plugins.compressors` 中使用的名字。`scripts/build.sh` 包装
prepare 和 build 两步；`scripts/package.sh` 组装可运行目录
（`lib/`、`plugins/`、`cfg/`、`check.sh`）。

验证：

```bash
./scripts/check.sh /path/to/rccl     # ldd、导出符号、dlopen 自检
SMOKE_BIN=/path/to/allgather ./scripts/smoke.sh 1n4r 67108864 5
```

默认的 1n4r 配置强制走压缩路径，因此需要先装好 `libdietgpu.so`；缺失时
脚本会直接报错并指出缺哪个库。如果只想验证刚编好的库（还没有压缩器），
设置 `SMOKE_CFG=configs/1n4r-native.toml` 做纯原生冒烟。

---

## 开启无损压缩

COCCL 默认关闭，两个环境变量开启：

| 变量 | 必需 | 含义 |
|---|---|---|
| `COCCL_ENABLE` | 是 | `1` 启用扩展（`0` 或未设置 = 原生 RCCL） |
| `COCCL_CONFIG_FILE` | 是 | TOML 配置路径 |

最小配置：

```toml
[runtime]
mode = "normal"
compression_threshold_bytes = 0        # 0 = 每次调用都压缩

[autotune]
enabled = false
all_gather_algorithm = "oneshot"
reduce_scatter_algorithm = "oneshot"
all_reduce_algorithm = "oneshot"

[pipeline]
depth = 1

[compressor_plugins]
compressors = ["dietgpu"]              # 白名单
library_path = "/opt/coccl/plugins"    # 其中包含 libdietgpu.so

[normal.all_gather]
threshold_bytes = 0
[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.inter]
compressor = "dietgpu"

[normal.reduce_scatter]
threshold_bytes = 0
[normal.reduce_scatter.default]
compressor = "dietgpu"
[normal.reduce_scatter.intra]
compressor = "dietgpu"
[normal.reduce_scatter.inter]
compressor = "dietgpu"

[normal.all_reduce]
threshold_bytes = 0
[normal.all_reduce.default]
compressor = "dietgpu"
[normal.all_reduce.intra]
compressor = "dietgpu"
[normal.all_reduce.inter]
compressor = "dietgpu"

[normal.all_to_all]
threshold_bytes = 0
[normal.all_to_all.default]
compressor = "dietgpu"
[normal.all_to_all.intra]
compressor = "dietgpu"
[normal.all_to_all.inter]
compressor = "dietgpu"
```

`library_path` 不是绝对路径时按配置文件所在目录解析，因此
`library_path = "../plugins"` 可让整个交付包可搬移。

运行：

```bash
export COCCL_ENABLE=1
export COCCL_CONFIG_FILE=$PWD/cfg/2n8r-lossless.toml
export LD_LIBRARY_PATH=$PWD/lib:$PWD/plugins:$LD_LIBRARY_PATH

mpirun --allow-run-as-root -np 8 --bind-to none \
  --hostfile hostfile --mca plm_rsh_agent /abs/path/rsh.sh \
  -x LD_LIBRARY_PATH -x COCCL_ENABLE -x COCCL_CONFIG_FILE \
  -x NCCL_NCHANNELS_PER_PEER -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA \
  ./your_nccl_app
```

生产环境请复制 `configs/2n8r-lossless.toml` 并使用固定门限，而不是 `0`。
`0` 会强制所有调用走压缩，只用于验证。

---

## 门限语义

压缩按尺寸门控：

```text
if (bytes <= threshold_bytes) -> native RCCL
else                          -> 压缩路径
```

因此 `threshold_bytes` 是**仍然不值得压缩的最大尺寸**，不是开始压缩的最小
尺寸。

各集合通信的字节口径：

| 集合通信 | 门限使用的 `bytes` |
|---|---|
| AllGather | `每 rank 字节数 × nRanks` |
| ReduceScatter | `每 rank 字节数 × nRanks` |
| AllToAll | `每 peer 字节数 × nRanks` |
| AllReduce | 规约字节数 |

8 rank 参考配置：

| 集合通信 | `threshold_bytes` | 折合 |
|---|---|---|
| AllGather | 268435456 (256 MiB) | 32 MiB/rank × 8 |
| ReduceScatter | 536870912 (512 MiB) | 64 MiB/rank × 8 |
| AllToAll | 1073741824 (1 GiB) | 128 MiB/peer × 8 |
| AllReduce | 134217728 (128 MiB) | 纯字节 |

`[runtime].compression_threshold_bytes` 是全局默认值；
`[normal.<op>].threshold_bytes` 逐项覆盖。门限按 8 rank 标定，rank 数变化后
需要重新测量。

---

## 切换压缩器

压缩器是遵循公开 ABI-9 SDK 的共享库。运行时按名字查找：

```text
<library_path>/lib<name>.so
```

并且只加载 `compressor_plugins.compressors` 中列出的名字。加载失败或 ABI
不兼容时，通信域初始化会直接失败并给出明确的 `WARN`。

### 策略作用域

每个集合通信最多有三个作用域：

| 作用域 | 使用者 |
|---|---|
| `default` | flat / oneshot 算法，包括「多节点但每节点 1 rank」的通信域 |
| `intra` | 层级算法（twoshot、tripleshot）的节点内腿 |
| `inter` | 层级算法的跨节点腿 |

层级算法要求 `nNodes > 1`、`localRanks > 1` 且每节点 rank 数一致。不满足时
回退到 flat/oneshot，而 flat/oneshot 读取 `default`。因此**多节点部署必须
同时配置 `default` 与 `intra`/`inter`**。若候选集为空，运行时会按
`(comm, op, reason)` 只告警一次并走 native。

按作用域切换 codec，例如 AllReduce 使用零压缩的 framed 透传：

```toml
[normal.all_reduce]
threshold_bytes = 134217728
[normal.all_reduce.default]
compressor = "p2p"
[normal.all_reduce.intra]
compressor = "p2p"
[normal.all_reduce.inter]
compressor = "p2p"
```

显式关闭某个作用域：

```toml
[normal.reduce_scatter.intra]
enabled = false
```

codec 专属参数通过 `config` 传入：

```toml
[normal.all_gather.inter]
compressor = "dietgpu"
[normal.all_gather.inter.config]
probBits = 10
```

### 内置与外部 codec

| 名称 | 无损 | 来源 | 说明 |
|---|---|---|---|
| `dietgpu` | 是（字节级） | 独立仓 `coccl-codecs-dcu`（外部源码） | AG/A2A 与整数规约逐位一致；浮点规约仅求和顺序不同 |
| `p2p` | 是（不压缩） | 树内 `extensions/compressor_plugin/p2p` | 分帧透传；在 AllReduce 上比真正的 codec 便宜 |
| `raw` | 是（直通） | 树内 `extensions/compressor_plugin/raw` | 参考/测试 fixture |
| `sdp4bit` | **否（有损）** | 独立仓 | 实验性；不建议用于训练 |

要写自己的 codec，见 [`docs/compressor-abi.md`](docs/compressor-abi.md) 与
`src/coccl-extend/include/compressor_plugin/` 下的公开头文件。

---

## 环境变量

### COCCL

| 变量 | 取值 | 默认 | 作用 |
|---|---|---|---|
| `COCCL_ENABLE` | `0`、`1` | 关闭 | 总开关；只认字面量 `1` |
| `COCCL_CONFIG_FILE` | 路径 | — | TOML 配置；启用时必需 |
| `COCCL_BUFFER_BACKEND` | `legacy`、`vmm`、`auto`、`eager` | `legacy` | 缓冲分配后端；覆盖 `[buffer].backend` |
| `COCCL_PIPELINE_TRACE` | `0`、非 `0` | 关闭 | host 侧每阶段耗时 |
| `COCCL_STAGE_GPU_TIME` | `0`、非 `0` | 关闭 | 每阶段 GPU 时间 |
| `COCCL_P6_FULL_SCRATCH` | `1` | 关闭 | 回退到 P6 之前的整块 scratch（显存显著增大） |
| `COCCL_AG_TWOSHOT` | `1` | 关闭 | 旧脚本兼容：视为显式要求 twoshot |
| `COCCL_AG_TWOSHOT_LEGS` | `inter`、`intra` | 空 | **仅诊断**：只跑一条腿，结果不正确 |
| `COCCL_RS_TWOSHOT_LEGS` | `inter`、`intra` | 空 | **仅诊断**：只跑一条腿，结果不正确 |
| `COCCL_AR_FLAT_AG` | `1` | 关闭 | A/B 诊断：tripleshot AR 恢复 flat all-gather |

**不存在** `COCCL_PLUGIN_PATH`。插件目录只由
`compressor_plugins.library_path` 决定。

### 必须跨节点一致的 RCCL 变量

| 变量 | 原因 |
|---|---|
| `NCCL_NCHANNELS_PER_PEER` | 所有节点必须一致，否则建链可能挂起或截断 |
| `NCCL_SOCKET_IFNAME` | 按集群设置 |
| `NCCL_IB_HCA` | 按集群设置 |
| `NCCL_DEBUG`、`NCCL_DEBUG_SUBSYS` | 排障 |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | DCU 上建议设置（否则 RCCL 启动告警） |

---

## 正确性与无损性

`dietgpu` 已验证的结论：

- **AllGather / AllToAll（纯数据搬运）**：与 native 逐字节相同；用 1677 万
  个对抗性全 32-bit 位型（含 NaN、denormal、Inf）实测，0 bit error。
- **整数 ReduceScatter / AllReduce**：与 native 逐位相同，包括完整的 8 rank
  framed 路径。
- **浮点 ReduceScatter / AllReduce**：可能与 native 不逐位相同，但差异只来自
  浮点求和顺序，codec 本身不改变任何 bit。实测最大绝对差 `4.8e-7`（结果量级
  约 3，约 2 ulp）；压缩结果等于某个固定顺序的 fp32 串行和，native 等于相反
  顺序。

准确的表述：**codec 与传输是无损的；浮点规约仍然是普通 fp 加法，只是结合
顺序不同，而 native RCCL 自己在 ring/tree 之间切换时也会改变浮点结果。**

验证配置与测试程序在 `configs/` 和 `tests/` 中。

---

## 排障

每次 native 回退都会按 `(通信域, 操作, 原因)` 只打印一次：

```text
COCCL native fallback comm=0x... op=N reason=<reason>[: detail]
```

| `reason` | 含义 | 处理 |
|---|---|---|
| `threshold` | 尺寸未超过门限 | 正常；需要强制压缩就设 `0` |
| `auto-threshold` | 实验性代价模型判定不压缩 | 生产用固定门限 |
| `unsupported-shape` | 对齐/整除/布局不满足 | 调整调用或接受 native |
| `unsupported-datatype` | 没有 codec 支持该 dtype | 例如无 bf16 codec 时属正常 |
| `unavailable-algorithm` | 没有算法候选 | 补上 `default` 作用域；检查每节点 rank 数是否一致 |
| `plugin-rejected` | codec 拒绝本次调用（如无法给出上界） | 整个调用走 native；升级插件 |
| `algorithm-selection` | 选择器回退 | 检查 `[autotune]` 与固定算法 |

常见部署错误：

- `COCCL_ENABLE=1` 但没有 `COCCL_CONFIG_FILE` → 扩展保持关闭并告警。
- 各节点 `librccl.so` 或插件不一致 → dlopen 失败或 ABI 拒绝。
- 各节点 `NCCL_NCHANNELS_PER_PEER` 不一致 → 跨节点挂起。
- 配置中的压缩器不在 `library_path` 中 → 通信域初始化失败。

---

## 扩展到更大规模

- 层级算法要求每节点 rank 数**一致**。混合布局能跑，但会回退到
  native/flat，失去压缩收益。
- pipeline 临时显存按 `frameStride × ringFrames × nRanks` 增长。默认 VMM
  窗口按 8 rank 标定；更大作业需要调大 `[buffer].window_bytes`。
- 当前 DCU 驱动对每进程累计虚拟预留有 2 GiB 上限；超大消息可能无论如何
  配置都无法预留。
- 换 rank 数后，先重新标定 `threshold_bytes` 再相信性能数据。

---

## 许可证

BSD-3-Clause。本工作衍生自 NVIDIA COCCL 与 AMD RCCL；原始版权与修改清单见
[`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。外部 codec 单独授权。
