# rccl-coccl-dcu

**海光 DCU（gfx936）上 RCCL 2.22.3 的无损集合通信压缩层。**
[English](README.md)

RCCL 是集群里负责在 DCU 之间、节点之间搬数据的通信库（AllGather、
ReduceScatter、AllReduce、AllToAll 等）。跨节点链路的带宽有限，训练一步里
很大一部分时间花在搬运那些其实不需要全带宽发送的字节上。本项目的做法是：
在发送端 DCU 上压缩、只发送较小的数据、在接收端解压，**你的应用代码不用改**。

推荐的压缩器 `dietgpu` 是**字节级无损**的：接收到的数据与原生 RCCL 完全一致
（精确保证见 [§6](#6-无损压缩到底保证了什么)）。

本仓库是**运行时**，真正的压缩算法在配套仓库 **`coccl-codecs-dcu`** 里。
要跑真正的压缩，两个仓库都需要：

```
  rccl-coccl-dcu（本仓库）                  coccl-codecs-dcu
  ───────────────────────                  ────────────────
  给 RCCL 打补丁，编译 librccl.so           编译 libdietgpu.so
  自带 raw / p2p 透传压缩器            <──  把 .so 复制进插件目录
  用 dlopen 加载压缩器
```

---

## 从哪里开始读

| 我想…… | 看这里 |
|---|---|
| 先弄明白这项目是干什么的 | [§1](#1-这个项目做什么) |
| 从零编译 | [§3](#3-分步编译) |
| 确认编译成功 | [§4](#4-验证编译结果) |
| 开启压缩 | [§5](#5-开启压缩最短步骤) |
| 换压缩器 / 装新压缩器 | [§7](#7-选择与切换压缩器) |
| 查环境变量怎么配 | [§9](#9-环境变量) |
| 报错了怎么修 | [§11](#11-排障) |

---

## 1. 这个项目做什么

`ncclAllGather` 这类集合通信会把每个 rank 的数据发给所有其他 rank。RCCL
通过 PCIe（节点内）和 RDMA/HCA（跨节点）搬运这些字节。本层在**传输之前**
压缩、**到达之后**解压：

```
        rank 0             网络 / PCIe               rank 1
  ┌───────────────┐        ┌──────────────┐        ┌───────────────┐
  │ 你的 buffer   │        │   压缩后的    │        │ 你的 buffer   │
  │ （原始大小）   │──压缩──▶   数据       │──解压──▶ （原始大小）   │
  └───────────────┘        └──────────────┘        └───────────────┘
```

对初学者只需要记住两件事：

- **程序不用改。** 你还是照常调用 `ncclAllGather` 等接口；压缩由一份配置
  文件和两个环境变量控制。
- **压缩要花 DCU 时间。** 只有消息足够大才划算。配置里有按集合通信区分的
  尺寸门限（`threshold_bytes`），小于门限的消息走原生 RCCL。单节点 4 DCU
  通常没有收益，所以仓库里单节点配置默认关闭压缩。

### 为什么必须给 RCCL 打补丁，而不能用 `LD_PRELOAD`？

压缩流水线要替换 RCCL 内部的传输，需要 `ncclComm` 的内部字段（节点布局、
子通信域、group 深度），这些都不是导出符号。因此 COCCL 通过
[`patches/`](patches/) 里的补丁**编译进** `librccl.so`。编译完成后，你的
程序用的是这份 `librccl.so`，而不是系统自带的；应用本身不直接链接 COCCL。

### 两个仓库的分工

| 仓库 | 内容 | 是否必需 |
|---|---|---|
| `rccl-coccl-dcu`（本仓库） | RCCL 集成补丁、压缩运行时、构建脚本、参考配置、内置 `raw`/`p2p` 透传压缩器 | 必需 |
| `coccl-codecs-dcu` | 真正的压缩器：`dietgpu`（无损，推荐）、`sdp4bit`（有损，实验性） | 想要有效压缩就必需 |

只装本仓库、不装 codec 仓库也能编译和运行，但只剩透传压缩器（`p2p`、
`raw`），不会减少任何字节。

---

## 2. 环境要求

| 组件 | 要求 |
|---|---|
| 硬件 | 海光 DCU，gfx936 |
| 软件栈 | DTK 26.04（`hipcc`）、ROCm/HIP 6.3.x、C++17 编译器 |
| RCCL 源码 | 海光 `custom-rccl`，分支 `r-coccl-2.22.3`，commit `75036cd` |
| 构建工具 | `git`、`cmake` ≥ 3.21、GNU make |
| 可选 | MPI 启动器和 CC-Bench 兼容的 AllGather 可执行文件（只用于 [§4](#4-验证编译结果) 的冒烟测试） |

精确基线记录在 [`BASE`](BASE)。`scripts/prepare.sh` 会同时检查 RCCL 版本和
commit，不匹配就拒绝打补丁（只有明确知道自己在做什么时才用
`COCCL_ALLOW_BASE_MISMATCH=1` 跳过）。

推荐目录布局 —— codec 的构建脚本默认假设两个仓库并排放：

```
workspace/
├── rccl-coccl-dcu/          本仓库
├── coccl-codecs-dcu/        codec 仓库
└── rccl/                    打完补丁的 RCCL 源码树
```

---

## 3. 分步编译

以下命令都假设你在包含两个仓库的目录里执行。RCCL 源码树很大，编译需要
几分钟。

### 3.1 获取匹配的 RCCL 源码

```bash
git clone http://developer.sourcefind.cn/codes/OpenDAS/custom-rccl.git \
    -b r-coccl-2.22.3 rccl
cd rccl
git log --oneline -1          # 应显示 75036cd
cd ..
```

如果本机已经有 `r-coccl-2.22.3` 分支的 `custom-rccl` 检出，可以直接用，但
必须在 `75036cd` 且工作区干净（`git status` 无改动）。

### 3.2 打集成补丁并安装运行时

```bash
./rccl-coccl-dcu/scripts/prepare.sh rccl
```

这个脚本做三件事：

1. 检查 `makefiles/version.mk` 是 2.22.3，并且（git 树）HEAD 是 `75036cd`；
2. 应用 `patches/rccl-2.22.3-coccl-hooks.patch`；
3. 把本仓库的 `src/coccl-extend/` 复制到 `rccl/src/coccl-extend/`。

`git apply` 可能打印几行空白字符警告，可以忽略。

### 3.3 编译 RCCL

```bash
./rccl-coccl-dcu/scripts/build.sh rccl "$(nproc)"
```

它等价于 `cd rccl && make -j"$(nproc)" new`。你也可以自己执行 `make`；
结束时会出现 `[100%] Built target rccl`（64 线程大约 8 分钟）。

产物：

| 路径（在 `rccl/` 内） | 内容 |
|---|---|
| `build-extend/librccl.so.1.0` | 带 COCCL 钩子的 RCCL —— **实际运行用的库** |
| `build-extend/coccl_plugins/libraw.so` | 内置直通压缩器（测试用） |
| `build-extend/coccl_plugins/libp2p.so` | 内置分帧透传压缩器（不省字节） |

### 3.4 编译压缩器（可选，但推荐）

```bash
cd coccl-codecs-dcu
COCCL_ROOT=$PWD/../rccl-coccl-dcu/src/coccl-extend \
NCCL_INCLUDE=$PWD/../rccl/build-extend/include \
make -j"$(nproc)"
cd ..
```

产物是 `coccl-codecs-dcu/build/libdietgpu.so` 和 `build/libsdp4bit.so`。
详细说明和排错见该仓库的 README。

### 3.5 把压缩器放到运行时能找到的位置

运行时按名字 `NAME` 查找 `<library_path>/libNAME.so`。把压缩器复制进构建树的
插件目录：

```bash
cp coccl-codecs-dcu/build/libdietgpu.so rccl/build-extend/coccl_plugins/
```

这个目录就是冒烟测试默认使用的 `library_path`。打包部署见
[§10](#10-打包与部署)。

> 文件名很重要：只有配置里 `compressor_plugins.compressors` 列出了
> `dietgpu`，运行时才会加载 `libdietgpu.so`。

---

## 4. 验证编译结果

从便宜到完整，做三步检查。

### 4.1 库自检

```bash
./rccl-coccl-dcu/scripts/check.sh rccl
```

检查动态依赖（`ldd`）、插件入口符号（`cocclGetCompressorPlugin`），并对
库和每个插件做 `dlopen`。预期最后一行：

```
COCCL_CHECK: PASS
```

### 4.2 原生冒烟（不需要压缩器）

需要一个 AllGather 基准程序。任何 CC-Bench 兼容的 `allgather` 都行；脚本
使用 CC-Bench 的参数（`-d float -L <字节数> -i <次数> ...`）。

```bash
SMOKE_BIN=/path/to/allgather \
SMOKE_CFG=$PWD/rccl-coccl-dcu/configs/1n4r-native.toml \
./rccl-coccl-dcu/scripts/smoke.sh 1n4r 67108864 5
```

本机 4 个 rank、关闭压缩。预期输出：

```
RESULT rank=0 correct=yes ...
COCCL_SMOKE: PASS
```

### 4.3 压缩冒烟（dietgpu）

先完成 3.5：

```bash
SMOKE_BIN=/path/to/allgather \
./rccl-coccl-dcu/scripts/smoke.sh 1n4r 67108864 5
```

默认 1n4r 配置强制所有调用走 `dietgpu`，因此这一步验证了
压缩 → 传输 → 解压的完整链路，并要求每个 rank 都校验通过
（`correct=yes` / `Correct: YES`）。单节点压缩比原生慢，这一步看正确性，
不看性能。

如果脚本报 `needs plugins: libdietgpu.so`，说明你跳过了 3.5。

双节点见 [§5.3](#53-多节点运行)。

---

## 5. 开启压缩（最短步骤）

### 5.1 两个环境变量

| 变量 | 值 | 含义 |
|---|---|---|
| `COCCL_ENABLE` | `1` | 总开关；其他值或未设置 = 原生 RCCL |
| `COCCL_CONFIG_FILE` | `/path/to/file.toml` | 用哪些压缩器、门限、算法 |
| `LD_LIBRARY_PATH` | 必须包含**编译出来的** `librccl.so` 所在目录 | 否则加载器会选系统 RCCL |

程序和以前一样运行，只需导出这些变量（用 `mpirun` 时记得用 `-x` 传下去）。

### 5.2 单节点

```bash
source /opt/coccl/env.sh                       # 打包目录（见 §10）
export COCCL_CONFIG_FILE=/opt/coccl/cfg/1n4r-smoke.toml
mpirun --allow-run-as-root -np 4 -x LD_LIBRARY_PATH -x COCCL_ENABLE \
       -x COCCL_CONFIG_FILE ./your_app
```

单节点压缩只会更慢，这一步仅用于确认链路可用。仓库里的单节点参考配置
默认关闭压缩。

### 5.3 多节点运行

所有节点必须使用**相同的** `librccl.so`、**相同的**插件 `.so`、**相同的**
配置文件内容、**相同的** `NCCL_NCHANNELS_PER_PEER`。任何一项不一致都可能
导致挂起或建链异常。

```bash
source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/opt/coccl/cfg/2n8r-lossless.toml

mpirun --allow-run-as-root -np 8 --bind-to none --hostfile hostfile \
  --mca plm_rsh_agent /absolute/path/to/rsh.sh \
  -x LD_LIBRARY_PATH -x COCCL_ENABLE -x COCCL_CONFIG_FILE \
  -x NCCL_NCHANNELS_PER_PEER -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA \
  ./your_app
```

`--mca plm_rsh_agent` 必须是**绝对路径**。相对路径的 `rsh.sh` 会让远端启动
失败，并报出容易误导的 `lost communication`。

`configs/2n8r-lossless.toml` 是部署配置：只压缩超过标定门限的消息。
`configs/2n8r-lossless-forced.toml` 压缩所有消息，只用于验证。

---

## 6. 无损压缩到底保证了什么

`dietgpu` 已在 1 节点 × 4 DCU 和 2 节点 × 4 DCU 上验证：

| 路径 | 保证 |
|---|---|
| AllGather、AllToAll（纯数据搬运） | 与原生**逐字节相同**；1677 万个对抗性 32-bit 位型（含 NaN、denormal、Inf）0 bit error |
| 整数 ReduceScatter、AllReduce | **逐位相同**，包括完整的 8 rank framed 路径 |
| 浮点 ReduceScatter、AllReduce | 压缩器不改变任何 bit；结果可能与原生不同，原因只是浮点加法不满足结合律 |

浮点规约实测最大绝对差约 `4.8e-7`（结果量级约 3，约 2 ulp），完全由求和
顺序解释。原生 RCCL 自己在 ring/tree 之间切换时也会改变浮点结果。

准确表述：**压缩器与传输是无损的；浮点规约仍然是普通 fp 加法，只是结合
顺序不同。** 如果要求浮点规约逐位一致，请让规约保持原生（用 `p2p`，或
`enabled = false`），只压缩 AllGather/AllToAll。

---

## 7. 选择与切换压缩器

### 7.1 压缩器放在哪

两种布局，按你的场景选：

| 布局 | 插件目录 | TOML 里的 `library_path` |
|---|---|---|
| 构建树（开发） | `rccl/build-extend/coccl_plugins/` | 该目录的绝对路径 |
| 打包目录（`package.sh`） | `<bundle>/plugins/` | `"../plugins"`（相对 `<bundle>/cfg/`） |

非绝对路径的 `library_path` 按**配置文件所在目录**解析，所以 `"../plugins"`
可以让整个交付包随意搬移。

### 7.2 命名规则与白名单

- 压缩器从 `<library_path>/lib<name>.so` 加载。
- 只有 `compressor_plugins.compressors` 中列出的名字才会被加载。
- 配置了但文件缺失、或 ABI 不是 9 的压缩器，会让通信域初始化直接失败并给出
  明确 `WARN`。配置过时会在启动时立刻暴露，而不是悄悄退回原生。

### 7.3 安装外部压缩器（以 dietgpu 为例）

1. 编译（步骤 3.4），得到 `libdietgpu.so`。
2. 复制进插件目录（步骤 3.5）。
3. 加入白名单：

   ```toml
   [compressor_plugins]
   compressors = ["dietgpu"]
   library_path = "/abs/path/to/rccl/build-extend/coccl_plugins"
   ```

4. 绑定到集合通信（下一小节）。

### 7.4 把压缩器绑定到集合通信和作用域

每个集合通信有一个可选尺寸门限和最多三个作用域：

| 作用域 | 使用者 |
|---|---|
| `default` | flat/oneshot 算法，以及「多节点但每节点 1 rank」的通信域 |
| `intra` | 层级算法（twoshot、tripleshot）的节点内腿 |
| `inter` | 层级算法的跨节点腿 |

层级算法要求 `nNodes > 1`、`localRanks > 1` 且每节点 rank 数一致。不满足时
回退到 flat/oneshot，而 flat/oneshot 读取 `default` —— 所以**多节点部署必须
同时配置 `default` 和 `intra`/`inter`**。

```toml
[normal.all_gather]
threshold_bytes = 268435456          # 小于等于这个尺寸：走原生

[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.default.config]
probBits = 10

[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.intra.config]
probBits = 10

[normal.all_gather.inter]
compressor = "dietgpu"
[normal.all_gather.inter.config]
probBits = 10
```

压缩器专属参数写在 `.config` 下，原样传给插件；插件会拒绝不认识的键。

### 7.5 常见切换示例

**给某个集合通信换压缩器**（这里 AllReduce 用零压缩的 framed 透传，而不是
`dietgpu`）：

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

**关闭某个作用域**（例如节点内腿保持原生）：

```toml
[normal.reduce_scatter.intra]
enabled = false
```

**为了正确性测试压缩一切**：把所有 `threshold_bytes = 0`
（以及 `[runtime].compression_threshold_bytes = 0`）。`0` 不是生产配置 ——
它会让每次调用都压缩。

### 7.6 本项目提供的压缩器

| 名称 | 无损 | 来源 | 说明 |
|---|---|---|---|
| `dietgpu` | **是（字节级）** | `coccl-codecs-dcu` | 推荐；AG/A2A 与整数规约逐位一致；浮点规约仅求和顺序不同 |
| `p2p` | 是（不压缩） | 树内（`build-extend/coccl_plugins/libp2p.so`） | 分帧透传；在 AllReduce 上比真正的压缩器便宜 |
| `raw` | 是（直通） | 树内（`libraw.so`） | 参考/测试 fixture |
| `sdp4bit` | **否（有损）** | `coccl-codecs-dcu` | 实验性；不要用于训练 |

要写自己的压缩器，见 [`docs/compressor-abi.md`](docs/compressor-abi.md) 和
`src/coccl-extend/include/compressor_plugin/` 下的公开头文件。插件就是一个
`lib<name>.so`，导出 `cocclGetCompressorPlugin` 并实现压缩器 ABI 9。

---

## 8. 配置文件说明

COCCL 只读一个 TOML 文件。除了你选用的压缩器所需要的部分，其他都可以省略。
从 [`configs/`](configs/) 里复制一份再改。

```toml
[runtime]
mode = "normal"                        # normal | training
compression_threshold_bytes = 0        # 全局默认门限；0 = 每次调用都压缩

[autotune]
enabled = false                        # 固定算法，便于复现
all_gather_algorithm = "oneshot"       # auto | oneshot | twoshot
reduce_scatter_algorithm = "oneshot"
all_reduce_algorithm = "oneshot"       # auto | oneshot | twoshot | tripleshot

[pipeline]
depth = 1                              # 在途分片数；1 是安全默认值

[compressor_plugins]
compressors = ["dietgpu"]              # 白名单；每个 NAME 需要 libNAME.so
library_path = "../plugins"            # 相对本文件，或绝对路径

[normal.all_gather]
threshold_bytes = 0                    # 覆盖该集合通信的门限
[normal.all_gather.default]
compressor = "dietgpu"
```

| 段 | 作用 |
|---|---|
| `[runtime]` | `mode` 和全局尺寸门限 |
| `[autotune]` | 每个集合通信用哪种算法 |
| `[pipeline]` | 同时在途的分片数 |
| `[buffer]` | 工作区分配器：`backend`、`window_bytes`、VMM 参数 |
| `[compressor_plugins]` | 压缩器白名单和插件目录 |
| `[normal.<op>]` | 按集合通信配置；`<op>` 取 `all_gather`、`reduce_scatter`、`all_reduce`、`all_to_all`、`sendrecv` |
| `[training]` | `mode = "training"` 时生效的策略 |

### 门限语义

```text
if (bytes <= threshold_bytes) -> 原生 RCCL
else                          -> 压缩路径
```

因此 `threshold_bytes` 是**仍然不值得压缩的最大尺寸**，不是开始压缩的最小
尺寸。门限使用的字节数：

| 集合通信 | `bytes` |
|---|---|
| AllGather | `每 rank 字节数 × nRanks` |
| ReduceScatter | `每 rank 字节数 × nRanks` |
| AllToAll | `每 peer 字节数 × nRanks` |
| AllReduce | 规约字节数（不乘 rank 数） |

每个集合通信的 `threshold_bytes` 覆盖
`[runtime].compression_threshold_bytes`。仓库里的数值按 8 rank
（2 节点 × 4 DCU）标定，换 rank 数后要重新测量。

### 回退到原生时的日志

某次调用走原生时，运行时按 `(通信域, 操作, 原因)` 只打印一次：

```text
COCCL native fallback comm=0x... op=N reason=<reason>[: detail]
```

| 原因 | 含义 | 处理 |
|---|---|---|
| `threshold` | 尺寸没超过门限 | 正常；需要强制压缩就设 `0` |
| `auto-threshold` | 实验性代价模型判定不压缩 | 生产用固定门限 |
| `unsupported-shape` | 对齐/整除/布局不满足 | 调整调用或接受原生 |
| `unsupported-datatype` | 没有压缩器支持该 dtype | 不支持的 dtype 属正常 |
| `unavailable-algorithm` | 没有算法候选 | 补上 `default` 作用域；检查每节点 rank 数是否一致 |
| `plugin-rejected` | 压缩器拒绝了本次调用 | 整个调用走原生；升级插件 |
| `algorithm-selection` | 选择器回退 | 检查 `[autotune]` 和固定算法 |

---

## 9. 环境变量

### COCCL

| 变量 | 取值 | 默认 | 作用 |
|---|---|---|---|
| `COCCL_ENABLE` | `0`、`1` | 关闭 | 总开关；只认字面量 `1` |
| `COCCL_CONFIG_FILE` | 路径 | — | TOML 配置；启用时必需 |
| `COCCL_BUFFER_BACKEND` | `legacy`、`vmm`、`auto`、`eager` | `legacy` | 工作区分配后端；覆盖 `[buffer].backend`。`vmm` 已验证但可能更慢，`legacy` 最稳 |
| `COCCL_PIPELINE_TRACE` | `0`、非 `0` | 关闭 | 打印 host 侧每阶段耗时 |
| `COCCL_STAGE_GPU_TIME` | `0`、非 `0` | 关闭 | 打印每阶段 GPU 时间 |
| `COCCL_P6_FULL_SCRATCH` | `1` | 关闭 | 回退到整块 scratch 解码（显存显著增大）；仅调试 |
| `COCCL_AG_TWOSHOT` | `1` | 关闭 | 旧脚本兼容：视为显式要求 twoshot |
| `COCCL_AG_TWOSHOT_LEGS` | `inter`、`intra` | 空 | **仅诊断** —— 只跑一条腿，结果不完整 |
| `COCCL_RS_TWOSHOT_LEGS` | `inter`、`intra` | 空 | **仅诊断** —— 结果不完整 |
| `COCCL_AR_FLAT_AG` | `1` | 关闭 | tripleshot AllReduce 的 A/B 诊断开关 |

诊断类变量不要在生成环境设置。**不存在** `COCCL_PLUGIN_PATH`；插件目录只由
`compressor_plugins.library_path` 决定。

### 会影响 COCCL 的 RCCL 变量

| 变量 | 为什么要管 |
|---|---|
| `NCCL_NCHANNELS_PER_PEER` | **所有节点必须一致**，否则跨节点建链可能挂起/截断；参考配置用 `8` |
| `NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA` | 网卡选择；按集群设置，要与你实际使用的节点匹配 |
| `NCCL_DEBUG`、`NCCL_DEBUG_SUBSYS` | 通信域初始化失败时用 `INFO` 排查 |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | DCU 上建议设置；不设置 RCCL 启动时会告警 |

---

## 10. 打包与部署

生产环境一般不需要带源码树。`scripts/package.sh` 会组装一个可搬移目录：

```bash
./rccl-coccl-dcu/scripts/package.sh rccl /opt/coccl \
    coccl-codecs-dcu/build/libdietgpu.so
```

布局：

```
/opt/coccl/
├── lib/            librccl.so*（打过补丁的 RCCL）
├── plugins/        libraw.so、libp2p.so、libdietgpu.so
├── cfg/            参考 TOML（library_path = "../plugins"）
├── check.sh        自检：./check.sh /opt/coccl
├── env.sh          source 之后设置 LD_LIBRARY_PATH 和默认值
├── LICENSE
└── NOTICE
```

把整个目录复制到每个节点（内容、路径都相同），然后：

```bash
source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/opt/coccl/cfg/2n8r-lossless.toml
./check.sh /opt/coccl        # COCCL_CHECK: PASS
```

`env.sh` 会设置 `LD_LIBRARY_PATH`、`COCCL_ENABLE=1`、
`COCCL_CONFIG_FILE`（默认 `2n8r-lossless.toml`）、
`HSA_FORCE_FINE_GRAIN_PCIE=1` 和 `NCCL_NCHANNELS_PER_PEER=8`。在 source
之前导出不同的值即可覆盖。

---

## 11. 排障

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 程序仍走原生 / 看不到任何 `COCCL` 日志 | `COCCL_ENABLE` 不是 `1`、配置找不到，或 `LD_LIBRARY_PATH` 里没有编译出的 `librccl.so` | 导出两个变量；`ldd your_app \| grep rccl` 应指向构建树或打包目录 |
| `failed to open compressor .../libdietgpu.so` | 压缩器没复制、名字不对、`library_path` 不对 | 把 `libdietgpu.so` 放进插件目录；记住 `library_path` 相对 TOML 文件解析 |
| 插件告警后紧接 `ncclCommInitRank -> unhandled system error` | 配置列了无法加载的压缩器 | 安装它，或从 `compressors` 里删掉（用 `NCCL_DEBUG=INFO` 看第一条告警） |
| `prepare.sh`: `RCCL version is X, this release targets 2.22.3` | 基线分支不对 | 克隆 `r-coccl-2.22.3` |
| `prepare.sh`: `RCCL HEAD is ..., recorded base is 75036cd` | commit 不对或工作区不干净 | 切到 `75036cd`；不要在改过的树上打补丁 |
| `make` 报找不到 `hipcc`/HIP 头文件 | DTK 不在 `PATH` | source DTK 的环境脚本 |
| 跨节点在通信域初始化时挂起 | `NCCL_NCHANNELS_PER_PEER` 不一致、`rsh.sh` 是相对路径、或各节点的库/插件/配置不同 | 四项都保持一致；`rsh.sh` 用绝对路径 |
| 压缩能用但更慢 | 单节点、消息太小、门限没标定 | 单节点没有带宽可省；提高 `threshold_bytes`；按拓扑重新标定 |
| 插件出现 `dlopen`/ABI 告警 | 插件不是 ABI 9，或用另一套工具链编的 | 用本运行时的 `COCCL_ROOT` 重新编译 codec |
| 超大作业预留内存失败 | 当前 DCU 驱动对每进程虚拟预留有约 2 GiB 上限 | 减小 buffer / 每进程 rank 数，见 §12 |

出问题先跑这三条：

```bash
NCCL_DEBUG=WARN COCCL_ENABLE=1 COCCL_CONFIG_FILE=... ./your_app 2>&1 | grep -i coccl
ldd ./your_app | grep rccl
./scripts/check.sh /path/to/rccl-or-bundle
```

---

## 12. 兼容性与验证状态

| 组件 | 版本 |
|---|---|
| RCCL 基线 | 海光 `custom-rccl`，分支 `r-coccl-2.22.3`，commit `75036cd`（AMD RCCL 2.22.3 + DTK 补丁） |
| DTK | 26.04 |
| ROCm / HIP | 6.3.x |
| GPU 架构 | gfx936 |
| 压缩器插件 ABI | **9** |
| 已验证拓扑 | 1 节点 × 4 DCU；2 节点 × 4 DCU（每节点 rank 数一致） |

> 状态：早期公开版本。无损路径（`dietgpu`、`p2p`）在
> 2 节点 × 4 DCU 上达到可部署形态；更大规模代码路径支持，但尚未在本环境
> 实测。

超出已验证规模时的注意事项：

- 层级算法要求每节点 rank 数**一致**。混合布局能跑，但会回退到
  native/flat，失去压缩收益。
- pipeline 临时显存按 `frameStride × ringFrames × nRanks` 增长；大作业可能
  需要调大 `[buffer].window_bytes`。
- 当前 DCU 驱动对每进程累计虚拟预留有约 2 GiB 上限；超大消息无论怎么配置
  都可能预留失败。
- 换 rank 数后先重新标定 `threshold_bytes` 再相信性能数据。

---

## 13. 仓库结构与延伸阅读

```
patches/            RCCL 集成补丁（及生成方式说明）
src/coccl-extend/   COCCL 运行时与公开插件 SDK（ABI 9）
scripts/            prepare.sh、build.sh、check.sh、smoke.sh、package.sh
configs/            参考 TOML（1n4r 原生 / 1n4r 强制 / 2n8r 部署 / 2n8r 强制）
docs/               ARCHITECTURE、BUILDING、CONFIGURATION、CORRECTNESS、ABI
examples/           env.sh、hostfile 示例、Slurm 模板
tests/              agbit.c、rsdump.c（逐位比较工具）
BASE                精确的 RCCL 基线与目标版本
```

| 文档 | 内容 |
|---|---|
| [`docs/BUILDING.md`](docs/BUILDING.md) | 详细构建说明与产物 |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | 完整配置项 |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 分层、流水线、缓冲管理 |
| [`docs/CORRECTNESS.md`](docs/CORRECTNESS.md) | 验证方法与实测数据 |
| [`docs/compressor-abi.md`](docs/compressor-abi.md) | 如何编写压缩器插件 |

压缩器源码和构建说明在配套仓库 `coccl-codecs-dcu`。

---

## 14. 许可证

BSD-3-Clause。本工作衍生自 NVIDIA COCCL 与 AMD RCCL；原始版权与修改清单见
[`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。外部压缩器
（`coccl-codecs-dcu`）单独授权。

---

## Roadmap

- **v0.2** —— 待补充。
