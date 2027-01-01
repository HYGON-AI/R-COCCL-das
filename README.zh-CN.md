# R-COCCL-das

**面向海光 HCU（gfx936）的 RCCL 2.22.3 无损集合通信压缩运行时。**
[English](README.md)

本仓是 COCCL 的运行时部分：给 RCCL 2.22.3 源码打补丁，把压缩运行时编译进
`librccl.so`，并通过 `dlopen` 加载压缩器插件。应用仍然调用标准 `nccl*` 接口，
不需要改代码，也不需要 `LD_PRELOAD`。

真正的压缩器在配套仓库 **`coccl-codecs-dcu`** 中（`dietgpu`：无损、推荐；
`sdp4bit`：有损、实验性）。本仓另带两个不压缩的透传插件（`raw`、`p2p`）。
要获得实际压缩效果，需要同时使用两个仓库。

```
R-COCCL-das（本仓）                         coccl-codecs-dcu
  给 RCCL 打补丁并构建 librccl.so               构建 libdietgpu.so、libsdp4bit.so
  自带 libraw.so / libp2p.so      <──────       make new 会把它们放进 build/plugins/
  按 library_path 加载 lib<name>.so
```

---

## 环境要求

| 组件 | 要求 |
|---|---|
| 硬件 | 海光 HCU，gfx936 |
| 软件栈 | DTK 26.04（`hipcc`、HIP 运行时）、CMake ≥ 3.21、C++17、GNU make |
| RCCL 源码 | 海光 `rccl-dtk` 分支 `dtk-26.04`，提交 `5c890362fee6dedf3a8febc00cc15bbb3a18199e`（RCCL 2.22.3） |
| 可选 | MPI（`mpicc`/`mpirun`），用于测试和冒烟运行 |

本仓沿用历史名称 `R-COCCL-das`，发布内容是 RCCL 集成补丁与 COCCL 运行时，
不是一份完整的 RCCL fork。

补丁需要 [`BASE`](BASE) 记录的公开 `HYGON-AI/rccl-dtk` 基线，并非任意
RCCL 2.22.3 源码。克隆 `https://github.com/HYGON-AI/rccl-dtk` 的
`dtk-26.04` 分支（提交 `5c890362fee6dedf3a8febc00cc15bbb3a18199e`），再将 `RCCL_SRC` 指向该目录。
来源核验状态见[第三方声明](THIRD_PARTY_NOTICES.md)。

---

## 快速开始

在 bash 中设置两个路径，之后统一用 `make <目标>`：

```bash
export RCCL_SRC=/path/to/rccl                 # RCCL 2.22.3 源码树
export CODECS_DIR=/path/to/coccl-codecs-dcu   # 可选；若与本源码仓同级可自动发现

make new        # 打补丁、构建 librccl 与压缩器，并整理到 build/
make check      # ldd、导出符号检查、逐个 dlopen 插件
make tests      # 构建 agbit/rsdump 与 12 个标准 rccl-tests 测试程序
make smoke      # 用内置 AllGather 测试程序跑 1n4r 冒烟（4 进程）
```

`make new` 依次执行四步：`prepare`（打补丁并把 `src/coccl-extend` 安装到
`$RCCL_SRC`，可重复执行）、`rccl-build`（在 RCCL 源码树内执行 `make new`）、
`stage`、`codecs`。产物目录：

```
build/
├── lib/          librccl.so.1.0 及符号链接
├── include/      生成的 nccl.h、rccl.h、rccl/rccl.h
├── plugins/      libraw.so、libp2p.so、libdietgpu.so、libsdp4bit.so
├── cfg/          参考配置（library_path = "../plugins"）
├── env.sh        source build/env.sh 即可设置运行环境变量
└── tests/        agbit、rsdump、all_reduce_perf、all_gather_perf 等
```

其他目标：

| 目标 | 作用 |
|---|---|
| `make new`（默认） | prepare + 构建 RCCL + 构建压缩器（有 `CODECS_DIR` 时）+ stage |
| `prepare` / `rccl-build` / `stage` / `codecs` | `new` 的各个独立步骤 |
| `make tests` | 在 `build/tests/` 构建正确性助手与标准 rccl-tests |
| `make probe` | 在 `build/bin/` 构建 tuner 使用的 `coccl_probe` |
| `make check` | 检查 `build/lib` 与 `build/plugins` |
| `make check-compliance` | 运行本地许可证与 HCU 构建输出检查 |
| `make smoke` | 用已构建运行时跑 AllGather 正确性冒烟 |
| `make package` | 把 `build/{lib,plugins,cfg}` 整理到 `dist/coccl` |
| `make calibrate` | 构建每台机器专用的标定工具 |
| `make calibrate-run SWEEP=...` | 测量并生成 `configs/calibrated-<host>-<case>.toml` |
| `make clean` | 删除 `build/`、`dist/` 与构建出的辅助程序 |

变量：`RCCL_SRC`、`CODECS_DIR`、`ARCH`（单一 GPU 目标，默认 `gfx936`；可用
`ARCH=gfx938` 覆盖；忽略多架构 `AMDGPU_TARGETS`；别名 `HIP_ARCH`）、
`CODECS_TARGETS`（默认 `all`；设为 `dietgpu` 可跳过约 19 分钟的 `sdp4bit`
构建）、`JOBS`、`BUILD_DIR`、`OUT`、`MPI_HOME`（`mpicc`/`mpirun` 不在 `PATH`
时）；冒烟相关的 `TOPO`（`1n4r`/`2n8r`）、`SIZE`、`ITERS`、`HOSTFILE`、
`SMOKE_CFG`。
不要使用 `make legacy`：本版本只支持 `make new`（extend 运行时），旧的
`coccl*` 显式接口不包含在本发布线中。

### 冒烟参数

```bash
make smoke                                        # 1n4r，强制压缩（需要 dietgpu）
SMOKE_CFG=build/cfg/1n4r-native.toml make smoke   # 仅原生冒烟
cp examples/hostfile.example hostfile && $EDITOR hostfile
make smoke TOPO=2n8r                            # 2 节点 × 4 HCU（默认 ./hostfile）
```

冒烟使用 `build/tests/all_gather_perf`（自动构建），当 RCCL 报告零越界时输出
`COCCL_SMOKE: PASS`。直接运行测试程序前请先 `source build/env.sh`（或把
`build/lib` 放到 `LD_LIBRARY_PATH` 最前）：DTK 环境的 `LD_LIBRARY_PATH` 优先于
二进制的 RUNPATH，否则会加载 `/opt/dtk/lib/librccl.so.1`。无共享文件系统的集群上，所有节点的构建路径必须一致；若
使用 MPI `rsh.sh` agent，必须填写绝对路径。

---

## 开启压缩

在作业环境中：

```bash
source /path/to/build/env.sh        # 打包后则是 source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/path/to/build/cfg/2n8r-lossless.toml
./your_app
```

关键环境变量：

| 变量 | 含义 |
|---|---|
| `COCCL_ENABLE=1` | 总开关（仅字面值 `1` 开启） |
| `COCCL_CONFIG_FILE` | TOML 策略文件；所有 rank/节点内容必须一致 |
| `COCCL_BUFFER_BACKEND=legacy` | 工作区后端；`legacy` 为默认且安全的选择 |
| `NCCL_NCHANNELS_PER_PEER=8` | **所有节点必须一致** |
| `HSA_FORCE_FINE_GRAIN_PCIE=1` | HCU 上推荐设置 |

**没有** `COCCL_PLUGIN_PATH`。压缩器从 `[compressor_plugins]` 的 `library_path`
下按 `lib<name>.so` 查找；相对路径按 TOML 文件所在目录解析；只有 `compressors`
中列出的名字才会被加载；未知的压缩器参数会被拒绝。

随附配置：

| 配置 | 拓扑 | 行为 |
|---|---|---|
| `1n4r-native.toml` | 1 节点 × 4 HCU | 仅原生（节点内压缩无收益） |
| `1n4r-smoke.toml` | 1 节点 × 4 HCU | 强制压缩，用于正确性验证 |
| `2n8r-lossless.toml` | 2 节点 × 4 HCU | 固定门限：AG/RS/A2A 用 `dietgpu`，AR 用 `p2p`；无损 |
| `2n8r-lossless-forced.toml` | 2 节点 × 4 HCU | 相同算法，所有门限为 0；验证用 |

门限语义是 `bytes <= threshold_bytes -> native`，所以门限是**仍然走原生的最大
尺寸**，不是开始压缩的最小尺寸。AG/RS/A2A 的尺寸为 `size × nRanks`，AllReduce
不乘 rank 数。随附 2n8r 门限只是某一台机器的测量值——换机器或 rank 数后应重新
标定（见下文）。实验性 `threshold_bytes = "auto"` 不使用。

完整字段、作用域（`default`/`intra`/`inter`）、缓冲区与回退告警见
[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)；自定义插件接口（ABI 9）见
[`docs/compressor-abi.md`](docs/compressor-abi.md)。

---

## 无损保证与正确性

使用 `dietgpu` 时：

- AllGather、AllToAll（浮点与整数）与原生**逐字节一致**；
- 整数 ReduceScatter / AllReduce **逐位一致**，包括多节点分帧路径；
- 浮点 ReduceScatter / AllReduce 只在浮点求和顺序上与原生不同（压缩数据本身
  精确还原）；实测约 2 ulp（量级 ~3 的结果上 `4.8e-7`）。原生 RCCL 换算法时
  自身也会改变浮点位；
- 插件启用 bf16 支持时，bf16 集合通信逐位一致；
- `p2p` 为分帧透传：天然无损，但不节省字节。

`dietgpu` 已在完整 32 位对抗模式（NaN、非规格化数、无穷、所有指数）上验证零
比特错误。库内 `agbit` 对 AllGather 做同样的检查：

```bash
source build/env.sh
export COCCL_CONFIG_FILE=$PWD/build/cfg/2n8r-lossless-forced.toml
mpirun -np 8 --hostfile hostfile build/tests/agbit 16777216
```

`rsdump` 按 rank 导出 ReduceScatter 接收缓冲，便于原生与压缩结果逐字节比较
（整数用 `cmp`，浮点比较相对误差）：

```bash
mpirun -np 4 build/tests/rsdump int 33554432 /tmp/rsdump native
mpirun -np 4 build/tests/rsdump int 33554432 /tmp/rsdump compressed
cmp /tmp/rsdump/native.r0 /tmp/rsdump/compressed.r0
```

`make tests` 构建的标准 `*_perf` 来自上游 rccl-tests（12 个标准集合通信；见
`tests/rccl-tests/VENDORED.md`），可用于带宽对比与 `-c 1` 数据检查。

**已知限制**：`sdp4bit` 是有损 4/8-bit 量化压缩器，不属于无损路径。早期版本
在训练中出现的间歇性 NaN 是运行时接收缓冲复用 bug，已在 0.2.0 修复
（`coccl_dcu@55e2690`），但 `sdp4bit` 仍为有损、实验性。压缩只在跨节点带宽
成为瓶颈时有收益：单节点配置保持原生，固定门限应按机器重新标定。

---

## 每机器标定

门限和算法选择取决于节点数、rank 数、HCA 与压缩器构建。`tools/calibrate` 是
普通用户程序（只调用公开 `nccl*` 接口），测量当前机器上的真实库并生成配置：

```bash
make new                      # 先构建运行时与压缩器
cp tools/calibrate/sweep.toml.example tools/calibrate/sweep.toml
$EDITOR tools/calibrate/sweep.toml   # 节点数、每节点 rank 数、hostfile，可选 depth/sizes
make calibrate-run SWEEP=tools/calibrate/sweep.toml
# -> configs/calibrated-<host>-<case>.toml
```

标定默认从 `build/plugins` 加载插件。runner 测量探针尺寸并检查正确性（无损
变体要求逐位一致，其余检查相对误差），每个 case 输出一份配置。完整字段与
集群/共享文件系统注意事项见 [`tools/calibrate/README.md`](tools/calibrate/README.md)。

---

## Tuner 与 probe

`tools/tuner/` 是纯 Python 标准库实现的本地增量策略调优器，通过
`coccl_probe` 探测已构建的运行时；`make new` 之后运行 `make probe` 会在
`build/bin/coccl_probe` 生成它。本地 DB 布局、环境变量和一次性
`--tune --export-toml` 流程见 [`tools/tuner/README.md`](tools/tuner/README.md)。

---

## 打包与部署

```bash
make package OUT=/opt/coccl
/opt/coccl/check.sh /opt/coccl
```

除运行时、插件、配置和辅助脚本外，打包目录还包含 `LICENSE`、`NOTICE`、
`THIRD_PARTY_NOTICES.md` 和 `licenses/tomlplusplus.txt`。把同一目录复制到每个节点并
`source /opt/coccl/env.sh`。额外插件可手动
放入 `plugins/`（或运行 `scripts/package.sh build /opt/coccl extra.so`）。
`examples/slurm-smoke.sbatch` 是两节点 Slurm 模板，使用构建出的
`all_gather_perf`。

---

## 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `prepare.sh: integration patch does not apply` | RCCL 源码版本或基线提交不对；恢复干净的 `dtk-26.04` 树（`5c890362fee6dedf3a8febc00cc15bbb3a18199e`） |
| `error: build/... missing; run 'make new' first` | 先运行构建目标，再跑 tests/check/package |
| 冒烟报 `needs plugins: libdietgpu.so` | 设置 `CODECS_DIR` 后重跑 `make new`，或用 `SMOKE_CFG=build/cfg/1n4r-native.toml` |
| `failed to open compressor .../libNAME.so` | 插件未构建/复制，或 `library_path` 不对（相对 TOML 文件解析） |
| 应用仍走原生、无 COCCL 日志 | 检查 `COCCL_ENABLE=1`、配置文件路径，以及 `LD_LIBRARY_PATH` 是否找到 `build/lib/librccl.so` |
| 跨节点在初始化处挂起 | 各节点 `NCCL_NCHANNELS_PER_PEER` 不一致、`rsh.sh` 是相对路径，或节点的 lib/plugins/config 不同 |
| `undefined symbol: cocclAllReduce...` | 程序链接了旧的 legacy `coccl*` 接口；本运行时只接管标准 `nccl*` 接口 |
| 压缩后更慢 | 单节点、小消息或门限未标定；运行 `make calibrate`，或调大 `threshold_bytes` |
| 插件 `dlopen` / ABI 告警 | 用本运行时的 `COCCL_ROOT` 重新构建压缩器，ABI 必须为 9 |

调试命令：

```bash
ldd build/tests/all_gather_perf | grep rccl
NCCL_DEBUG=WARN COCCL_ENABLE=1 COCCL_CONFIG_FILE=... ./your_app 2>&1 | grep -i coccl
make check
```

---

## 仓库结构与文档

```
patches/        L1 集成补丁（针对 rccl-dtk dtk-26.04 / 5c890362）
src/coccl-extend/  L2 运行时（同步自上游 commit bc60861）
configs/        参考 TOML 配置
scripts/        prepare / build / stage / check / smoke / package / calibrate / hcu-build-log
tests/          agbit、rsdump、精简后的标准 rccl-tests 源码与 check-compliance.sh
tools/          calibrate、probe（coccl_probe）、tuner
docs/           ARCHITECTURE.md、CONFIGURATION.md、compressor-abi.md
```

进一步阅读：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)（分层、算法、缓冲区、
版本固定）、[docs/CONFIGURATION.md](docs/CONFIGURATION.md)（全部 TOML 字段与
环境变量）、[docs/compressor-abi.md](docs/compressor-abi.md)（插件契约）、
[patches/README.md](patches/README.md)，以及配套仓库 `coccl-codecs-dcu`。

## 上游与许可证

COCCL 合规对照使用上游 `https://github.com/hpdps-group/coccl.git` 的
`coccl_dcu` 分支，提交 `03ba23d499f2da29382823b2678091751b9c1437`
（BSD-3-Clause）。这是审计对照基线，不代表已确认运行时导入版本
（[BASE](BASE) 记载的 `bc60861`），也不是独立的 RCCL 补丁基线。

Modified by Hygon Information Technology Co., Ltd. 原创贡献见 [`NOTICE`](NOTICE)。
本仓采用 BSD-3-Clause；第三方组件保留各自许可证。来源与许可文件见
[`LICENSE`](LICENSE)、[原始上游 `LICENSE.txt`](LICENSE.txt) 和[第三方声明](THIRD_PARTY_NOTICES.md)。
分发包含外部插件的部署包时，须随包提供该插件构建对应的许可证与声明。
见[发布检查清单](docs/RELEASING.md)。
