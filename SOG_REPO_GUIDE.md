# `deepmd-kit-sog` 仓库分支说明与 DPA4C/DPA4 + SOG + ZBL 使用指南

本仓库（[`Johnsonjz/deepmd-kit-sog`](https://github.com/Johnsonjz/deepmd-kit-sog)）维护 **SOG-Net 长程相互作用（Sum-of-Gaussians, CubeS2/QuadS 网格求解器、多卡 NCCL z-slab 与多卡融合优化）** 的独立可用发行版，并与上游 PR（[`deepmodeling/deepmd-kit#6167`](https://github.com/deepmodeling/deepmd-kit/pull/6167)）物理隔离，确保论文公开与日常训练不受上游合并进度阻塞。

---

## 1. 分支、Tag 与本机物理分离目录

### 云端分支与标签（`Johnsonjz/deepmd-kit-sog`）

| Ref | 指向基线 | 用途说明 |
| :--- | :--- | :--- |
| **`main`**（默认分支） | `pr/b-canonical` (`31d128bd`) + 本说明文档 | **推荐使用（最新完整版）**：已对齐 `upstream/master`（`08585ee2`），包含 **`#6186` DPA4C/DPA4 + 长程 + ZBL/NLH 短程桥接**、`#6160` 1-block ghost 剪枝与分桶 GraphReplay、`#6199` DPA4.5 加速，以及全部 SOG 多卡性能优化（z-slab 设备端规约、`FusedShapes<128>`、基于 `LocalNodeExtent` 的 1-block 长程剪枝、NCCL P2P 反向力折叠）与审稿修复。 |
| **Tag `paper-sec4.5`** | `dc9e598e`（永久锁定） | **论文复现快照**：SOG-Net 论文 Section 4.5 在 8× NVIDIA H20 上跑数所使用的原始代码快照（不含 `#6186` ZBL 桥接），永久只读。 |
| **`perf/multigpu-scaling`** | `dc9e598e` | 与 `paper-sec4.5` 一致的原始性能测试分支快照。 |

### 本机（8× H20）物理分离目录

| 用途 | 本地独立仓库路径 | 当前分支 | Remote `origin` |
| :--- | :--- | :--- | :--- |
| **独立发行 / 论文快照 / ZBL 训练仓库** | `/root/code/sog_h20/deepmd-kit-sog` | `main`（含 ZBL） | `git@github.com:Johnsonjz/deepmd-kit-sog.git` |
| **上游 PR #6167 开发与校验仓库** | `/root/code/sog_h20/deepmd-kit-perf` | `pr/b-canonical` | `git@github.com:Johnsonjz/deepmd-kit.git` |

> **本机当前运行环境说明**：本机已激活的 Python 可编辑安装与 `/root/code/sog_h20/dp_perf_install`（SM90 `libdeepmd_op_pt.so` + Kokkos LAMMPS 插件 `dpplugin.so`）均已基于最新 `31d128bd` 编译安装，**本机无需重编即可直接启动 DPA4C/DPA4 + SOG + ZBL 训练与冻结**。

---

## 2. DPA4C / DPA4 + SOG + ZBL 短程桥接训练指南

> **重要前置要求**：
> 1. 必须使用 **`pt_expt` 后端**（命令行加 `--pt-expt`，例如 `dp --pt-expt train input.json`）；标准 `pt` 与 `jax` 后端均已按上游 `#6186` 禁用 `long_range`。
> 2. 启用 `bridging_method` 时，`model.type_map` **必须是标准化学元素符号**（如 `["O", "H"]`、`["Li", "S"]`），用于查表获取原子序数与共价半径。

### 2.1 `bridging_method` 参数说明

在 `model` 段配置短程解析排斥桥接（支持与 `long_range` 无缝组合；内部展开为 `linear_ener` 组合，压缩推理时由融合 CUDA 算子 `dpa4c_canonical_compress_long_range_energy_force` 在同一次边反向扫描中计算）：

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `bridging_method` | `str` | `"None"` | 短程排斥势类型，不区分大小写：`"zbl"`（Ziegler–Biersack–Littmark 通用屏蔽库仑势）、`"nlh"`（Nordlund–Lehtola–Hobler 元素对拟合屏蔽势）或 `"None"`（关闭）。 |
| `bridging_truncation` | `float` | `1.1` | 解析排斥势截断半径（以每对原子的共价键长倍数计）；截断处减去三次泰勒多项式，保证 $C^3$ 光滑、单调非负且在截断外严格为零。 |
| `bridging_clamp` | `float \| null` | `0.75` | 学习型描述符的近距离钳制比例（相对训练集每对元素接触下界 `data edge`）；低于该距离时描述符看到的间距被冻结，完全由解析 ZBL/NLH 承担排斥。设为 `null` 可关闭钳制。 |
| `bridging_support` | `int` | `3` | 计算每对元素 `data edge` 时选取的第 $k$ 小帧内最短间距序位（避免单个极端构型拉偏下界）。 |

### 2.2 `DPA4C + SOG + ZBL` 训练配置模板（`input.json` 片段）

```json
{
  "model": {
    "type_map": ["O", "H"],
    "bridging_method": "zbl",
    "bridging_truncation": 1.1,
    "bridging_clamp": 0.75,
    "bridging_support": 3,
    "descriptor": {
      "type": "dpa4c",
      "rcut": 6.0,
      "channels": 64,
      "lmax": 3,
      "precision": "float32"
    },
    "fitting_net": {
      "neuron": [128, 128, 128],
      "activation_function": "silu",
      "precision": "float32"
    },
    "long_range": {
      "type": "latent_charge",
      "channels": 1,
      "charge_net": {
        "neuron": [128, 128],
        "activation_function": "silu",
        "precision": "float32"
      },
      "kernel": {
        "type": "sog",
        "n_gaussian": 4,
        "trainable": true
      },
      "charge_constraint": {
        "type": "total_charge",
        "source": "fixed",
        "value": 0.0
      },
      "periodic": true,
      "k_grid_mode": "ragged",
      "kspace_tolerance": 1e-8,
      "mesh_backend": "midtown",
      "force_mode": "ad",
      "pme_order": 6,
      "pme_accuracy": 1e-4
    }
  }
}
```

> **提示**：
> - 训练阶段在小尺寸周期性 DFT 胞（192–1,536 原子）上推荐保持 `k_grid_mode: "ragged"`（精确 direct $k$-sum，零网格混叠误差且允许 $\sigma_m$ 自由演化）；
> - 推理/冻结阶段自动按 `mesh_backend: "midtown"`（CubeS2 样条，`pme_order: 6`）与 `pme_accuracy: 1e-4` 走融合 CUDA 网格与多卡 NCCL z-slab 求解器。
> - 如需训练 **DPA4（SeZM）+ SOG + ZBL**，仅需将 `model.type` 设为 `"dpa4"` 并把 `descriptor` 改为 DPA4 配置即可，其余 `bridging_method` 与 `long_range` 字段完全相同。

### 2.3 启动训练与冻结

```bash
# 本机 H20 加载运行环境（设置 CUDA 13.0 compat、OpenMPI-UCX 与库路径）
source /root/code/sog_h20/env_h20.sh
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

# 1) 训练（单卡示例；多卡可使用 torchrun）
dp --pt-expt train input.json

# 2) 冻结压缩为 SM90 .pt2（含融合 ZBL pair_table + SOG midtown 长程算子）
export CC=gcc CXX=g++ DP_AUTOTUNE=0
dp --pt-expt freeze -c model.ckpt.pt -o model_sog_zbl.pt2 --compress
```

---

## 3. 多卡 LAMMPS Kokkos 推理常用环境变量

```bash
source /root/code/sog_h20/env_h20.sh

export SOG_MIDTOWN_SLAB=1        # 多卡启用分布式 NCCL z-slab FFT（单卡自动忽略）
# export SOG_SLAB_IK=1           # 可选：在 z-slab 路径启用 ik 傅里叶力求导
# export DP_NCCL_REVERSE_COMM=0  # 可选：关闭 Kokkos NCCL P2P 反向力折叠，回退至 MPI
```

---

## 4. 在其他机器部署或同步后续 PR 更新

### 在新机器克隆使用

```bash
# 最新版（含 DPA4C/DPA4 + SOG + ZBL + 多卡优化）
git clone git@github.com:Johnsonjz/deepmd-kit-sog.git

# 如需严格复现论文 Section 4.5 原始快照
git clone --branch paper-sec4.5 git@github.com:Johnsonjz/deepmd-kit-sog.git
```

### 将后续 PR #6167 进展同步到 `deepmd-kit-sog`

```bash
cd /root/code/sog_h20/deepmd-kit-sog
git fetch /root/code/sog_h20/deepmd-kit-perf pr/b-canonical
git checkout main
git merge FETCH_HEAD
git push origin main
```
（上述操作不会触动 `paper-sec4.5` tag 与 `perf/multigpu-scaling` 分支。）
