# WoSt Multiphysics Demos on Newton (NVIDIA Warp)

基于 **Newton 1.10** 与 **NVIDIA Warp** 的无网格 GPU 随机游走（Walk-on-Spheres / Walk-on-Stars / Walkin' Robin / Screened-Poisson / Drift-Diffusion）多物理场交互仿真集合。

仓库仅保留以下 **7 个核心场景** 及运行所需的 Newton 引擎核心与 3D 资产，拉取后配置好环境即可直接运行：

1. **月球车热仿真（原有场景）** — `robot_walkin_robin_lunar`
   - Walkin' Robin + Decomposed Subdomains 混合稳态热仿真、OmniLRS 月表地形、WASD 驾驶、3D 热力图叠加。
2. **月球车月表静电鞘层 + 月尘悬浮/吸附** — `wost_lunar_dust`
   - 外域 Screened-Poisson WoS 求解 $(-\Delta + \lambda_D^{-2})\phi = 0$ 与 $\mathbf{E}=-\nabla\phi$，4,000 颗带电月尘粒子悬浮并沿电场线吸附至太阳翼与天线。
3. **高压避雷针尖端放电** — `wost_lightning_rod`
   - 外域 Laplace WoS 求解避雷针尖端电场集中、实时 $|\mathbf{E}|$ / 等势线切面、3D 电场线与分叉先导电弧/电晕放电。
4. **次表面散射雕像（Stanford Bunny & Stanford Dragon）** — `wost_sss_statue`
   - 暗室可拖动背光聚光灯 + 3 通道 RGB Screened-Poisson WoS 体积透光渲染，支持在 UI 中一键切换兔子/龙模型与 4 套半透明材质预设。
5. **蜡烛内部体积次表面散射** — `wost_sss_candle`
   - 火焰强点光源在融蜡柱体内部的 RGB Screened-Poisson 体积光扩散，顶部通透发亮、向下平滑红移衰减。
6. **微流控芯片双色层流混合（玩法 A）** — `wost_microfluidics`
   - 蛇形微通道 + 交错 3D 微柱障碍物，GPU 反向 Drift-Diffusion 随机游走解 $\mathbf{u}\cdot\nabla c - D\Delta c = 0$，蓝黄两色层流融合为祖母绿，叠加 1,800 颗示踪微珠。
7. **3D 多孔介质双色染料渗透扩散（玩法 B）** — `wost_porous_dye`
   - 3D 滤芯内嵌 44 颗不可渗透固体微球，红/蓝染料经 3D WoS（带微球 Neumann 反射）在曲折孔隙中混合为紫色，支持实时拖动 XY/XZ 切面。

---

## 环境配置（Python 3.11+ & NVIDIA CUDA GPU）

### 方式一：Conda / pip（推荐）

```bash
git clone https://github.com/bln1234/WoSt.git
cd WoSt

conda create -n wost python=3.12 -y
conda activate wost

pip install -r requirements.txt
pip install -e . --no-deps
```

### 方式二：uv

```bash
git clone https://github.com/bln1234/WoSt.git
cd WoSt
uv pip install -r requirements.txt
uv pip install -e . --no-deps
```

---

## 运行场景

### 直接使用 Python 命令（Windows / Linux 通用）

```bash
# 0. 原有月球车热量仿真
python -m newton.examples robot_walkin_robin_lunar

# 1. 月球车静电鞘层 + 带电月尘悬浮/吸附
python -m newton.examples wost_lunar_dust

# 2. 高压避雷针尖端放电
python -m newton.examples wost_lightning_rod

# 3. 次表面散射雕像（默认 Bunny；可加 --mesh dragon 或在左侧面板切换）
python -m newton.examples wost_sss_statue
python -m newton.examples wost_sss_statue --mesh dragon

# 4. 蜡烛体积次表面散射
python -m newton.examples wost_sss_candle

# 5. 微流控芯片双色层流混合
python -m newton.examples wost_microfluidics

# 6. 3D 多孔介质双色染料渗透扩散
python -m newton.examples wost_porous_dye
```

### Windows PowerShell 快捷脚本

```powershell
# 原有月球车热量仿真
.\run_walkin_robin_lunar.ps1

# 6 个新 WoSt 场景
.\run_wost_demos.ps1 lunar_dust
.\run_wost_demos.ps1 lightning_rod
.\run_wost_demos.ps1 sss_bunny
.\run_wost_demos.ps1 sss_dragon
.\run_wost_demos.ps1 sss_candle
.\run_wost_demos.ps1 microfluidics
.\run_wost_demos.ps1 porous_dye
```
