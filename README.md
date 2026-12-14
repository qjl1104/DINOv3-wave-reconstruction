# 波浪三维重建项目（Wave Reconstruction Project）

基于**双目立体视觉 + 示踪粒子跟踪 + 几何/物理约束（含 DINOv3 视觉特征消融验证）+ 物理约束神经网络（PINN）**
的自由表面波场重建系统：从两台相机拍摄的水面粒子视频，重建连续波面高度场 η(x, y, t)。

**[2026-12-14 修复与真实数据对照](wave_modeling/validation/20261214/README.md)**。生产入口新增上交大 50 Hz 双目观测筛选和匹配配置签名。规则波测速使用实测时刻的连续频率拟合、轨道与漂移联合估计和逐簇慢度筛查。新实验在 `wave_modeling/real_run/repair_20261214/`，原生产文件与定稿快照保留。新全量相速 1995.31 mm/s，固定测试点的 PINN 精度变化不明确。南科大二维视觉相速仍不满足单一自由波检验，暂不用于物理反演。

**[12 月 14 日追加复核与全链路重跑](wave_modeling/validation/20261214/followup/README.md)**。从两侧各 1,000 张原图在 `wave_modeling/real_run/followup_20261214/pipeline/` 重建，得到同样的 876 条合格轨迹和 1995.31 mm/s 的相速。新缓存绑定双侧原图、输入、代码、参数和输出。公共频率只用最终配对片段，时间外推主分数只用训练期有零位的测试点。南科大双目增加空间可辨识性和删组检查，视觉频率和相位连续拟合。旧表和新表分别核验。

**生产链与 2026-12-09 复核实测**。下图数字来自 12 月 9 日的独立复核目录。默认生产路径保留历史文件，独立重跑使用 `run_full_pipeline.py --output-dir <新目录>`。

```
原始图像 (left/right, 1000帧@50Hz)
  → v3 检测（白顶帽 + 圆形局部极大值 r=6 + skimage 强度图 -sm 掩膜分水岭 + 亚像素质心，零形状先验）
  → 物理外观跟踪（连续帧 5px 物理紧门 + 轨道曲率自适应重捕 + 距离/NCC≥0.55 联合代价；
     --no-foam 剔除 >1500px² 连通域天然水沫 + 带内外观分类泡沫）→ 物理跳切清洗（5px / 2.5px·gap+2）
  → 跨相机几何匹配（自动平均液面视差平面 RANSAC + 自适应波幅容差 + 自适应时变极线漂移 dy0(t)
     + 匈牙利一对一 --hung-only，不依赖 DINO 描述子，DINO 保留为消融对比路线；
     输出 1007 段 / 376971 点，其中 ≥30 帧的 936 段共 375148 点）
  → 欧拉/拉格朗日互谱验证（重叠窗口内平均位置：f_L=0.7833Hz, 漂移 U=15.8mm/s →
     欧拉 f_E=0.7898Hz，同批轨迹的平面波拟合得 0.7895Hz，外部浪高仪记录为 0.78994Hz；
     λ=2527mm, 欧拉 c_E=1996mm/s，与三阶 Stokes ~1997 在统计/标定误差内一致，排除线性深水 1977；
     粒子级联合 95% CI [1993,1998] mm/s，相位残差 RMS 14.9ms）
  → 欧拉平面波留出基线（自由双谐波，7参：R²=0.9700, RMSE=4.99mm, A1=39.7mm, A2=2.0mm）
  → PINN（互谱测向旋转传播坐标系 + 默认 learn_c=True 从 1500mm/s 隐式估计相速，
     片段级留出 R²=0.9736 / RMSE=4.68mm，c=1993.4mm/s——与互谱同源非独立测量）
  → 波成分场（欧拉主频 0.7896Hz，最小二乘中心振幅 39.2mm/理论 40，覆盖区 rms 27.8mm）
```

### 2026-12-12 修订与复测

第二轮实验的[结果表、输入指纹和复现命令](wave_modeling/validation/20261212/README.md)随代码归档。本机完整输出在 `wave_modeling/real_run/round2_20261212/`。两轮均保留生产目录和定稿快照。

- 相速增加逐簇删除检验，每次同时移除一个源粒子簇关联的全部轨迹对。在已选频率和展开周期下，慢度模长须超过最大方向的 jackknife 标准误乘以小样本参考系数。至少 4 个贡献簇，删除任一簇后二维几何仍须可辨识。全量的 436 个有效簇通过，相速保持 1995.67 mm/s。九点无传播同相噪声对照 100 次中仍有 2 次误报。
- 严格按双侧源 ID 连通分量重训，训练 750 簇、留出 187 簇，无共享簇。72,488 点同期相对高程 RMSE 4.446 mm。生产片段划分的 72,769 点为 4.683 mm，两组留出对象不同。仅对短训练段改用谐波截距后，两套评分分别为 4.453 和 4.691 mm，保留生产默认中位数。
- 新导出以最近采集帧的训练点计算 `coverage_train_distance_mm` 和 `coverage_train_t`。片段方案旧掩膜显示的网格时刻中，有 19.33% 在对应采集帧的 400 mm 内没有训练点。全部留出标签仍计分。生产缓存重读权重、重拟合训练平面并在 CPU 复算留出指标，波场按内容摘要、轴和掩码校验。
- `fit_sustech_wave_field.py` 默认在输入点文件同级的 `field/` 发布。若输出目录已有结果，本次写到新建的 `run_*` 子目录，实际路径由命令打印。各次报告分别列出输入和产物指纹。

上图保留 12 月 9 日定稿的数值。12 月 12 日复测写入本机独立目录 `wave_modeling/real_run/recheck_20261212/`。旧模型仍能用于只读核验。生产缓存新增训练配置和滤波版本约束，旧产物下次运行生产入口时会触发重算。运行生产入口前请按项目约定备份。

- **帧与匹配**　检测、跟踪和调试台按左右图像文件末尾的数字编号排序。混合后缀逐帧处理，重号、缺帧、双侧编号不一致都会报错。跟踪保留距离为零的匹配边。1.5 px 约束的是片段去漂移纵差的中位数。新匹配写出带来源指纹的 `*_dy.npz`。在原有 376,971 点上，逐点超过 1.5、5、10 px 的分别有 2,260、365、39 点。单独剔除再测速，三种结果相对原值的变化均小于 0.21 mm/s。
- **相速**　全量中 419 段至少有 100 次实际观测，427 段在补帧后跨度达到 100 帧。两遍拟合以近距基线短于半波长为前提。少于 6 对记为 `insufficient_pairs`。近距对不足 3 对、加权矩阵秩不足、条件数超过 30 或周期选择有歧义时记为 `unidentifiable`。条件区间固定原记录、拉格朗日频率、展开周期和投影方向。报告规则要求至少 100 次且至少 95% 重采样有效，该门槛本身不保证覆盖率。全量为 400/400。共享簇 1% 实验中种子 3、4、5 分别为 288、54、57 次有效，共 400 次，均只报点估计及留一簇敏感性。
- **重建**　独立目录下重训 2,500 轮，72,769 个同期、逐段去中位数的留出点上，直接推理 RMSE 4.683 mm。少于 63 次观测的 112 段共 4,246 点，RMSE 15.199 mm，占平方误差 61.46%。其余 89 段的 RMSE 2.996 mm。全部保留在主评分中。固定相速、改变初值或更换轨迹请指定 `--tag` 或独立 `--output-dir`。原始网格插值 RMSE 4.727 mm。带通导出改为拟合载波并对剩余项做边界渐变，RMSE 5.179 mm。首尾各 0.5 秒共 3,601 点由 10.166 降至 4.812 mm，仍以 `eta_wave_valid_t` 标记边界。新导出中心振幅 39.7 mm。新版调试台用 `coverage_train_t` 遮罩逐帧支持域，历史文件只有 `coverage` 时会注明限制。以上均为同窗插值检验，不能据此推断未来波况或独立绝对精度。
- **SUSTech**　跟踪和立体重建共用采集、标定和输出归属检查。新跟踪摘要按有符号帧号绑定两侧原图、标定与 2D 轨迹摘要。重建旧档须显式加 `--allow-legacy-tracks`，仍核对采集、标定路径、帧号和计数，并将无法验证的历史来源记为 `source_verified=false`。不同于 11 月 19 日默认组合的实验需明确给出独立目录。

### 2026-12-09 复核与复现

生产管线、PINN、工序调试台及 SJTU 视觉实验默认读取 `data/trajectories/trajectories_3d_v3nf_hung_dino.pkl`，生产权重和波场位于 `wave_modeling/real_run/`。复核前的旧生产文件（对应 `7b30b86`，937 个合格片段、PINN 留出 RMSE 4.61 mm）已备份并只读锁定于 `wave_modeling/real_run/_before_pipeline_update/`。默认生产路径上次全链重算使用 12 月 9 日版本，代码更新后普通运行就可能从检测开始。

复核快照位于 `wave_modeling/real_run/review_20261209/`。其中 `trajectories_3d.pkl`、`trajectories_3d_ids.pkl`、`pinn_real.pt` 和 `final_field.npz` 使用同一批重匹配结果，含 936 个合格片段，PINN 留出 RMSE 为 4.683 mm。新导出取朝向水面上方相机的高程为正，记录坐标基底及输入指纹。下方命令显式选择复核轨迹。工序调试台的磁盘行读取当前生产文件。

| 1% 的定义 | 输入和分母 | 实测结果 |
|---|---|---|
| 双视片段联合保留概率 | 左右各独立抽 10% 的跳切后 2D 片段，`q=p²` | 5/5 个种子得到相速，范围 1979–1994 mm/s |
| 双视共享粒子簇保留概率 | 对全量参考双目匹配所连接的 937 个源 ID 簇各抽一次，`p=0.01`，同时保留入选簇的左右片段 | 5 个种子分别入选 9、7、10、9、14 簇。后 3 个得到相速 1999、2007、1981 mm/s，前 2 个的互谱有效对不足 |
| 实测图像标记面积占比 | SUSTech 11/23 数据，两相机分别在固定水域 ROI 内计数，原灰度 ≥46 且局部对比度 ≥16，亮像素可能含反光 | 711 帧中 14 帧双侧均低于 1%。按同帧归档核对，这 14 帧的三角插值填充率中位数左 1.56%、右 1.29%，以左图为参考、经左右一致性筛选的 SGBM 中位数 10.05%，达到 95% 的帧数均为 0 |

共享粒子实验先筛出能关联到参考 3D 簇的左右片段。原有左侧 2,886 条中有 1,046 条入池（36.2%），右侧 4,874 条中有 1,120 条入池（23.0%）。其余单边片段在抽稀前就已排除。3/5 的相速成功数只描述这个已匹配粒子池；左右独立抽片段的实验则保留了未配对片段参与竞争的可能。

抽稀 CSV 中 `no_segments` 表示合格片段和点数均为零。`insufficient_pairs`、`unidentifiable` 也会将相速留空。复用 CSV 前会核对输入、计算代码和 3D 产物的指纹。历史文件只接受已核实的组合。旧模型 `pinn_real_v3nf.pt` 尚缺可核对的源轨迹，部分高清实验的旧水沫元数据也需用原检测配方重新生成。

可用以下 PowerShell 命令复测。两个抽稀实验都只在 SJTU 规则波上估计相速，面积实验使用 SUSTech 原图。

```powershell
$py = ".venv_fs/Scripts/python.exe"
$env:PYTHONIOENCODING = "utf-8"
$ref = "wave_modeling/real_run/review_20261209"
$run = "wave_modeling/real_run/repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
$area = "D:/Research/data/开题指标复核_20261201"
& $py particle_processing/thin_tracks_density_sweep.py --mode segments --p 0.1 --seeds 1 2 3 4 5 --output-dir "$run/density_verified/segments"
& $py particle_processing/thin_tracks_density_sweep.py --mode matched-particles --p 0.01 --seeds 1 2 3 4 5 --reference-3d "$ref/trajectories_3d.pkl" --output-dir "$run/density_verified/matched-particles"
& $py wave_modeling/eval_marker_coverage.py --raw "D:/Research/data/SUSTech/test-1-1123-20cm" --roi-dir "$area/SUSTech" --frames "$area/SUSTech1123/frames.csv" --output "$run/marker_area.csv"
& $py wave_modeling/eval_recon_baselines.py --pkl "$ref/trajectories_3d.pkl" --epochs 2000 --output-dir "$run/fixed_score"
& $py -m wave_modeling.visual_wave.run_benchmarks --datasets sjtu-wt --sjtu-pkl "$ref/trajectories_3d.pkl" --out-dir "$run/visual_sjtu"
& $py wave_modeling/run_real_pinn.py "$ref/trajectories_3d.pkl" --output-dir "$run/pinn"
& $py wave_modeling/final_visualize.py "$ref/trajectories_3d.pkl" --checkpoint "$run/pinn/pinn_real.pt" --output-dir "$run/pinn"
& $py particle_processing/track_sustech_markers.py --diameter-mm 20 --output "$run/sustech20"
& $py particle_processing/reconstruct_sustech_tracks.py --output "$run/sustech20"
# 复现 11 月 19 日 10 mm 归档时，使用 20 mm 实验冻结的几何布局
& $py particle_processing/track_sustech_markers.py --diameter-mm 10 --output "$run/sustech10"
& $py particle_processing/reconstruct_sustech_tracks.py --raw "D:/Research/data/SUSTech/test-1-1119" --tracks "$run/sustech10" --frozen-layout "$run/sustech20/stereo_summary.json" --output "$run/sustech10_frozen"
```

> **⚠ 2026-07-29 检测/跟踪体系重构（v1 → v3 全记录）**：起因是发现 v1 检测
> 大量漏检。经人工计数基准（直接看图数粒子）与全链路 A/B 实验，形成完整判决链：
> ① **v1 严格形状过滤召回仅 ~31%**（泡沫圆片经相机斜视+局部侧倾成像为椭圆，
> 轴比中位 0.68，圆度/凸度/惯性比先验物理上不成立）；v2 放宽后 ~48%。
> ② **v2 检测放宽在旧跟踪架构下无收益**：密度翻倍后泡沫间距 ~21-29px 小于
> 关联门 dist_thresh=80px，身份碎裂（每条轨迹平均 36 个身份），长片段 21→10、
> 有效测速对 88→24；dt40 左改善右崩坏，dt20 双侧雪崩——**纯距离关联在高密度下
> 没有可行窗口**（关联门打在 EKF 预测位置上，预测误差 ≫ 实际运动 1.2px/帧）。
> ③ **解法：外观辅助重捕**（`03b_tracker_appearance.py`）：连续帧 12px 紧门
> （实测运动 p99=2.3px），断档重捕改用 21×21 patch NCC≥0.55 验证——身份碎裂
> 36 刀/条 → 0.5-0.9 刀/条，段数 190→1474、≥100帧片段 21→421、主峰率
> 71%→93%、c 的 CI 宽 70→2mm/s。
> ④ **v3 检测器**（`02c_detection_v3_localmax.py`）：零形状先验——白顶帽
> （替代背景建模，预处理右图已被 CLAHE 毁掉）+ 局部极大值 + 分水岭拆粘连 +
> 亚像素质心，召回 ~95%。
> ⑤ **天然水沫必须剔除**：连通域 ≥1500px² 判据核验精度 100%；**亮度判据被数据
> 推翻**（水沫与暗标识物分布重叠）；中间带 [500,1500)px² 用外观分类器
> （n_peaks+边缘梯度，LOO 90.5%）。效果：轨迹间偏移 31.9→21.8mm、离群剔除
> 44→0、PINN R² 0.854→0.964、中心振幅恢复 37.8→39.0mm（理论 40）。
> ⑥ **偏差场检验（阴性）**：轨迹间偏移在世界系/像面坐标下均无空间结构
> （平面梯度 ~1mm/m）——是逐轨迹随机偏移，非标定系统场，逐片段中位数 debias
> 仍为正确处理。
> ⑦ **DINO 描述子采样坐标修复**：旧版在原始图上按矫正系坐标采样（错位
> 10-24px），已改矫正图采样。
>
> 旧基线（v1 配方）产物备份在 `wave_modeling/real_run/_baseline_v1/`。

> **2026-07-23 四层 bug 修复（历史记录）**：① 三角化坐标系混用（原始系射线配矫正系
> P 阵）→ 标准矫正三角化；② 2D 轨迹本就在矫正系，链上重复矫正 → `rectify_traj`
> 改直通；③ 长峰波沿波峰（≈极线）方向匹配欠约束（dy≈0、视差恒定、DINO 相似度
> 对错配全失效）→ **位置相关视差平面先验 DISP_PLANE** 消歧（fit_disp_plane.py 拟合
> +多重交叉验证）；④ 03 跟踪跨泡沫跳号（纯距离关联 dist_thresh=80px > 泡沫间距
> ~50px）→ `clean_tracks_jumpcut.py` 在 >12px 跳变处切成身份干净段。
> 修复后锚点归位：c=2033、相位残差 RMS 162→24ms、匹配 79→237 对、轨迹间偏移
> 560→19mm、PINN R² 0.196→0.456（后被 2026-07-29 链刷新到 0.964）。

---

## 物理原理总览

整条流水线的物理链条：

```
标定几何（针孔模型 + 对极几何）
   → 粒子示踪（波面的拉格朗日采样）
     → 三角测量（空间射线求交）
       → 波动方程约束的场重建（PINN）
```

水面本身透明、镜面反射、无可匹配纹理，无法直接做立体视觉；
浮性示踪粒子提供可跟踪的纹理点，并假设粒子跟随自由表面运动
（浮力 + 表面张力约束，滑移可忽略），因此粒子位置即波面的离散采样。
注意这给出的是**拉格朗日**数据（跟随粒子的轨迹），而非固定网格上的欧拉场。

**精度链条的物理约束**：本装置 Z≈4.8–6.4m，**每 ±1px 的视差/定位
误差 ≈ ±6–13mm 深度噪声**（δZ = Z²/(bf)·δd，bf=3.72e6），波幅 ~40mm
——本质是**亚像素精度的游戏**。这一条物理约束判决了所有技术路线的可行性（见"路线判决记录"）。

---

## 生产管线详解

### 1. 相机标定 `camera_calibration/`

物理模型：针孔投影 `x_pixel ~ K·[R|t]·X_world` + 径向/切向畸变。

- 输出内参 K1/K2、畸变系数、外参 R/T，并导出投影矩阵
  P1 = K1·[I|0]、P2 = K2·[R|T] 与基础矩阵 F
- 标定结果：`camera_calibration/params/stereo_calib_params_from_matlab_full.npz`
- 标定重投影误差决定整个几何链的精度上限
- 基线 1413mm，矫正后视差约 565–781px（随位置变化，对应 Z≈4.8–6.4m）

### 2. 粒子检测 `particle_processing/02*`（2026-07-29 v3 重构）

**生产：`02c_detection_v3_localmax.py`**（零形状先验）。物理依据：标识物圆片
经相机斜视+局部侧倾成像为椭圆（实测轴比中位 0.68），粘连团更无形状可言，
v1 的圆度/凸度/惯性比过滤召回仅 ~31%（人工计数基准）。
流程：原始图按标定 remap 矫正 → 白顶帽（31px，替代背景建模；预处理右图
已被 CLAHE 放大纹理毁掉，v3 不依赖 00/01 预处理）→ 自适应阈值局部极大值
→ 多峰连通域内分水岭拆粘连 → 盆地面积 ∈[12,800]px² 过滤 → 强度加权
亚像素质心。每点附 meta（area/peak/contrast/big_comp）。
产出：左 977 / 右 1322 点/帧（v1 为 158/186），召回 ~95%。
泡沫过滤：`--no-foam` 剔除 big_comp≥1 的检测点（big_comp=1：连通域
>1500px² 的天然水沫团，核验精度 100%；big_comp=2：中间带 [500,1500)px²
经外观分类器判定的水沫，特征 n_peaks+边缘梯度，42 个人工标注 LOO 90.5%）。
亮度判据已被数据推翻（水沫与暗标识物分布重叠），未使用。

历史记录（存档）：`02_particle_detection.py`（SimpleBlobDetector 严格形状
过滤，v1 生产）；`02b_detection_v2_loose.py`（放宽形状过滤，召回 ~48%，
实验证实形状路线天花板，已被 v3 取代）。

### 3. 单相机 2D 时序跟踪 `particle_processing/03*`（2026-07-29 重构）

**生产：`03b_tracker_appearance.py`（外观辅助重捕）**。架构依据（全链 A/B
实验结论）：纯距离关联在高密度下没有可行窗口——门必须 ≥ EKF 预测误差
（断档后 ~40px）又 < 泡沫间距（v3 密度下 ~15-29px），两者不相交
（dt80 身份碎裂 36 刀/条、dt40 右侧崩坏、dt20 双侧雪崩，均已实证）。
设计：EKF(匀速, Q_PROC=0.2) + 两级稀疏二部匹配（KDTree 候选 + csgraph，替代全稠密
匈牙利）——① 连续帧关联：5px 物理紧门（2026-12-08 由 12px 收紧，实测粒子轨道上限 ~2.2px/帧，
身份极纯）；② 断档重捕：轨道曲率自适应物理门 + 21×21 patch NCC≥0.55 与预测距离联合代价
（同相机时序外观稳定，避免远处巧合白斑击败近处真点），模板随每次匹配亚像素刷新；
`--no-foam` 剔除 big_comp≥1 检测点。输出与旧 03 兼容（Track/.points），
下游 jumpcut/匹配零改动。效果（2026-12-08 物理修复后）：3D 点反增 +28%（29.2→37.4 万）、
≥100 帧长片段 426 条、单帧 >15mm 跳变 1.10%→0.47%。

历史记录：`03_trajectory_tracking_2d_KLF_opus.py`（EKF+全稠密匈牙利，
纯距离关联，v1 生产；max_age=20/min_hits=5/dist_thresh=80 曾在低密度
实测为甜点——该甜点只在低密度成立）。
⚠ **跳号污染与跳切清洗（2026-07-23 引入，2026-12-08 物理化）**：`clean_tracks_jumpcut.py`
在 >5px（跨断档按 `2.5px·gap + 2px` 放宽，旧版为 12px / 4px·gap）跳变处切开、
丢弃 <20 帧碎段，产出身份干净段——该判据对新旧跟踪器均适用，仍为生产环节。

### 4. 跨相机轨迹匹配 `particle_processing/`

**几何版：`rematch_rectified.py`**（替代旧 `04_*` 与 `05_*`）。
旧 `04_trajectory_matching.py` 的"左右轨迹起止点像素距离 < 200px"预过滤
在物理上错误（本系统视差数百 px，正确匹配被系统性误杀）。
修正版：canonical 2D 轨迹点**本就在 npz 矫正坐标系**（实证：轨迹点 vs
矫正图 blob 中位 1.74px、92%<3px），直接用 dy≈0、视差为正且近恒定判据
按绝对帧号对齐匹配，三角化用矫正内参 K' 归一化 + `[I|0]`/`[I|t']` +
`R1ᵀ` 旋回，保留每点帧号；片段级匹配（短片段也接受）。
基线输出：70 条 3D 片段 / 12980 点 → `data/trajectories/trajectories_3d_v2.pkl`。

⚠ **跨相机匹配的根 bug 与修复（2026-07-23，本项目最深的坑）**：
长峰波上沿波峰（≈极线）方向的点对**同相振荡**——dy≈0、视差恒定两条
几何判据对【错误对】同样成立，匹配在该方向欠约束；DINO 轨迹描述子在
完全相同的白色泡沫间也不具区分度（相似度 ≥0.7 是"任意两泡沫"的地板，
不能当作匹配正确性证据）。旧链因此系统性接受了 d≈871px 的串号错配族，
造出整套幻影几何（Z≈4.3m、c≈730mm/s、λ≈0.93m 及"浅水"误判——
平面波表观速度沿任何轴不低于真实 c，曾据此误判深水理论被排除）。
修复：**位置相关视差平面先验**（`DISP_PLANE`，`fit_disp_plane.py` 从
紧窗可信片段 bootstrap 拟合，d = a·x+b·y+c 按左片段位置预测视差，
±15px 容差拒绝对），真家族 d≈565–781px（Z≈4.8–6.4m）。
验证：平面门拒绝 79 对（错配族）、保留 70+9 对；重投影中位 ~1.3px；
互谱相位 c=2048mm/s（理论 1976）；30mm 泡沫球按半浸有效可见直径 ~22mm
反推的视差平面与匹配平面同构（x 斜率≈−0.01、y 斜率≈+0.36）；
长片段 0.781Hz 振幅中位 ~37mm ≈ 波幅锚点 40mm。
另注：更早还曾把"未矫正原始系射线"与矫正系 P 阵混用（合成误差 ~22m），
已一并修复；重投影 1.46px vs 498px 为证——但重投影自洽≠匹配正确，
上述平面先验才是匹配正确的来源。

**生产匹配（2026-12-08/09 物理修复 + 自动视差平面版）：`rematch_dino_v2.py --hung-only`**。
默认 `DISP_PLANE=None, DISP_PLANE_AUTO=True, DISP_PLANE_TOL=None`（移除写死 SJTU 常数，不依赖静水照或标定板深度，仅用通用宽物理界：正视差 `(50, 1800) px`、深度 `(2.5, 10) m`、斜率 `|a|≤0.7, |b|≤1.5`）：
先在宽窗内用极线 `dy` 同带条件采样向量化 RANSAC 按候选二分图最大匹配数为 `±3 px` 内点计分并两轮 `±5 px` 精修自动锁定平均液面（实测 `d = -8.620e-3·x + 0.3592·y + 327.4`，611 对独立内点，精修 996 对，残差中位 `0.56 px`），再由内点逐帧扣去平均液面后的纯波浪视差振幅自洽计算走廊半宽 $\mathrm{TOL} = \max(5.0, \mathrm{P}_{90}(a_\perp) + 3\,\mathrm{MAD}_{\mathrm{plane}})$（全量自动 `11.6 px`，与斜视 55.7°、法向距 3.25m 下 40mm 波幅物理自洽）；随后自适应估计时变极线漂移 `dy0(t)`（−3.28→−2.49 px，去漂移 `|dy|≤1.5 px`）并取匈牙利一对一最严口径（**不读取也不依赖 DINO 描述子**；同步写出物理粒子 ID 边车文件 `*_ids.pkl`）。输出 **1007 条 3D 片段 / 37.7 万点（≥30 帧口径 936 条 / 375148 点）** →
`data/trajectories/trajectories_3d_v3nf_hung_dino.pkl`（历史文件名保留 `_dino` 后缀以兼容脚本）
（互谱欧拉验证：`c_E = 1996 mm/s`，与三阶 Stokes ~1997 在统计/标定系统误差内吻合，同步逐窗删除得到 `1989.9–1996.0 mm/s`，
主峰率 100%，相位残差 RMS 14.9 ms；欧拉 `f_E = 0.7898 Hz`、平面波拟合 `0.7895 Hz`，与浪高仪 `0.78994 Hz` 吻合到约 `0.05%`）。
对照：`rematch_dino_v2.py` 不加 `--hung-only` 为候选+DINO 门消融模式
（旧链修复坐标后相似度 med 0.755，2578 段/主峰率 88%/相位 RMS 61ms——
覆盖更大但噪声更高；生产维持 `--hung-only`）。
描述子 `DINOv3/compute_desc_tracks.py` 已修复矫正系采样与 ImageNet 标准归一化。

旧流程（存档参考）：`04_*` 对极约束 + DTW；`05_reconstruction_3d.py`
用 `cv2.triangulatePoints`（但丢弃帧号）。

### 5. 波动场建模（PINN） `wave_modeling/`

**合成验证：`pinn_v2.py`**（06–09 是未跑通的草稿，保留仅供对照）。
合成行波上端到端验证：场重建网格 relL2 ≈ 2.3%，c 反演误差 <0.1%。

- 控制方程：线性波动方程 η_tt = c²∇²η，c 由互谱相位法实测给定
  （本数据 c≈2.0×10³ mm/s，深水色散 c=g/ω≈1976，见"验证体系"节）。
  可选 Boussinesq 色散修正 +(h²/3)∇²η_tt
  （逼近完整 Airy 色散 ω² = gk·tanh(kh) 到 O((kh)²) 阶；
  h 必须显式传入、单位与坐标一致，无默认值以防 mm/m 混用）
- 网络：Fourier 特征（可学习频率）+ tanh MLP，输入内部归一化
- 双重损失：数据损失 + 自归一化 PDE 残差（配置点逐 epoch 重采样）
- 关键实践经验（详见 `pinn_v2.py` 文件头注释）：
  ① Fourier 特征的 sigma 必须贴近且不超过目标谱，过大会逐点背诵不泛化；
  ② 波幅 ~1e-3 m 必须归一化，否则坍缩到 η≡0 平凡解；
  ③ 物理损失需按首值自归一化，固定权重会被二阶导数的 ω² 放大压垮。

**真实数据实验：`run_real_pinn.py`**（生产数据 `trajectories_3d_v3nf_hung_dino.pkl`）。
流程：PCA 主平面 → 法向残差 η → MAD 离群剔除 → 逐片段去中位数（debias）→
跨片段去重 → **互谱相位法测传播方向并旋转到传播坐标系**
（ξ 沿传播，各向异性 Fourier sigma=(0.5,0.3,8.0)，按各维目标谱周期数推导，
推导注释在 run_real_pinn.py）→ **片段级**留出评估。

- **生产默认 `learn_c=True`（2026-12-08/09，可用 `--c` 覆盖为固定模式）与完整基线对比（`eval_recon_baselines.py`）**：
  - 全量生产 PINN（2500 epoch）以 806 段训练，在同期留出的 201 段、72769 点上得到 RMSE **4.683 mm**、R² **0.97359**、相速 **1993.4 mm/s**。各段减去自身中位数后评分。若从原测试集中剔除与训练共享粒子簇的 20 段，余下 181 段、71193 点的 RMSE 为 **4.373 mm**。
  - 同一留出集、2000 epoch 下，PINN、自由双谐波平面波、同构无 PDE 的 MLP 和同帧 Delaunay 分别为 **4.69、4.99、5.18、6.79 mm**。双谐波模型的二次振幅、相位均自由拟合。理论相速对照另用三阶深水 Stokes 色散。
  - 各档只用实际入选的训练段拟合模型所用的 PCA 平面、MAD 阈值和传播方向。评分平面与筛选阈值由 806 个训练段统一确定；留出点、去重分组和逐段去中位数的高程标签只生成一次。每档在同一批平面坐标和时刻查询模型，沿公共法向换算预测后评分。同帧有 1–2 个锚点或测试位置在凸包外时，空间基线使用最近邻。零锚点帧另报有效样本数。

  - **物理边界说明**：控制方程 `η_tt = c²∇²η` 为线性无色散波动方程（不含重力 `g`），单色波下最优 `c` 即数据自身的 `ω/|k|`，与互谱法同源——多初值收敛至 ~1993 mm/s 仅说明 `c` 可辨识，**不构成独立物理测量**；深水（`kh≈19`）下严禁套用浅水 `h=c²/g` 反演水深。图 `real_run/pinn_learnc.png`。`--tag xxx` 输出到 `pinn_real_xxx.pt` 避免覆盖生产产物。
同一批留出片段上的规则波 RMSE（mm）。全量为单次，50 段和 20 段为三个种子的均值；PINN 与 MLP 各训练 2000 epoch。

| 训练段数 | 双谐波平面波 | PINN | 纯 MLP | 同帧 Delaunay + 最近邻 | 同帧凸包内比例 |
|---:|---:|---:|---:|---:|---:|
| 806 | 4.99 | 4.69 | 5.18 | 6.79 | 94.3% |
| 50 | 5.01 | 5.23 | 15.71 | 21.29 | 57.9% |
| 20 | 5.08 | 7.54 | 22.37 | 27.07 | 25.2% |

20 段时 PINN 三个种子的 RMSE 样本标准差为 1.92 mm。在 50 段和 20 段训练的两档规则波实验中，双谐波平面波误差最低。逐种子结果、分区 RMSE、有效点数和评分集指纹见 `wave_modeling/real_run/review_20261209/fixed_score/recon_baselines_summary.csv`。

- **片段级留出评估**（seed 固定；PCA 平面、MAD 阈值、归一化 bounds 仅拟合
  训练侧，防泄漏）。**当前结果：留出片段 R² = 0.9736 / RMSE = 4.68 mm**
  （train 806 段 30.4 万点 / test 201 段 72769 点，η std 两侧 28.8/28.8mm）——
  轨迹级演进：0.196（跳切前）→ 0.456（跳切后）→ 0.854（v3+外观跟踪）→
  0.964（再加泡沫过滤）→ 0.9744（12-08 归档）→ **0.9736**（12-09 精确一对一匹配复跑）。
  ⚠ 口径注意（2026-08-04 审计，run_real_pinn_honest.py）：方向先验泄漏≈0，
  但时间外推（前 80% 时段训 → 后 20% 测）R²=-1.21——**R² 度量的是同时段
  时空插值技能，不能表述为预测能力**。
- 轨迹间常值偏移：曾 560→128→37→19mm（错配/跳切修复），v3 含泡沫时
  回升到 31.9mm，泡沫过滤后 20.8mm，**2026-12-08 极线漂移+分水岭+物理跟踪
  修复后降至 12.2mm（−41%）**。偏差场检验（2026-07-29）：该偏移在
  世界系/像面坐标下均无空间结构（平面梯度 ~1mm/m）——**逐轨迹随机偏移，
  非标定系统场**，逐片段中位数 debias 仍为正确处理。
- 另一已知现象：长轨迹原始谱被 0.05–0.08Hz 低频漂移主导——
  相机热胀冷缩导致主点漂移，师兄论文亦记载（建议预热相机）；
  分析时用 [0.5,1.2]Hz 带通取波成分。

### 6. 全链路复现与最终重建 `run_full_pipeline.py` + `final_visualize.py`

`run_full_pipeline.py`（根目录）驱动 7 个阶段。
v3 检测 → 物理外观跟踪（`--no-foam`）→ 物理跳切清洗 →
跨相机几何匹配（`--hung-only`）及双目连续性筛选（`--stereo-continuity`）→ 相位与平面波基线评估 →
PINN（`learn_c=True`）→ 最终可视化。
各缓存阶段成功后在首个产物旁原子写入 `*.pipeline.json`。时间戳仅用于提前判旧，签名缺失或不一致都会重算。检测和跟踪还检查两侧图像的帧号顺序和内容摘要。测速、基线评估每次执行，`--force` 强制全量重建。`--output-dir` 可指向空目录或本入口已创建的独立目录。省略该选项会更新默认生产路径。
旧基线产物备份在 `wave_modeling/real_run/_baseline_v3/` 与 `_baseline_v1/`。

最终重建（`wave_modeling/real_run/review_20261209/final_result.png` 和同目录 `final_field.npz`）：

- 波成分（0.6–1.0Hz 带通）：欧拉主频实测 **0.7896 Hz**（零填充 8192 + 抛物线插值，
  吻合浪高仪 `0.78994 Hz` / 名义 `0.79 Hz`）✓；
  **λ = c/f_E = 2525 mm**（PINN 反演 c = 1993.4 mm/s；三阶深水 Stokes 2529 mm、线性 2505 mm）✓；
  中心点最小二乘振幅 **39.2 mm**（理论 40，恢复 98.0%——旧 v1 链 23.4 mm）；
  波成分覆盖区 rms **27.8 mm**（原始场 28.1 mm）。
  数据：1007 条轨迹（≥30 帧口径 936 条 / 375148 点），去偏 η std 28.8 mm（正弦理论 28.3）。
- 原始稠密场在数据稀疏/边缘区含慢变结构（~0.1Hz，源于 debias 把片段
  部分周期均值映射成空间偏移 + 固定 c 波方程容许长波行波解）——
  定量重建优先用原始场。带通分量用于规则波展示，同帧训练距离 ≥400 mm 的区域留白。
- 快速核验：`verify_results.py` → `verify_results.png`。
- 交互检视：`inspect_app.py`（streamlit 工序调试台，9 个页签逐工序交互
  检查，含 v1/v2/v3 检测切换、泡沫过滤 A/B 对比）：
  `.venv_fs/Scripts/python.exe -m streamlit run inspect_app.py`。

---

## 验证体系：互谱相位法（本项目的"判官"）

**原理**：示踪粒子水平位置近似不动，其 η(t) 是 0.79Hz 单频振荡，
相位由沿传播方向的位置决定。对时间重叠充分的轨迹对，在重叠窗口内求
0.79Hz 处**互谱相位差**（arg(A·conj(B))，等效于用全部重叠样本的最优
相位估计）→ 时滞 τ_ij = Δx_ij·n/c，多对加权最小二乘解出相速度大小 c
与传播方向 n。周期模糊（τ±kT）用两遍展开：先近距对（|τ|<T/2 无模糊）
拟合初值，再对全部对选离预测最近的候选时滞重拟合，配 200 次 bootstrap CI
（对级 CI 偏乐观已坐实：bootstrap 重采样的轨迹对间强相关——每片段参与
数十对；2026-08-04 起诚实 CI 用片段级 cluster bootstrap，见下"口径修正与
基线可信度审计"）。候选周期与 τ 换算频率自 2026-08-04 起统一用实测主频
（1/f_meas），峰频做抛物线插值去 8192 栅格量化偏差（详见下节）。

**断帧处理（2026-07 修）**：全部 79 条片段存在帧空洞（实测 958 个、最长
25 帧≈0.4 个波周期）。FFT/带通前先按真实帧号重网格化：≤4 帧空洞线性插值，>4 帧空洞
零填充——窄带单频信号下零填充相位近似无偏，而长空洞线性插值会注入错误
相位。τ 换算用实测主峰频率而非固定 0.79Hz。

**为什么用互谱相位而不用互相关 argmax**：带通后信号接近纯正弦，
余弦平台期导致 argmax 在不同周期间跳变（实测 c 从 2515 漂到 3706 mm/s，
方向轴倒转）；互谱相位用全部样本，是窄带信号的正确工具。

**实现**：`wave_modeling/diag_hovmoller_xcorr.py`（诊断）；
`wave_modeling/eval_tracks.py`（把 η std / 0.79Hz 主峰率 / 相位 c
打包成"同一杆秤"，可评估任何 3D 轨迹 pkl）。

**当前基线判决（2026-12-08/09 物理修复 + 欧拉参考系 + 审稿级口径校准）**：
- 欧拉相速 **c_E = 1996 mm/s**（三阶深水 Stokes ~1997，线性深水 1977 偏低 ~1%），
  拉格朗日 c_L = 1979 mm/s，波长 λ = **2527 mm**（Stokes 2527–2529），
  936 段归入 880 个参考粒子簇，89787 个有效互谱对的粒子级联合 95% CI（条件于本记录的频率估计与相位展开） 为 **[1993, 1998] mm/s**。跨全部粒子同步删去同一段连续 127 帧，8 个窗口覆盖整个记录（末两窗重叠 16 帧）。重算得到 **1989.9–1996.0 mm/s**（最大变化 5.8 mm/s）。这是时间敏感性范围。原先按片段中位时刻分箱重采样的百分位仅反映片段权重变化。标定尺度系统不确定度约 ±8 mm/s 另计。相位残差 RMS **14.9 ms**，主峰率 **100%**。
- 沿波漂移 U = 15.8 mm/s，拉格朗日频率 f_L = 0.7833 Hz。按 `c_E = c_L + U` 换算，Hilbert 与 Doppler 的欧拉频率估计分别为 0.7898、0.7896 Hz。用训练段互谱的波数、方向和频率作初值，对这些轨迹拟合平面波得 **0.7895 Hz**，可用于核对同源数据的拟合结果。独立的浪高仪记录给出 **0.78994 Hz**，三项估计与其相差约 0.0001–0.0004 Hz。浪高仪与相机拍摄不同步，此处只比较主频。

### 历史审计记录：2026-08-04 口径修正与可信度审计（部分结论已被 2026-12-08 纠偏）

> ⚠ **重要口径纠偏（2026-12-08）**：下方 08-04 第 1 条「造波机本窗口实际产出 ≈0.783 Hz、与线性深水色散残余 −0.07%」
> 系未分离拉格朗日/欧拉参考系导致的巧合相消，**已作废**——0.7833 Hz 为粒子随 Stokes 漂移 U=15.8 mm/s 时的
> 拉格朗日遭遇频率，真实欧拉频率为 0.7898 Hz（= 浪高仪 0.78994 Hz），对应三阶 Stokes 相速 1997 mm/s。
> 下列第 2–5 条方法论审计（片段级 cluster bootstrap、短段 debias、PINN 无时间外推、两种稀疏口径分离）仍有效；
> 稀疏边界数字已于 2026-12-08 重跑更新（见文件顶部及 AGENTS.md）。

对链路逐环节做的可信度审计与修正（全部新诊断脚本，canonical 数据只读；
详见 AGENTS.md 同名节与各结果文件）：

1. **c 的 +1.6% 系统偏差查明 = 频率口径伪影，非链路缺陷**
   （`diag_c_bias_budget.py` → `real_run/diag_c_bias_budget_results.txt`）。
   分解：① 理论对比值 1976 按名义 0.79Hz，而本数据窗口实测主频
   **0.7833Hz**（去趋势+Hann+零填充+抛物线插值，多估计器一致；链路旧
   f_meas=0.7812 是 8192 栅格 argmax 量化值）——贡献 +0.87%；② 两遍去
   模糊候选周期用名义 T_WAVE 而非 1/f_meas——贡献 -0.78%。
   **修正**（已落地 eval_tracks.py / diag_hovmoller_xcorr.py /
   eval_c_block_bootstrap.py）：解缠绕周期改 1/f_meas、测频加抛物线插值
   （`peak_freq_interp`）。修正后 c=1992，对线性深水@0.7833Hz=1993
   残余 **-0.07%**。排除项：有限水深（方向相反，7.5m 池深下 h≳1.5m 即
   深水）、标定尺度（振幅证据符号混杂 + λ 与严论文独立标定互差 <0.4%）、
   fps（λ=2πΔx/Δφ 不含时钟，λ_meas 与 0.783Hz 色散吻合）。
   物理实质：**造波机本窗口实际产出 ≈0.783Hz**（浪高仪窗口 0.789-0.790Hz，
   存在沿程/沿时漂移）。三阶 Stokes 有限振幅修正 +1% 会略过冲
   （真实造波弱于永久波形，正常）。
2. **诚实 CI**（`eval_c_block_bootstrap.py`）：片段级 cluster bootstrap
   95% CI [1982,2002]（±10mm/s）；对级 bootstrap 把有效样本量高估约
   200 倍（975 片段中过半不构成有效对，独立单元 ~400 条）。
3. **debias 消融**（`diag_debias_synthetic.py`）：短片段（L=20/30 帧）
   个体振幅被压 44%/23%（不足一周期中位数有偏），但 ≥63 帧片段贡献
   91% 的点，聚合 η std 仅差 0.8%，min_len 维持不提；**逐片段振幅/相位
   分析（含 PINN 训练点筛选）只用 ≥63 帧段**。
4. **PINN 诚实版**（`run_real_pinn_honest.py` → `real_run/pinn_honest.log`）：
   方向先验改纯 train 估计 R² 不变（0.9642，泄漏≈0）；时间外推
   （前 80% 时段训→后 20% 测）R²=-1.21——**R²=0.964 是同时段插值技能，
   对外宣称时不得写成预测能力**。
5. **稀疏性能边界**（`thin_tracks_density_sweep.py` /
   `thin_density_sweep.py`，图 `real_run/thin_traj_density_sweep.png`）：
   - 历史双视片段独立抽稀（联合保留概率 q=p²）：**q=0.01
     仍产出正确 c 与振幅**（25 段/主峰率 90%/c=1990[1820,2094]）；
     q=0.0025 互谱有效对不足（3 seed 全灭）；q≈1e-4 匹配归零。
   - 可见性（逐帧 Bernoulli 抽稀，模拟检测漏检）：p=0.5 产量即 -94%
     （轨迹碎裂），p=0.25 匹配归零。
   - **结论：稀疏极限由轨迹完整性决定而非瞬时密度；12px 紧门跟踪器
     不耐缺帧是稀疏工况瓶颈**，缺帧桥接关联是明确改进点。
6. 生产 PINN 已用 `--c 1992` 重训（R²=0.964 不变），旧口径产物备份
   `real_run/_baseline_c2009/`；`run_real_pinn.measure_direction`
   仍为名义频率口径（只求方向，影响可忽略，已注明）。

**Hovmöller 显示陷阱（已修）**：旧 `field_comparison.png` 面板看似
"画得太满、静态梯度"，根因是绘图 bug——`fig.colorbar(im2, ax[2])`
把 ax[2] 当作位置参数 `cax`（色条画进指定 axes），整条色带盖住了
Hovmöller 面板；改 `ax=ax[2]` 修复（run_real_pinn.py 内有注释警示）。
细分箱（100mm×0.1s）占用率仅 11.8%，数据稀疏是事实。

---

## 路线判决记录（全部被互谱相位检验定量裁决）

### FoundationStereo 稠密路线（否决）

`foundation_stereo_test/` 完整部署（venv `.venv_fs`）：几何层面成功
（视差 100% 稠密、深度 4–9m 合理、热态 1.6s/对），但 20 帧时序残差实验：
固定系统偏差 ~141mm + 帧间涨落 ~69mm 的噪声地板，比波幅大一个量级——
瓶颈不是像素噪声而是网络在粒子间无纹理区的"假想面"偏差。
稠密路线若要可用需静水参考帧扣偏差 + 域自适应微调。

### PI-DINOv3 学习式匹配（逐帧立体：否决）

`DINOv3/` 完整流水线（冻结 DINOv3 特征 + 1D 相关体 + Sinkhorn +
几何指纹融合，自监督训练，详见其自带 README）。
`batch_pointcloud.py` 全部 1000 帧批量推理（187,729 点，~188 点/帧），
`diag_dinov3_coherence.py` 以 250mm 网格节点当"虚拟浪高仪"做相位诊断：

- **0% 节点的 FFT 主峰落在 0.79±0.1 Hz**（粒子链带通后中位 0.792 Hz）
- 去静态偏差后节点逐帧残差 std = **458mm，是波幅的 11 倍**；
  静态偏差场本身 std 539mm（−1731..+1273mm）
- 0.79 Hz 互谱相位拟合 c = 14.6 m/s——相位无结构，纯噪声

物理根源：soft-argmax 在 16px patch 相关上的视差精度是 patch 量级
（自评 disparity jitter ~7px/帧）→ ±237mm 深度噪声（34mm/px × 7）。
**判决：DINOv3 逐帧点云不能并入 PINN 训练集。**

两轮修复（均实测否决）：
① snap 亚像素细化（`refine_subpixel.py`）：训练头预测位置 97% 不落在
任何右图 blob ±8px 内——粗匹配本身就不可靠，无从细化；
② 描述子最近邻（`match_descriptor_nn.py`，DINO 特征双向互查 +
Lowe ratio + NCC 复核）：~35 匹配/帧、相似度中位 0.774，
15% 节点出现 0.79Hz 主峰（vs 0%），但 0.79Hz 振幅中位仅 3.4mm、
c 拟合仍无结构。深度分布与粒子链一致（中位 6.1m vs 6.3m）——
**近平面表面上，错匹配产生的 3D 点空间上看着合理（其波长评估只差
15% 的原因），但时间不携带真实局部运动**，互谱相位检验正是抓这一点。

### DINOv3 描述子时序跟踪替代 KLT（否决）

`track_descriptor.py`（缓存关键点 + 描述子，匈牙利帧间关联）轨迹量是
KLT 的 10 倍，`match_dino_tracks.py`（匈牙利 1-to-1）得 336 条 3D 片段 /
11.3 万点，去偏 η std≈50mm、38–51% 片段见 0.79Hz 主峰——但**互谱相位
完全无结构**（c 拟合 8.7–34 m/s 均为噪声）。根因是**身份扩散**：轨迹在
相似 blob 间以每次 <8px 的小步随机游走，频率与振幅对（都在 0.79Hz 振荡）
但相位游走（片段内前后半段相位差中位 62°，仅 14% <1rad）。三轮修复
（匈牙利全局指派 / 门控 25→8px 随断档缩放）都只能缓解不能根治：
KLT 锁的是图像块内容本身，描述子在重复纹理上的区分度救不了相位。

### DINOv3 动态阴影视觉波场直接回归（`wave_modeling/visual_wave/`：几何泄漏审计挂起）

`wave_modeling/visual_wave/` 探索用冻结 DINOv3 特征从掩膜后的图像差分回归波面高程 η。SJTU 的时间留出设有间隔（`train fr≤794, test fr≥804`）。SUSTech 按实验时窗划分，ForLiu 同期稀疏评估按轨迹留出。ForLiu 在每档实际入选锚点上重新拟合平面，并按该平面重新采样图像特征。

`python -m wave_modeling.visual_wave.render_dense_fields` 默认从生产轨迹和 `wave_modeling/visual_wave/outputs/train_pool_score/` 中的结果绘图。只传入其他 `--sjtu-pkl` 时，视觉评估、几何审计和绘图共用该目录下按轨迹内容命名的子目录，例如本次的 `sjtu_af1b8d2d1f29/`。显式传入的 `--out-dir` 优先。此次图 3 使用已核对的 37,460 点预测缓存和对应的冻结权重，图 4 的 SJTU 面板使用同一批点重新计算的对时与错帧对照。下面另行列出 37,498 点复核快照的结果。

**2026-12-09 几何泄漏审计**（结果见 `wave_modeling/real_run/review_20261209/visual_sjtu/geometric_leak_audit.csv`）：
由于三库的真值 η 均只在**图像中可见的漂浮标识物**处存在，测试时在标识物 `η=0` 平均液面投影脚点 `proj(xyz_p)` 采样图像特征会构成**隐式立体几何泄漏**——图像中标识物/掩膜孔洞实际位于 `proj(xyz)`，相对查询点的像素偏移量与 `η` 呈线性关系：
- 三库测试点距最近掩膜 `≥1` ViT patch（SJTU 约 51 原生 px，SUSTech/ForLiu 32 px）的比例均为 **`0.00%`**（SUSTech 100%、ForLiu 71.7%、SJTU 48.0% 直接落在掩膜内，其余均在 DINO `3×3` 池化感受野内）；
- `Offset_oracle` 只使用最近三个掩膜连通域质心的像素偏移和查询点坐标。在 SUSTech 同窗比较（训练 14.1–20 s，测试 26–36.2 s，1391 点），其 **R² 为 0.879**，DINO L6 为 0.603。在 SJTU 本次复核的 37,498 个点上，`Offset_oracle` 的 **R² 为 0.696**。在 ForLiu 的 B1 训练、B2+B3 测试上为 0.251。`STATIC_UNION` 遮蔽了 75–89% 的图像面积。
- 错帧对照在留出帧间做一一指派。SUSTech 以 14.1–20 s 为训练窗时，L6 三帧模型的 R² 从对时的 0.603 降到错帧的 −0.389。SJTU 用本次重匹配轨迹得到 **37,498 个留出点**，两帧因果 Ridge 对时的 RMSE 为 **7.04 mm**（R² 0.941），错开至少 36 帧后为 **38.78 mm**（R² −0.801）。逐项结果和输入指纹见 `real_run/review_20261209/visual_sjtu/sjtu_wrong_time_control.csv`（相对于 `wave_modeling/`）。归档的 Huber MLP 对照使用旧轨迹、旧权重和对应的 37,460 个点，R² 由 0.951 降至 −0.783。
- ForLiu 历史按片段抽稀的记录保存在 `wave_modeling/visual_wave/outputs/train_pool_score/forliu_sparse_by_seed.csv`。旧版每个种子使用 561 条候选训练轨迹确定评分法向，5% 档选择 28 条训练。三个种子有 5,786 个共同支持观测，5% 档 GaussianBlend、Delaunay 加最近邻外插的种子等权 RMSE 分别为 20.65、33.91 mm，100% 档为 11.92、12.83 mm。已知身份可跨片段，旧结果仅描述该片段划分。新版按身份分组，命令和分母见下文。
**判决：在获得独立于图像可见标识物的外部真值（如浪高仪/激光阵列）之前，该模块的 `R²` 混有隐式立体偏移信号，不得在论文中宣称为“纯暗水外观回归 η”，亦不得将每帧观测测试图像的视觉模型与测试期零输入的 PINN 时间盲外推作不对等比较。**

### 2026-12-12 视觉实验复核与运行

原有 `visual_wave/outputs/blind_hole_study/`、`blind_hole_probe/` 目录保留历史数字。新实验请使用独立目录。历史网格缺少当时原图及特征权重的完整身份记录，`--audit-legacy-cache` 只做诊断。不能把历史数值作为新版已验证的分数。

- **SUSTech 盲洞**　每次预测逐侧、逐时滞审核所有参与融合的邻格，并记录相交、未知、缺测和回退权重。通过判据限于能明确归属的紧致亮区及其完整膨胀轮廓。10.8 px 固定余量只是几何选择参数。从原图复跑 1,391 个留出点，R56 两帧单点通过 849 个、相交 0 个、未知 542 个，R88 五帧分别为 637、29、725 个。新网格模板对全部贡献节点核查后，分别有 305、206 个预测通过。与同点单点基线相比，改善量的配对区间都包含零。真实图像中仍可能有分离反光等其他线索。
- **四种网格对照**　`Full` 使用全空间网格。`Query` 只用查询点在参考平面上的投影与固定几何余量。`Guarded` 按训练窗内左右相机各时滞的位移范围和亮区尺寸选格，整次预测通过实测核查才写入 `*_guarded_checked.csv` 的预测列。`Observed` 依赖目标实测轨迹，剔除相交和未知节点后重新归一化，只作事后诊断。若失去支持则留空。比较方法时用 `common_templates`、`both_times` 或 `checked_with_b0` 对齐样本。锁定模型的斜率增益仅在固定训练几何和背景上交叉拟合解码器。
- **稠密频率**　[原图复跑](wave_modeling/validation/20261212/dense_validation_summary.json)中合窗频率 1.483 Hz 的 206 个有效格点时刻中，204 个来自 20–26 秒过渡窗。26–36.2 秒单独筛选没有达到 15 次观测要求的测点，无法据此给出该测试窗频率。
- **For Liu**　B1 中 747 段按原始轨迹归并为 650 个已知身份组。种子 42、43、44 各留出 162 组，从 488 组训练池嵌套抽取 24、49、122、488 组。外层测试和内层五折均按组隔离。共同支持数分别为 1,991、1,801、1,703。跨 B1 和 B2/B3 未能关联的身份仍按未知处理。中心在孔内与整片膨胀亮域位于孔内分列，粘连亮区可能包含邻居。

For Liu B1 的 64 px 盲洞按已知组重跑。第二轮在 60 个内层折中分别拟合水面、投影、裁片并调参，四个密度档采用各自种子内的共同支持点，三个种子等权。[逐种子明细](wave_modeling/validation/20261212/forliu_blind_sparse_by_seed.csv)和[折内训练、验证组](wave_modeling/validation/20261212/forliu_blind_sparse_meta.json)随仓库发布。5% 档的 5,495 个点次中，两帧膨胀连通域均在孔内的有 4,282 个，越界 1,111 个，未知 102 个。未标注的标记仍在图中。下表描述有标记场景的同期融合，单位 mm。100% 档几何插值误差最低。

| 训练池保留率 | 实选组数 | Delaunay 加最近邻外插 | 锚点加像素 | 锚点加 DINO | 锚点加错时 DINO |
|---|---:|---:|---:|---:|---:|
| 5% | 24 | 37.57 | 24.05 | 23.10 | 43.12 |
| 10% | 49 | 30.48 | 22.52 | 21.37 | 43.85 |
| 25% | 122 | 19.38 | 19.90 | 18.11 | 39.24 |
| 100% | 488 | 14.13 | 16.56 | 14.77 | 29.10 |

以下 PowerShell 命令使用本地原图和特征权重。每次从新目录开始，同一次的锁定模型、连续场和耦合实验使用同一目录。

```powershell
$env:PYTHONIOENCODING = "utf-8"
$py = ".venv_fs/Scripts/python.exe"
$run = "wave_modeling/real_run/visual_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $py -m wave_modeling.visual_wave.run_benchmarks --datasets forliu-sparse --out-dir "$run/forliu_grouped"
& $py -m wave_modeling.visual_wave.eval_forliu_blind_sparse --output-dir "$run/forliu_blind"
& $py -m wave_modeling.visual_wave.audit_forliu_predictions --input-dir "$run/forliu_blind" --output-dir "$run/forliu_strata"
& $py -m wave_modeling.visual_wave.render_scheme_ab_figures --scheme B --output-dir "$run/forliu_blind"
& $py -m wave_modeling.visual_wave.probe_blind_hole --output-dir "$run/probe"
& $py -m wave_modeling.visual_wave.run_blind_hole_study --output-dir "$run/study"
& $py -m wave_modeling.visual_wave.eval_zerodc_multilag --output-dir "$run/study"
& $py -m wave_modeling.visual_wave.render_scheme_ab_figures --scheme A --output-dir "$run/study"
& $py -m wave_modeling.visual_wave.eval_blind_dense_wavefield --output-dir "$run/study"
& $py -m wave_modeling.visual_wave.eval_visual_physics_coupling --output-dir "$run/study"
& $py -m wave_modeling.visual_wave.render_blind_hole_figures --study-dir "$run/study" --probe-dir "$run/probe" --output-dir "$run/figures"
```

### DINOv3 的最终落位（消融对照，非当前生产必需模块）

2026-12-08 实测（补齐 ImageNet 标准归一化后，10 帧 3,740 个真对应粒子）：
归一化使跨视角全图 AUC 从 0.836 升至 0.882、同极线 AUC 从 0.684 升至 0.721，
但受白色同质泡沫外观上限约束，同极线 ±5px 内单帧 Top-1 仍仅 43.2%。
故生产匹配维持纯几何匈牙利一对一（`--hung-only`），DINOv3 保留为跨视角验证与消融对照路线。

### 2026-07-29 检测/跟踪体系判决（本轮新增，全部同一杆秤）

**检测路线**：
- v1 严格形状过滤（否决）：召回 ~31%（人工计数基准），形状先验物理不成立（椭圆成像）；
- v2 放宽形状过滤（否决）：召回 ~48%，且下游纯距离跟踪碎裂（36 刀/条），
  长片段 21→10、有效对 88→24——检测红利被跟踪吃掉；
- **v3 零形状先验（采用）**：召回 ~95%，左 977/右 1322 点每帧。

**跟踪架构**：
- 纯距离关联（否决）：关联门无可行窗口（≥EKF 预测误差 ~40px 且 < 泡沫间距
  ~15-29px，dt80 碎裂/dt40 右崩/dt20 雪崩）；
- **外观辅助重捕（采用）**：紧门 12px + NCC≥0.55 重捕，碎裂 0.5-0.9 刀/条，
  全部裁判指标数量级改善。

**泡沫判据**：
- 连通域 ≥1500px²（采用）：核验精度 100%；
- 亮度判据（否决）：水沫与暗标识物分布重叠，中位数几乎相同；
- 中间带外观分类（采用）：n_peaks+边缘梯度，LOO 90.5%。

**静态偏差场假说（否决）**：轨迹间偏移在世界系/像面坐标均无空间结构
（梯度 ~1mm/m），逐片段中位数 debias 保持。

**匹配口径**：匈牙利一对一（采用，主峰率 93-94%）优于候选+DINO 门
（85%，覆盖更大但噪声更高）。

**DINO 描述子采样坐标（修复）**：原始图→矫正图采样（错位 10-24px 消除）。

---

## 实验参数（刘晔恒硕士论文，SJTU 2025，`021010910059.pdf`）

本项目数据与下列参数同出一源（原始图像 2560×1600 = Phantom VEO-E340L
原生分辨率；**2026-07-23 匹配修复后实测全部吻合，锚定成立**）：

- 场地：SJTU 多功能拖曳水池 300m×16m×7.5m，实验区距造波机 ~70m，拍摄区 3×3m
- 相机：2× Phantom VEO-E340L，**帧率 50 Hz**，单段 2967 帧 = 59.34s
  （本项目数据为其中 1000 帧 = 20s）
- 规则波：**振幅 A = 0.04m，频率 f = 0.79 Hz**，深水色散波长 λ = 2.5017m
  （c_理论 = λf ≈ 1.976 m/s）
- 水深：论文只给出池深 7.5m、未写明实际充水深度；但对 λ=2.5m 的波，
  只要 h≳1.5m（kh≳3.8，tanh(kh)≈0.999）深水近似即成立，
  c_理论 对任何合理充水深度都稳健
- 标记物：圆形聚乙烯泡沫（直径 30mm）；另有两个波高传感器做对照
- 注意：同门期刊论文（*Spatial-temporal measurement of waves in
  laboratory based on binocular*, Coastal Engineering 177, 2022）是
  **另一套小水槽装置**（14×1×1.2m、水深 0.80m、相机 1280×1024、
  T=0.57–1.14s），参数不可混用

**真值核验（2026-07-23 跳切修复后重测，全部一致）**：
1. 频率：数据侧主频 **0.759–0.797 Hz**（浪高仪 0.78994）✓。
   （2026-08-04 精测：抛物线插值主频 **0.7833 Hz**，区间宽度系粗 bin/
   短窗估计器差异；本窗口造波机实际产出 ≈0.783Hz，见"口径修正"节。）
2. 振幅：去偏 η std **27.9mm**（正弦理论 28.3）、PINN 场中心点 23.4mm、
   长片段 0.78Hz 振幅中位 ~37mm（浪高仪/论文 A=40mm，链路对振幅有衰减）✓。
3. 波速/波长：互谱相位 c = **2033 mm/s**（理论 1976；方向先验独立测
   1956，两估计夹住理论）、λ = c/f = **2579mm**（理论 2502）✓；
   严志勇论文自身双目拟合 k=2.462（λ=2.552m）亦在此区间。
4. 几何：匹配平面 Z≈4.8–6.4m、ξ 孔径 2768mm > 1λ——满足论文
   "拍摄区须容纳一个完整波长"的设计约束 ✓。
（曾误判：匹配修复前的错配几何给出 c≈730/λ≈0.93m，一度怀疑数据
并非大水池实验、并反推"浅水 h≈57mm"——该推断同时与 H/h≈1.4 的
物理不可能性冲突，已于 2026-07-23 证伪，见第 4 节。）

---

## 关键物理假设与误差来源

| 环节 | 假设/误差源 | 控制手段 |
|---|---|---|
| 标定 | 重投影误差 | 多姿态标定板、覆盖整个视场 |
| 采集 | 两相机**硬同步** | 同步触发；不同步会使运动粒子三角测量错位 |
| 采集 | 相机热漂移（0.05–0.08Hz 低频） | 预热相机；分析时带通剔除 |
| 示踪 | 粒子无滑移跟随水面 | 选用中性浮力/浮性粒子、足够小 |
| 检测 | 亚像素定位精度；形状先验物理不成立（椭圆成像） | v3：零形状先验（顶帽+局部极大值+分水岭） |
| 采样 | 帧率 vs 波频（Nyquist）；粒子密度 vs 空间分辨率 | 实验设计 |
| 跟踪关联 | 纯距离门在高密度下无可行窗口 | 外观辅助重捕（紧门+NCC 验证） |
| 检测污染 | 天然水沫团（变形、质心漂移）混入标识物 | 连通域面积 + 带内外观分类（--no-foam） |
| 三角化 | 逐轨迹随机常值偏移（~12.1mm std，非空间场） | 逐片段 debias（偏差场假说已证伪） |
| 匹配 | 长峰波沿波峰方向匹配欠约束（串号错配）+ 极线漂移 dy0(t) | 自动视差平面 RANSAC + 自适应波幅容差 + 时变极线校正 dy0(t) + 匈牙利 1-to-1 |
| PINN | 线性无色散波动方程 + 可学习相速 c（与互谱同源，非独立测量） | 深水单频规则波成立；稀疏下优于纯数据插值但逊于解析平面波；多频波需色散模型 |

---

## 数据保护与复现性警示

**2026-07 修复后已重跑**：`trajectories_3d_v2_dino.pkl` 与 `wave_modeling/real_run/*`
已为修复后三角化的产物；修复前版本备份于 `data/trajectories/_prefix_backup/` 与
`wave_modeling/real_run/_prefix_backup/`（含旧 3D pkl、旧描述子缓存、旧 PINN 产物，
确认无误后可删）。2026-07-23 匹配修复（视差平面先验）后已二次重跑，
现网产物为正确几何。注意这些 pkl **未被 git 追踪**，再次重跑前务必备份。

**canonical 数据（勿删勿覆盖）**：
生产链产物（2026-07-29 起，v3 配方，均可由 `run_full_pipeline.py` 重新生成）：
`data/detections/detections_*_v3.pkl(+_meta)`、
`data/trajectories/trajectories_2d_*_v3nf.pkl(+_jumpcut)`、
`DINOv3/desc_v3nftracks_*.pkl`、`data/trajectories/trajectories_3d_v3nf_hung_dino.pkl`。
历史存档：`trajectories_2d_*_optimized.pkl`（v1 时代 2D 轨迹原始输出）；
对照组保留：`trajectories_3d_v3app_hung_dino.pkl`（v3 含泡沫）、
`trajectories_3d_v2_dino.pkl`（v1 生产链产物）。
旧基线 PINN/可视化产物备份：`wave_modeling/real_run/_baseline_v1/`；
旧频率口径（c=2009 时代）PINN/可视化产物备份：
`wave_modeling/real_run/_baseline_c2009/`（2026-08-04 口径修正前）。
抽稀实验产物（可由 `thin_*_density_sweep.py` 幂等再生成）：
`data/detections/thin/`、`data/trajectories/thin/`、`data/trajectories/thin_traj/`、
`DINOv3/desc_thin*`；结果 `wave_modeling/real_run/thin_*`。
注意这些 pkl **未被 git 追踪**，再次重跑前务必备份。

严志勇论文参考数据（浪高仪 4s 曲线数字化 + 全部统计值）：
`data/reference/yan2021_gauge/`（含使用方法警告：浪高仪在拍摄区域外
且不同步，只能比位置无关统计量或互相关反演位置）。

当前磁盘上的预处理图像（2025-08-24 生成）与上述 2D 轨迹并非同一代——
在其上用现行 `02_particle_detection.py`（08-03 版）重检 + 默认参数 03 +
rematch，仅得 6 条片段 / 741 点（当前 v2 为 70 条 / 12980 点）。
v2 的 2D 轨迹来自 08-07 代的预处理+检测组合（检测 pkl 已删、
预处理已被覆盖，疑为 `02_particle_detection_visible_opus_9/92.py`
系列——该系列实为"预处理+形状分类"一体脚本；其默认配置输出过净，
KLT 会"饿死"，直接复跑不能复现）。要扩容轨迹需先复现 08-07 代组合。

**工程陷阱（均已踩过并修复）**：
- 目标关联：完全相同的目标（白泡沫）做纯距离关联必然跳号——
  跟踪（03）如此，跨相机匹配亦如此；判据要留物理上限
  （跳切清洗：步长 >12px 即非物理），且匹配/跟踪效果要用下游物理量
  （η std、相位 RMS）对拍，不能只看关联数。
- 跨相机匹配：长峰波上沿波峰（≈极线）方向的点对同相振荡，dy≈0 与
  视差恒定对错配同样成立——必须加位置相关视差先验（DISP_PLANE）消歧；
  且重投影自洽 ≠ 匹配正确（错配也能投回原像素）。
- 坐标系：先弄清数据在哪个坐标系（本项目 canonical 2D 轨迹本就在
  矫正图坐标系，实证 1.74px）——`cv2.undistortPoints` 传不传 R、
  输入是原始还是矫正像素，三种组合错一种就是 ~22m 中位误差。
- Hann 窗频谱振幅必须除以窗增益：2|X|/Σw（≈4|X|/N），写 2|X|/N 会系统性
  偏小 2 倍，直接污染振幅真值对比。
- 断帧序列不能直接 rfft（压缩频率轴），也不能跨长空洞线性插值（注入错误
  相位）：≤4 帧插值、>4 帧零填充（各 wave_modeling 脚本的 `_regrid_uniform`）。
- DINOv3 侧：不建 dataset 直接推理时必须先把 `cfg.IMAGE_WIDTH/HEIGHT`
  按标定图尺寸回填（几何指纹要除图像对角线，默认 0 → 除零 →
  全帧视差 NaN，`batch_pointcloud.py` 已处理）。
- 绘图：`fig.colorbar(im2, ax[2])` 的位置参数是 `cax` 不是 `ax`，
  会把色条画进面板盖住数据（run_real_pinn.py 内已改 `ax=ax[2]`）。
- pickle 跨脚本：`Track` 等类按 `__module__` 记录路径，
  importlib 动态加载 03 脚本时需把类的 `__module__` 改为 `__main__`
  并注入命名空间（`run_03_default.py`/`run_03_tuned.py` 已处理）；
  反序列化用 rematch_rectified.py 的同名桩类接管。

---

## 参考文献与开源工具

**立体波面测量（经典方法）**
- Benetazzo (2006), *Measurements of short water waves using stereo matched image sequences*, Coastal Engineering（WASS 系统）
- Wanek & Wu (2006), *Automated trinocular stereo imaging system for 3D surface wave measurements*, Ocean Engineering（ATSIS）
- de Vries et al. (2011), 立体视觉测自由表面波高
- Gallego et al. (2014), *Space-time ocean wave measurement using variational stereo*

**折射/纹影法（单相机测波面坡度，实验室水槽适用）**
- Moisy, Rabaud & Salsac (2009), *A synthetic Schlieren method (FS-SS)*, Experiments in Fluids
- Gomit et al. (2013), *Free surface measurement by stereo-refraction*, Experiments in Fluids

**PINN 与波动建模**
- Raissi et al. (2019), *Physics-informed neural networks*, JCP
- Sallam (2024), *PINN + Fourier features 从水平速度反演波面*, arXiv:2409.19851
- Haitsiukevich & Ilin, *bif-PINN 求解自由表面水波问题*, JCP
- [DeepXDE](https://github.com/lululxvi/deepxde)：PINN 快速实验框架

**开源工具**
- 检测/跟踪：[TrackPy](http://soft-matter.github.io/trackpy/)（Crocker–Grier 亚像素检测 + Crocker–Grier/LAP 链接）
- 特征匹配：[LightGlue](https://github.com/cvg/lightglue)（SuperGlue 的快速继任者）
- 视觉基础模型特征：[DINOv3](https://github.com/facebookresearch/dinov3)（本项目用于匹配验证/消歧）
- 稠密立体匹配：RAFT-Stereo、[IGEV-Stereo](https://github.com/gangweiX/IGEV)、[FoundationStereo](https://github.com/NVlabs/FoundationStereo)（zero-shot，已判决不适用）
