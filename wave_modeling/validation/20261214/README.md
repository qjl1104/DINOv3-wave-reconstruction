# 波浪三维重建修复与真实数据对照

**[追加修复和原图全链路复跑](followup/README.md)** 补充了缓存、短窗干扰、南科大可辨识性和连续测频、分数重算、时间外推及重采样检查。本文保留首轮结果，南科大表内的离散 FFT 频率仅用于复算当时的表。新增 `--followup` 可同时检查后续产物。

2026 年 12 月 14 日，以 `8349c7f` 为修复前基线。上交大短窗测速偏差已解决，主波参数稳定。筛选后留存观测的局部运动更连续，固定测试点上的轨道和 PINN 误差只略有变化。南科大静水偏置可降低，但二维相位仍不支持按单一自由波解释。

小型表和核验脚本保存在本目录。[本机对照图](../../real_run/repair_20261214/final/repair_comparison.png)、逐点数据、重训权重和网格在独立目录 `wave_modeling/real_run/repair_20261214/`。生产目录原有 150 个文件逐个核对 SHA-256，全部保留。原始相机数据、旧生产缓存与只读定稿均未覆盖。

## 上交大规则波

### 将测速修改和三维筛选分开

从全量 1,000 帧的既有双侧检测、元数据和跳切后二维轨迹重做配对和三角化。未重新检测整套图片。旧配置重配得到的三维轨迹与原生产文件 SHA-256 相同。下面先固定它只换测速，再加入双目筛选。全量测速要求每段至少 30 次观测，轨道统计要求至少 200 次。

| 指标 | 原方法 | 仅换测速 | 再筛三维点 |
|---|---:|---:|---:|
| 合格段 / 实测点 | 936 / 375148 | 936 / 375148 | 876 / 370502 |
| 有效相位对 | 89787 | 89436 | 89077 |
| 欧拉频率 Hz | 0.789832 | 0.789411 | 0.789413 |
| 欧拉相速 mm/s | 1995.672 | 1995.113 | 1995.315 |
| 相位残差 RMS ms | 14.925 | 8.116 | 6.702 |
| 第 0–109 帧 mm/s | 2307.16 | 1992.63 | 1993.00 |
| 第 300–409 帧 mm/s | 2325.33 | 1996.79 | 1997.57 |
| 第 600–709 帧 mm/s | 2307.10 | 1994.66 | 1994.30 |

详见[轨道和物理量](sjtu_physics.json)以及[原短窗](short_before.json)、[仅换测速](short_estimator.json)、[联合修复](short_filtered.json)。七个真实截窗中，联合修复后全部约为 1993–1998 mm/s。相位拟合方式、有效轨迹和配对数量均变化，14.925 到 6.702 ms 的降幅不能全部归功于清洗。

**三维筛选的作用与代价**。逐帧回查两侧非水沫检测质心，邻近峰在 12 px 内消失且面积增至至少 1.5 倍时，降低疑似合并点的权重。剔除校正后极线纵差超过 3 px 的观测。动态规划选取累计置信度最高的可行观测子序列，相隔 Δ 帧的两点允许距离为 6Δ+6 mm。这是上交大 50 Hz 工况的保守门限。这里只解决不可信观测进入三维结果的问题，不恢复合并时不可辨的圆片中心，也不保证所有小错配都被排除。

- [逐点审计](selection_audit.json)核对了 1007 段的 ID、顺序和所有保留行。376971 点保留 373609 点，保留率 99.11%。剔除的 3362 点中，953 点因极线纵差被拒，2409 点因路径不一致被拒。825 个疑似合并观测中剔除 413 个。未改坐标、未插补。筛选前后掩码和诊断保存在 `*_dy.npz`。
- 至少 30 次观测的轨迹中，连续帧超过 15 mm 的位移从 1742/366575 降到 0/360760，最大值 76.67 降到 12.00 mm。归零由单帧 12 mm 上限直接保证。原最大跳变 279→280 帧保留 280 帧，所在段从 49 点降至 27 点，不再纳入主统计。
- 同一批 876 段中，连续三帧的中点残差 RMS 由 1.641 降至 0.839 mm。缺帧区间从 7525 增至 8866，最长连续缺测从 11 帧增至 67 帧。筛选代价包含覆盖损失。[门限敏感性](gate_sensitivity.json)中将步长和余量同时设为 5、6、7、8 mm，相速为 1995.31、1995.31、1995.28、1995.10 mm/s。
- [分块轨道留出](orbit_holdout.json)将 1000 帧分为 8 个不重叠的 125 帧块，训练去掉测试块及相邻一帧，重新估计共享拉格朗日主频、重新筛选训练点。两组均用常量、线性漂移和一阶谐波拟合相机坐标。训练至少 200 点、测试至少 30 点的共同轨迹上，保留全部 344507 个原始测试观测。三维距离 RMS 3.472→3.465 mm，P95 6.716→6.683 mm。该项以既有整段双目关联和极线漂移为条件，衡量内部重复性，无外部三维真值。

### 测速和物理检验

在实测时刻做连续频率最小二乘，避免 110 帧原长 FFT 硬带通只留下 0.9091 Hz 的问题。沿水平轨道联合拟合正弦和线性漂移，在共同时间范围比较中心位置。用多普勒关系换算欧拉相速。至少覆盖一个完整周期，要求实测占比至少一半，继续检查载频一致性、近距对、几何秩、展开和逐簇删除后的慢度分辨率。未用目标相速裁剪估计。

- 42 组合成无噪声行波中，41 组返回有效相速，最大相对误差小于 10⁻⁶。另 1 组为 75 帧、0.67 Hz，首末观测不足一周期，拒绝测速。[慢度试验](resolution.json)将筛查参考半径从 95% 提到 99%。另留的 500 组同相噪声试验误报从 6 降到 0，500 组行波检出由 500 降到 448，损失都在四测点组。探索用的 700 组同相样本仍有 5 组误报。
- 新结果的拉格朗日频率为 0.783155 Hz，波长 2527.59 mm。[400/400 次粒子簇重采样](bootstrap.json)的相速条件 95% 区间为 1993.48–1997.68 mm/s。833 个簇中 434 个贡献相位对。区间固定了本记录、频率、展开周期及投影方向，未含标定等系统误差。[同步删除 127 帧的 8 窗复算](cleaned_time_deletion.json)为 1993.78–1995.87 mm/s。
- 浪高仪仅能对照统计主频 0.78994 Hz，修复后差 −0.000527 Hz，较原先稍大。三阶 Stokes 参考值随测得频率和振幅重算为 1998.37 mm/s。实测低 3.05 mm/s，约 0.15%。理论值在上述条件区间外，差值小于项目另计的约 ±8 mm/s 标定尺度不确定度，不能据此宣称严格验证理论或同步瞬时波高。
- 376 条长轨迹的中位沿向、竖向、横向振幅为 40.795、40.680、0.414 mm，振幅比 1.006，相位差绝对值 89.19°。欧拉二次振幅 2.059 mm，理论约 2.041 mm。把拉格朗日坐标只留一阶再变换仍得到 2.057 mm，二次谐波与圆轨道证据相关，不能重复计作独立非线性验证。
- 漂移 15.816 mm/s，按名义 40 mm 振幅计算的理想值 19.728 mm/s，仍低约 20%。没有独立流速、回流或示踪响应测量，未给漂移加经验校正。

[抽稀复跑](sparse_selection.json)使用每档自身可见的邻域信息。左右片段各独立保留 10% 时，五个种子都能测速，1981.45–1995.90 mm/s，仅两个种子可报区间。共享参考簇各保留 1% 时，旧法三个种子通过，新法仅种子 3 通过，1993.25 mm/s，288/400 次重采样有效，不报区间。种子 1、2 缺少配对，4、5 未通过更严格的慢度筛查。[逐帧双侧各留 50%](visibility_selection.json)用 2000 张原图重跑跟踪、跳切和匹配。实际联合占比中位数约 25.7%，筛后最高 37.4%，拒绝测速。

## PINN 与插值支持

[固定测试点对照](paired.json)使用原粒子簇划分。参考模型的独立重训结果与 12 月 12 日 `cluster_median/pinn_real.pt` 的 SHA-256 相同。所有模型均训练 2500 轮。保留同一训练集 PCA 基底、归一化范围、逐段去中位数规则、187 个测试簇的 72488 个原始测试点、坐标和标签。训练点从 304468 减至 301530，训练簇 750→742。用 2000 次配对测试簇重采样计算修复后减修复前的 RMSE 差值区间，未计入多次独立训练的波动。

| 固定测试点 | 直接 RMSE mm | 变化的 95% 区间 mm | 相对 PDE 残差 |
|---|---:|---:|---:|
| 原模型 | 4.4462 | — | 0.516% |
| [筛训练点，固定原方向](paired_frozen.json) | 4.4395 | [−0.0324, +0.0172] | 0.674% |
| 筛训练点，用训练数据重估方向 | 4.4401 | [−0.0313, +0.0174] | 0.565% |

两组区间均跨过零。用 30000 个相同伪随机归一化位置自动微分，计算方程残差 RMS 与时间二阶导数 RMS 之比。规则波保留常相速 PDE，允许常数偏移，不提供绝对零位或多频色散保证。未根据测试集虚构初始面或边界时程。没有已知水池边界激励，不能将这一插值网络当作初边值求解器。

[按各自数据重新划分并导出网格](native_holdouts.json)时，片段留出 RMSE 从 4.683 mm / 72769 点变为 4.351 mm / 69209 点，新划分仍有 17 个共享参考簇。粒子簇留出从 4.446 mm / 72488 点变为 4.676 mm / 66534 点，新划分无已知共享簇。两项都换了测试集，不能据此判断模型优劣。`before_cluster` 是原始轨迹配新测速重训，和固定标签对照的旧模型分开记录。新片段留出的 PINN 相速 1992.61 mm/s，导出波分量主频 0.7896 Hz，参考点振幅 39.7 mm，属于同源复核。

插值要求查询在训练网格范围内，所有非零权重角点在对应帧都有训练支持。用[原四组模型](support_before.json)复核，旧片段留出中原判定邻域内 71747 点有 352 点依赖无支持角点。严格支持 71395 点的 RMSE 4.676 mm，原邻域内为 4.696 mm，分母不同。新片段留出严格支持 68465 点，粒子簇留出严格支持 65578 点。全网格原始插值仅作诊断。

## 南科大 11 月 23 日有标记波场

从原图重新提取 R56、R88 的训练、波浪、静水网格及掩膜对照。沿用冻结的视觉模型，未重训 DINO。由于签名覆盖与 For Liu 共用的适配器文件，用 `8349c7f` 的编码代码在隔离进程做复算和输入校验，新诊断单独运行。[签名与逐网格最大差异](replay_check.json)中，两者波浪网格与归档最大差分别为 0.000029、0.000014 mm。

[实际复算](grid_diagnostics.json)取 26.0–36.2 s 的 256 帧、140 个节点，范围 0.36 m × 0.52 m。静水对照为 0.4–3.76 s 的 43 帧。波浪误差使用同一 12 个已知测试粒子簇、1391 个同期双目相对高程，不是独立浪高仪精度。网格视野内有标记物，不能将其称为纯水面外观预测。

| 处理 | 静水均值 mm | 静水 RMS mm | 波浪 RMSE mm | 全窗二维表观相速 m/s |
|---|---:|---:|---:|---:|
| R56 | −13.615 | 15.040 | 9.597 | 2.129 |
| R88 | +0.041 | 1.784 | 10.163 | 1.799 |
| R56 加 R88 低频差 | +0.041 | 2.009 | 9.337 | 2.129 |

融合对每段记录单独计算 R56 加上 R88 与 R56 之差的 1 s 标准差高斯平滑。离线对称滤波使用前后时刻，不用于因果预测。方案是在检查过该记录后选出的探索性对照。配对簇重采样的 RMSE 降幅约 0.260 mm，95% 区间 [0.064, 0.466] mm，仍需新采集验证。只用静水前段常量修正后段，偏置降至 +0.170 mm，但将这一常量直接用于波浪会令 R56 误差升至 17.017 mm，未采用。

- 无流单一线性自由重力波满足 ω² = gk tanh(kh)。全窗主频 1.37024 Hz 对应深水上限 1.13944 m/s。在同一网格、时刻和传播轴上输入理想单向行波，恢复值与输入相差小于 0.000001 m/s。真实视觉结果均显著偏高。主频仅解释 R56、R88 约 36%、39% 的时间方差，不能从表观斜率直接反演。
- 两半窗的 R56 表观相速为 1.385、3.527 m/s，R88 为 1.323、2.148 m/s。直接对双目点做单行波描述拟合得到 1.111、2.303 m/s，前后 9、7 个簇仅共享 4 簇。仅取共同簇结果变为 1.019、1.167 m/s。后半窗逐簇删除为 1.160–2.787 m/s。采样组成影响大，无法唯一归因于反射、非平稳或视觉误差。暂不报告真实相速、水深或反射率。
- 多频实验按频率逐项求解线性色散关系，在训练窗方向上做正向或双向拟合。匹配频带、方向、岭系数和时间栅格的常速对照取训练窗频率对应的深水相速。深水是敏感性假设。R56 的常速双向与色散双向 RMSE 分别为 10.464、10.323 mm，R88 分别为 10.708、10.531 mm。两边差值的簇重采样区间均跨零，且各自均比直接使用原始视觉网格差。约束后的模态相对色散残差约 2.2×10⁻¹⁶，由构造保证，不能当作实景验证。
- [实验波场](../../real_run/repair_20261214/final/sustech/mode_predictions.npz)保存 `grid_xy_m`、`grid_t_s`、`frequencies_hz`、`airy_vectors_rad_m` 和各方案 `*_grid_mm`、`*_airy_both_grid_mm`。前者是未施加色散的网格，后者是去直流的条件投影。时间零点为第一个网格时刻。新建模式先检查原始空间矩阵的秩，再做正则化。另有已知有限水深、深水和双频反向传播的合成测试。

## For Liu 与工程校验

生产缓存现在绑定配对方法、配置、检测及元数据、标定、轨迹和算法源文件。消融配置无法作为生产命中。For Liu 外层训练与测试身份、内层分折训练与验证身份交叉核对。既有 12 档未发现实际已知身份泄漏。对不同采集块中无法追踪的同一物理身份仍不能作保证。

从 B1 原图重跑 3 个种子 × 4 档 × 5 个核心方法，核对 413 个输入和新旧各 60 个折。先抽取相同身份池，再在实际采样后排除少于 2 个观测的训练和测试轨迹，防止单观测去均值后目标恒为零。原测试在三个种子共 5495 个事件中含 8 个单点，配对剩 5487 个事件，跨种子存在重复。两边统一在归档训练池法向上评分。[核验](forliu_paired_audit.json) · [逐种子](forliu_paired_by_seed.csv) · [汇总](forliu_paired_summary.csv) · [去均值敏感性](forliu_centering_sensitivity.csv)

| 训练组占比 | 5% | 10% | 25% | 100% |
|---|---:|---:|---:|---:|
| 几何锚点与 DINO 融合原 RMSE mm | 23.093 | 21.360 | 18.097 | 14.757 |
| 修复后同点 RMSE mm | 23.038 | 21.430 | 18.031 | 14.738 |

25% 档中，2–3 次观测的 752 个事件上几何与融合为 34.990、25.989 mm。至少 4 次观测的 4735 个事件上为 15.460、16.394 mm，排名反转。短轨迹去均值敏感性仍在。这里没有重新跑其他消融和错时对照，未假设未知帧率或推断该数据的相速。

## 核验和复现

在仓库根目录用 PowerShell 运行。首组命令验证现有结果。最后一条需要本地实验目录，核对 20 个二进制产物的 SHA-256，并从留出点、模型及视觉网格复算分数。For Liu 另读旧实验的 B1 预测和实际采集，核验 413 个输入及 36 个配对文件。工程门禁还检查 139 个定稿文件、旧参考算法物理金标准以及新算法在原轨迹上的结果。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$py = '.venv_fs/Scripts/python.exe'
$vd = 'wave_modeling/validation/20261214'
& $py -B scripts/guard.py --golden
& $py -B wave_modeling/validation/20261212/verify.py
& $py -B "$vd/verify.py"
& $py -B "$vd/verify.py" --artifacts wave_modeling/real_run/repair_20261214
```

以下命令将新结果写到独立目录。上交大需要原检测文件、二维跳切轨迹和标定。前后相速复核中的旧算法仅用于匹配原定稿。复现旧短窗表时给 `eval_short_windows.py` 传 `--source-dir` 指向 `8349c7f` 的 `wave_modeling` 源码目录，输入用 `$old`。运行稀疏对照时，旧、新算法的原轨迹表都用 `--sparse`。

```powershell
$out = "wave_modeling/real_run/recheck_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path "$out/stereo" -ErrorAction Stop
$left = 'data/trajectories/trajectories_2d_left_v3nf_jumpcut.pkl'
$right = 'data/trajectories/trajectories_2d_right_v3nf_jumpcut.pkl'
$old = "$out/stereo/baseline.pkl"
$new = "$out/stereo/trajectories_3d_v3nf_hung_dino.pkl"
& $py -B particle_processing/rematch_dino_v2.py $left $right $old --hung-only
& $py -B particle_processing/rematch_dino_v2.py $left $right $new --hung-only --stereo-continuity --left-detections=data/detections/detections_left_v3.pkl --right-detections=data/detections/detections_right_v3.pkl
& $py -B particle_processing/audit_stereo_selection.py $old $new --output "$out/selection.json"
& $py -B particle_processing/audit_stereo_selection.py $old $new --sensitivity --output "$out/gates.json"
& $py -B -m wave_modeling.physics_checks --before $old --after $new --output-dir "$out/physics"
& $py -B -m wave_modeling.eval_orbit_holdout $old $new --output "$out/orbits.json"
& $py -B wave_modeling/eval_tracks.py $new cleaned
& $py -B wave_modeling/eval_short_windows.py $old --sparse --output "$out/estimator.json"
& $py -B wave_modeling/eval_short_windows.py $new --output "$out/filtered.json"
& $py -B wave_modeling/eval_phase_resolution.py --output "$out/resolution.json"
& $py -B wave_modeling/eval_c_block_bootstrap.py $new --output "$out/bootstrap.png"
& $py -B wave_modeling/eval_time_deletion.py $new --output "$out/time_deletion.json"
& $py -B particle_processing/thin_tracks_density_sweep.py --p 0.1 --seeds 1 2 3 4 5 --mode segments --stereo-continuity --output-dir "$out/stereo/segments"
& $py -B particle_processing/thin_tracks_density_sweep.py --p 0.01 --seeds 1 2 3 4 5 --mode matched-particles --reference-3d $old --stereo-continuity --output-dir "$out/stereo/matched"
& $py -B particle_processing/thin_density_sweep.py --p 0.5 --seeds 1 --stereo-continuity --output-dir "$out/stereo/visibility"
```

PINN 固定标签对照使用 12 月 12 日的粒子簇检查点，严格检查训练配置、坐标基底和测试标签。独立重训的直接误差和严格支持误差可用 `wave_modeling.eval_pinn_holdout.evaluate` 核查。

```powershell
$ref = 'wave_modeling/real_run/round2_20261212'
$ck = "$ref/cluster_median/pinn_real.pt"
& $py -B -m wave_modeling.compare_filtered_pinn --before $old --after $new --checkpoint $ck --output-dir "$out/frozen"
& $py -B -m wave_modeling.compare_filtered_pinn --before $old --after $new --checkpoint $ck --refit-direction --output-dir "$out/refit"
foreach ($mode in @('segment','cluster')) {
    $d = "$out/after_$mode"
    & $py -B wave_modeling/run_real_pinn.py $new --split-mode $mode --output-dir $d
    & $py -B wave_modeling/final_visualize.py $new --checkpoint "$d/pinn_real.pt" --output-dir $d
}
```

南科大需要本地 Git 对象、DINO 权重、原片和旧签名模型。下面第一条命令在隔离的临时源码目录重跑冻结编码器，随后校验新旧输入和网格。若只重算诊断，可以追加 `--verify-existing wave_modeling/real_run/repair_20261214/visual` 并换一个空输出路径。For Liu 需要原始 B1 采集和旧配对记录。

```powershell
& $py -B "$vd/replay_visual.py" --output-dir "$out/sustech"
& $py -B -m wave_modeling.visual_wave.rerun_forliu_paired --output-dir "$out/forliu/paired"
& $py -B -m wave_modeling.visual_wave.compare_forliu_paired --reference-dir "$ref/forliu/full" --paired-dir "$out/forliu/paired" --output-dir "$out/forliu/comparison"
& $py -B "$vd/plot.py" --output "$out/published_comparison.png"
```

`plot.py` 使用本目录已发布的表绘图。新复跑结果受 GPU 浮点计算、文件换行和序列化影响，比较物理指标前需核实输入和划分，勿用新结果覆盖历史档案。
