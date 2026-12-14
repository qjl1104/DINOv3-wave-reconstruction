# 七项复核修复与真实数据复跑

2026 年 12 月 14 日。这里的“修复前”指[首轮修复](../README.md)完成时的工作区，包含尚未提交的代码。早期的 `8349c7f` 仅用于还原更早的测速和冻结视觉编码器。新运行写入 [followup_20261214](../../../real_run/followup_20261214/)，旧运行保留在 [repair_20261214](../../../real_run/repair_20261214/)。[机器可读对照](summary.json)和[逐项核验脚本](../verify.py)与本文同用一套单位。

**结论**　上交大规则波的同期重建可复现，时间外推仍差于均值基线。南科大 11 月 19 日两组有标记双目数据可做相对高程重建和传播拟合，11 月 23 日视觉结果只作诊断。未采用经验系数强制匹配理论。

## 七项改动

| 项目 | 修复前能复现的问题 | 修复后验证 |
|---|---|---|
| [二维缓存](../../../../run_full_pipeline.py) | 改跳切门限后，文件时间较新就可被复用 | 六个有输出的阶段逐一检查双侧输入、参数、代码及所有输出摘要。检测及跟踪另查原图编号、顺序和内容。恢复文件时间或换成消融签名均不能通过。|
| [公共频率](../../../diag_hovmoller_xcorr.py) | 9 条 40 mm 有效信号叠加 10 条 1 mm 干扰，1975.00 误报成 2107.05 mm/s | 每段先在自身频率检查幅值、拟合度和轨道，再用能实际配对的片段迭代定频。9 个测点、36 对、1975.00 mm/s 均保持，集合不稳定时拒报。|
| [双目空间几何](../../../fit_sustech_wave_field.py) | 行波期共线时误报 2161.15 mm/s，空窗口引发 IndexError | 按稳态窗分别去掉位置均值，汇总检查两个方向。逐独立组删除再查一次。秩不足、条件数过大或样本不足返回原因，相速为空，不启动 PINN。|
| [视觉色散诊断](../../../dispersive.py) | 无噪声 1.5 Hz 深水波被取整到 1.501465 Hz，误判超限 | FFT 只定位候选峰，再连续拟合公共频率、各节点相位和常值。相速与上限之比从 1.001957 恢复到 1.000000。|
| [验证脚本](../verify.py) | 把 PINN 或 For Liu 汇总误差改为 0 可以通过 | 离线检查各分层和种子间的一致性。带原始产物时重算预测、误差、置信区间和身份。5 个独立改单元格负例都能拦住。|
| [时间外推](../../../run_real_pinn_honest.py) | 无训练期零位的点按测试段中位数归零后一起评分 | 同一模型对全部测试点只预测一次。历史零位、事后相对、混合单元分别评分并保存逐点数据。视觉结果也绑定目标口径。|
| [重采样中位数](../../../eval_c_block_bootstrap.py) | 偶数次抽样在中间平分时只取较小值 | 按两个中间秩求均值。全量 400 次与显式展开抽样逐次相同。旧值有 146 次不同，最大改变量 0.00820 mm/s。|

## 上交大

从左右各 1,000 张原始图像重新检测、跟踪、跳切、配对、三角化、筛选、测速、训练和导出。8 个检测和二维文件与原生产文件的 SHA-256 一致。三维轨迹、参考粒子 ID、逐点筛选记录与首轮独立实验一致。默认目录仍保留筛选前的 936 段，新的 [轨迹与边车](../../../real_run/followup_20261214/pipeline/data/trajectories/) 和 [权重及波场](../../../real_run/followup_20261214/pipeline/) 必须一起使用。

| 指标 | 早期基线 | 首轮修复 | 本次原图复跑 |
|---|---:|---:|---:|
| 至少 30 次观测的轨迹 / 点数 | 936 / 375148 | 876 / 370502 | 876 / 370502 |
| 连续帧位移 >15 mm | 1742 | 0 | 0 / 360760 |
| 欧拉相速 mm/s | 1995.67 | 1995.31 | 1995.31 |
| 相位残差 RMS ms | 14.925 | 6.702 | 6.702 |
| 0–109 帧 mm/s | 2307.16 | 1993.00 | 1993.00 |
| 300–409 帧 mm/s | 2325.33 | 1997.57 | 1997.57 |
| 600–709 帧 mm/s | 2307.10 | 1994.30 | 1994.30 |

- [原图生产日志](../../../real_run/followup_20261214/pipeline.log)与[同目录第二次运行](../../../real_run/followup_20261214/pipeline_cached.log)显示六个签名阶段复用，测速和平面波评估每次执行。[实际跳切消融](../../../real_run/followup_20261214/cache_ablation.json)中默认 5.0 / 2.5 得到左 2886、右 4874 段，更改为 4.0 / 1.8 后为 2971、5332 段。消融文件只写在临时目录。
- [物理复算](../../../real_run/followup_20261214/physics/sjtu_physics.json)得到欧拉频率 0.789413 Hz，浪高仪参考频率为 0.78994 Hz，仅比较统计量。以本次频率和振幅计算的三阶 Stokes 参考相速为 1998.37 mm/s，实测低 0.15%。参考值略高于下方条件区间的上端，区间未包含标定系统误差。漂移为 15.82 mm/s，仍比按 40 mm 名义振幅估算的 19.73 mm/s 低约 20%，原因未定。
- 对 376 条长轨迹拟合，沿传播方向和竖向振幅中位数为 40.79、40.68 mm，相位差绝对值为 89.19°。欧拉二次谐波为 2.059 mm，保留粒子一阶运动再转换到欧拉坐标的对照已达 2.057 mm，因此不能单凭二次谐波证明测得了独立的非线性效应。跳变减少受筛选直接约束，不能用来证明每个保留点的绝对精度。
- [7 个真实短窗](../../../real_run/followup_20261214/short.json)得到 1993.00–1997.57 mm/s。42 组合成测试中 41 组正确恢复，1 组不可辨识而拒报。两版轨迹各 7 个窗口加全量共 16 次，对实际配对片段再独立估频均无变化。
- 粒子簇条件重采样 400/400 有效，95% 区间 [1993.48, 1997.68] mm/s。按簇抽稀 1/5 可辨识，双侧片段抽稀 5/5 可辨识，其中 2/5 可报区间。片段种子 3 的区间上端由 2014.44 调整至 2014.57 mm/s。[逐次中位数对照](../../../real_run/followup_20261214/median_check.json)。区间未计标定和物理模型系统误差。
- [同期片段留出](../../../real_run/followup_20261214/pipeline_holdout.json)重训 2500 轮，69209 点 RMSE 4.351 mm，训练测试仍有 17 个共享参考簇。严格支持的网格内插为 68465 点、4.383 mm。模型相速为 1992.61 mm/s，30000 点相对方程残差为 0.493%。[固定 72488 个粒子簇留出点](../paired.json)上复核筛选前后为 4.4462 → 4.4401 mm，差值 95% 条件区间 [−0.0313, +0.0174] mm，不能据此认定精度提升。

### 外推与视觉对照

前 80% 的帧用于训练，后 20% 用于测试。测试目标以轨迹训练期中位数为零位。无历史零位的轨迹按测试期自身中位数归零，仅作事后相对高度诊断。两类记录进入同一去重单元时整格单列，两次实测这种单元均为 0。

| 轨迹 | 旧混合口径，点数 / RMSE mm | 仅历史零位，点数 / RMSE mm / R² | 事后相对，点数 / RMSE mm |
|---|---:|---:|---:|
| [原始](../../../real_run/followup_20261214/temporal/before.json) | 78490 / 41.94 | 70843 / 41.54 / −1.067 | 7647 / 45.49 |
| [筛后](../../../real_run/followup_20261214/temporal/after.json) | 77512 / 42.07 | 70380 / 41.71 / −1.098 | 7132 / 45.46 |

同一行用同一模型的一次预测分组，跨行的训练点和测试点均有变化。各自训练 2500 轮，复用历史固定波速诊断设置，波速和传播方向只用训练期估计。R² 按 1 − 残差平方和 / 离均差平方和计算。筛后 157 段的 7134 个原始观测经去重成为 7132 个事后相对点。严格口径不包含这些测试零位，模型的时间外推仍差于均值基线。轨迹重建和选段已经发生在前端，结论只针对给定轨迹及查询位置的时间留出。

[视觉对照](../../../real_run/followup_20261214/sjtu_visual/)使用右图。去掉跨越时间切分的图像三元组，按间隔取帧并限制投影位置后，两种方法共享 33674 个测试点。前一时刻和后一时刻各间隔 4 帧。PINN 在这些点上只输入查询坐标和时间，图像模型能看到测试时段的图像。新缓存和汇总绑定 `temporal_target`、轨迹、标定、测试点顺序和数量，旧混合口径绘图须显式加 `--legacy-temporal-targets`。默认读取新结果请同时传 `--sjtu-pkl` 和 `--out-dir`。

在[同一组查询点](../../../real_run/followup_20261214/sjtu_visual/benchmark_summary.csv)上，固定波速 PINN 外推的 RMSE 为 42.12 mm。三帧 DINO 岭回归读取对齐图像时为 5.65 mm，打乱图像时刻后为 38.95 mm，只输入三帧掩膜的对照为 10.94 mm。图中的[三帧 ResMLP](../../../real_run/followup_20261214/sjtu_visual/decoder_ablation.csv)为 4.81 mm。图像对时间对齐敏感，读图重建的分数不能用于评价未来预测能力。首次补跑时显存接近上限，在解码器之间释放闲置显存后，沿用相同训练参数[完整重跑](../../../real_run/followup_20261214/sjtu_visual_verified.log)。

![上交大后 20% 时间窗内读图重建与 PINN 外推对照](../../../real_run/followup_20261214/sjtu_visual/fig3_sjtu_temporal_extrap.png)

图中第 880 帧含 349 个双目目标点。彩色连续面来自模型，只在有双目目标的位置计算误差。下方曲线表示中心半径 160 mm 内的逐帧中位数，每帧至少需要 3 个标记点。

[几何对照](../../../real_run/followup_20261214/sjtu_visual/geometric_leak_audit.csv)中，仅用查询坐标和掩膜质心偏移就能在上述上交大测试点取得 R² 0.723。南科大 14–20 s 训练的相同对照在 1391 个测试点取得 R² 0.879。两组测试点与掩膜相距至少 1 个图像块的比例均为 0。视觉实验有明确的标记几何信息，不能用于证明无标记水面的重建精度。

## 南科大

### 11 月 19 日双目

同一批 `reliable_points.csv` 分别用本次改动前后源码重训 1200 轮。两侧共用任一跟踪 ID 的片段归入同一组，先按组划分。相速由训练期稳态测点估计，再固定传给 PINN。旧新两次的每个工况留出预测 CSV 字节一致。

| 标记 | 稳态有效窗 / 参与组 | 几何条件数 / 删组最差 | 频率 Hz | 拟合相速 mm/s | 留出点 | 谐波 / PINN 全时段 RMSE mm |
|---|---:|---:|---:|---:|---:|---:|
| [20 mm](../../../real_run/followup_20261214/geometry/sustech_1119_20/field_results.json) | 12 / 13 | 1.51 / 1.99 | 1.49924 | 1057.43 | 6093 | 0.604 / 0.619 |
| [10 mm](../../../real_run/followup_20261214/geometry/sustech_1119_10/field_results.json) | 5 / 6 | 1.63 / 3.65 | 1.49744 | 1044.91 | 3197 | 0.644 / 0.589 |

至少两个可用稳态窗，每窗至少 3 个独立组，主拟合至少 5 个参与组。将各窗去中心并按组数归一化后堆叠，设计矩阵及各次删组结果均须秩 2。条件数上限取 30，是保守工程筛查，未校准为统计置信阈值。另保留相干性、波向及相速稳定性检查。数据允许用来研究分组留出、支持域及不同直径下的重建表现。两组留出难度不同，不能由表中误差排出标记优劣，也缺少独立相速真值。

### 11 月 23 日的两个问题分开判断

- [size10 双目点](../../../real_run/followup_20261214/geometry/sustech_1123/field_results.json)在 11 月 19 日专用双目程序中有 10 个候选窗，每窗最多 1 个合格独立组。程序返回 `insufficient_windows`，不训练、不输出相速。没有放宽门槛。
- [冻结视觉编码器重放](../../../real_run/followup_20261214/visual/replay_check.json)使用实际原图，校验模型、标定、帧号和身份。26–36.2 s 取 256 个时刻、140 个网格节点，1391 个测试相对高程来自 12 个已知测试簇，与 53 个已知训练簇无交集。另对[原网格直接复算](../../../real_run/followup_20261214/same_grid/grid_diagnostics.json)，与[重提网格](../../../real_run/followup_20261214/visual/grid_diagnostics.json)的下列数值一致。

| 方法 | 旧频率 → 新频率 Hz | 表观相速变化 m/s | 新相速 / 对应线性深水上限 | 静水均值 mm | 标记点 RMSE mm |
|---|---:|---:|---:|---:|---:|
| R56 | 1.37024 → 1.36980 | 2.1288 → 2.1249 | 1.8642 | −13.61 | 9.60 |
| R88 | 1.37024 → 1.37115 | 1.7988 → 1.8043 | 1.5846 | +0.04 | 10.16 |

对照的是无流单一线性自由波模型。缩小静水偏差不足以证实相速正确。反射、非平稳、流场、有限孔径和视觉误差仍难区分。保留 `inversion_allowed=false`，这些视觉网格适合比较掩膜、漂移、时间错位及频散模型，暂不能用于反演水深或反射率。

在实际孔径上做 [46 组单频检查](../../../real_run/followup_20261214/carrier_controls.json)。用 Hann 窗的有效样本数对拟合改善施加类似 BIC 的惩罚，防止远离通带的旁瓣主导相位。这个判别仅作可辨识性筛查。[200 组白噪声](../../../real_run/followup_20261214/noise_check.json)中，1 组公共噪声被识别出频率，空间梯度接近零，全部 200 组均未输出相速。该结果仅限本次模拟，不能视作任意噪声分布下的误报率保证。

## 校验和复现

[验证入口](../verify.py)单独运行时只检查便携表格的内部关系。使用 `--artifacts` 时核验 20 个二进制文件、3 组同期留出和 2 个固定测试集模型、南科大原始标签与网格、For Liu 413 个输入及 36 个配对文件。For Liu 按 12 个设置重新生成逐种子、汇总和去均值敏感性表，各档分数按种子等权。该步骤重用旧预测。新表的验证再加 `--followup`，用新产物检查签名、外推、视觉行身份和评分。旧视觉表只用归档 FFT 复算，当前方法使用连续频率。

[完整门禁](../../../real_run/followup_20261214/guard_final.log)通过 128 项单测、139 个只读文件的全量 SHA-256、论文金标准和 12 月 12 日的验证。[12 月 14 日产物核验](../../../real_run/followup_20261214/verify_final.log)另查本轮重跑。[临时副本负例](../../../real_run/followup_20261214/negative_checks.json)表明，即使同步改动所有分层或种子及总表以维持算术一致性，从预测重算仍能识别错误。[数据保全](../../../real_run/followup_20261214/preservation.json)覆盖实验开始时检测、轨迹和已有实验目录的 1316 个文件，原件、备份均与记录的 SHA-256 一致。

在仓库根目录运行 PowerShell。下面核验本机现有结果，命令不会修改已发布表格。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$py = '.venv_fs/Scripts/python.exe'
$vd = 'wave_modeling/validation/20261214'
$base = 'wave_modeling/real_run/repair_20261214'
$out = 'wave_modeling/real_run/followup_20261214'
& $py -B scripts/guard.py --golden
& $py -B wave_modeling/validation/20261212/verify.py
& $py -B "$vd/verify.py"
& $py -B "$vd/verify.py" --artifacts $base --followup $out
```

从原片重新计算时另选新的实验目录。以下命令需本机图像、标定、模型、Git 中的编码器源码及首轮对照目录。旧文件不应覆盖。上交大输入图像和标定继续取自项目，输出指向新目录。已有标记为 `.sjtu-pipeline` 的运行目录可重用。未标记的非空目录不能作为独立生产输出。

```powershell
$out = 'wave_modeling/real_run/repeat_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$old = "$base/stereo/baseline.pkl"
$new = "$out/pipeline/data/trajectories/trajectories_3d_v3nf_hung_dino.pkl"
& $py -B run_full_pipeline.py --output-dir "$out/pipeline"
& $py -B run_full_pipeline.py --output-dir "$out/pipeline"
& $py -B wave_modeling/eval_short_windows.py $new --output "$out/short.json"
& $py -B wave_modeling/eval_short_windows.py $old --sparse --output "$out/base_short.json"
& $py -B -m wave_modeling.physics_checks --before $old --after $new --output-dir "$out/physics"
& $py -B wave_modeling/eval_c_block_bootstrap.py $new --output "$out/boot.png"
& $py -B wave_modeling/eval_time_deletion.py $new --output "$out/time_deletion.json"
& $py -B wave_modeling/eval_phase_resolution.py --output "$out/resolution.json"
& $py -B wave_modeling/run_real_pinn_honest.py $new --exp b --epochs 2500 --output "$out/temporal/after.json"
& $py -B wave_modeling/run_real_pinn_honest.py $old --exp b --epochs 2500 --output "$out/temporal/before.json"
& $py -B wave_modeling/fit_sustech_wave_field.py --points "D:/Research/data/SUSTech_20mm_reconstruction_20261119/reliable_points.csv" --output "$out/geometry/sustech_1119_20" --epochs 1200
& $py -B wave_modeling/fit_sustech_wave_field.py --points "D:/Research/data/SUSTech_10mm_reconstruction_20261119/reliable_points.csv" --output "$out/geometry/sustech_1119_10" --epochs 1200
& $py -B wave_modeling/fit_sustech_wave_field.py --points "D:/Research/data/SUSTech_usability_20261123/size10/reliable_points.csv" --output "$out/geometry/sustech_1123" --epochs 1200
& $py -B "$vd/replay_visual.py" --output-dir "$out/visual"
& $py -B "$vd/replay_visual.py" --verify-existing "$base/visual" --output-dir "$out/same_grid"
& $py -B -m wave_modeling.visual_wave.audit_geometric_leak --sjtu-pkl $new --out-dir "$out/sjtu_visual"
$env:PYTORCH_CUDA_ALLOC_CONF = 'garbage_collection_threshold:0.7'
& $py -B -m wave_modeling.visual_wave.run_benchmarks --datasets sjtu --sjtu-pkl $new --pinn-epochs 2500 --out-dir "$out/sjtu_visual"
& $py -B -m wave_modeling.visual_wave.render_dense_fields --figures 3 --sjtu-pkl $new --out-dir "$out/sjtu_visual"
```
