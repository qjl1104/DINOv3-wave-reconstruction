# AGENTS.md — 波浪三维重建项目

> 给接手者的速览。详细技术论证见 `README.md`（含全部判决记录与数字）。

## 当前生产配方（2026-12-14，双目筛选与测速修订）

追加修复和复跑见 [followup/README.md](wave_modeling/validation/20261214/followup/README.md)。两侧各 1,000 张原图重建的整套产物在 `wave_modeling/real_run/followup_20261214/pipeline/`，对应的三维轨迹在其 `data/trajectories/`。默认生产目录仍是旧数据。波速只用最终相位对的参与片段定频，重采样漂移取两个中间秩的均值。时间外推主分数只含训练期有零位的测试点，旧视觉缓存重绘显式用 `--legacy-temporal-targets`。南科大双目拟合要求窗内中心化后的二维几何及逐组删除后均可辨识。11 月 23 日的视觉网格保留表观相速诊断，不能用于物理反演。

12 月 14 日的[修复对照和复现命令](wave_modeling/validation/20261214/README.md)使用独立目录 `wave_modeling/real_run/repair_20261214/`。当前生产入口在三角化后启用上交大 50 Hz 的 `--stereo-continuity`，保留观测索引，匹配配置、代码和输入均参与缓存校验。单独运行匹配和抽稀脚本须显式传入该选项。短窗测速在实际观测时刻拟合，慢度筛查用 99% 参考半径，粒子簇重采样仍报 95% 条件区间。新相速 1995.31 mm/s，≥30 次观测的 876 段共 370502 点。下文的 936 段及稀疏通过率属于历史基线。新旧留出点不同，PINN 精度对比看固定的 72488 点。南科大只报表观相速，含色散的双向谱模型用于方法对照。For Liu 先按组取样，随后排除单观测轨迹。

12 月 12 日的复测输出在 `wave_modeling/real_run/recheck_20261212/`，旧生产目录和定稿快照保持原样。运行生产入口会重新检查图像编号、算法版本、训练配置和新滤波版本，可能从检测开始重算。新实验用独立目录，命令见 README。南科大跟踪和重建须对应同一采集及标定，旧无签名轨迹的显式兼容开关为 `--allow-legacy-tracks`。

第二轮复核的可提交结果见 [validation/20261212](wave_modeling/validation/20261212/README.md)，原始产物在 `wave_modeling/real_run/round2_20261212/`。生产 PINN 仍按片段留出、逐段去中位数。粒子簇独立划分和训练短段的谐波改正分别用 `--split-mode cluster` 和 `--debias-mode harmonic`。四组都按同一逐段去中位数规则评分。相速另需通过逐簇删除后的慢度分辨率检验。

视觉实验按已知粒子簇分折，For Liu 的跨块未知身份单独说明。R56/R88 的 10.8 px 余量不能证明完全遮挡。区分单点、按查询坐标固定的模板、依赖目标轨迹的事后筛查和有标记全网格融合。逐预测记录实际膨胀亮域相交、未知和支持范围，历史特征只能用于诊断。相速须通过加权秩、条件数、近距对与展开检查。重采样有效率低于 95% 或有效数不足 100 时不报区间。

`run_full_pipeline.py --output-dir <独立目录>` 一键驱动。各缓存阶段核对双侧输入、参数、代码和输出的 `*.pipeline.json`，缺签重算。测速和基线每次执行，`--force` 全量重建。

```
v3 检测(02c_detection_v3_localmax.py: 白顶帽 + 圆形局部极大值 r=6 + skimage强度分水岭, 零形状先验)
→ 物理外观跟踪(03b_tracker_appearance.py: 5px紧门 + 轨道曲率自适应重捕 + 距离/NCC联合代价, --no-foam)
→ 物理跳切清洗(5px单帧/2.5px·gap+2) → 零先验自动视差平面+自适应波幅容差+极线漂移校正dy0(t)+匈牙利一对一匹配(--hung-only, 不依赖DINO)
→ 欧拉/拉格朗日互谱裁判(eval_tracks.py) + 平面波基线(eval_planewave_baseline.py)
→ PINN自主反演(run_real_pinn.py: 默认 learn_c=True) → final_visualize.py
```

**12 月 9 日复核快照**位于 `wave_modeling/real_run/review_20261209/`，下列指标来自其中配对的轨迹、粒子 ID、模型和波场。生产入口统一使用 `data/trajectories/trajectories_3d_v3nf_hung_dino.pkl` 和 `wave_modeling/real_run/`（已重跑对齐至 12-09 最新代码：936 合格段、PINN 留出 RMSE 4.68 mm，并写入完整 SHA-256 指纹；更新前的 `7b30b86` 937 段/4.61 mm 旧产物已只读备份于 `wave_modeling/real_run/_before_pipeline_update/`）。

- 3D **936 段（≥30 次观测）/ 375148 点**，属于 880 个参考粒子簇。所有长度合计 1007 段、376971 点。其中 419 段实际观测 ≥100 次，427 段补帧后跨度 ≥100 帧。轨迹间偏移 std **12.1 mm**（旧 20.8 mm，−42%），单帧 >15 mm 跳变 **0.48%**（旧 1.10%，部分受 5px 跳切门直接约束，不作独立外部旁证）。主峰率 **100%**（零填充消除粗 bin 量化盲区，属指标修正）。
- **无场景专属常数的自动视差平面与自适应容差**（`rematch_rectified.py`）：默认 `DISP_PLANE=None, DISP_PLANE_AUTO=True, DISP_PLANE_TOL=None`，移除硬编码 SJTU 视差常数（仅保留通用宽物理界：正视差 `(50, 1800)`、深度 `(2.5, 10) m`、斜率 `|a|≤0.7, |b|≤1.5`）；从有波浪左右 2D 轨迹经极线 `dy` 同带条件采样 RANSAC（按二分图最大匹配数计算 `±3 px` 独立内点）+ 两轮 `±5 px` 精修自动锁定平均液面（实测 `d=-8.620e-3·x+0.3592·y+327.4`，611 个独立内点，精修 996 对，残差中位 `0.56 px`），再由内点逐帧扣平面后的波浪视差振幅自洽给出全局 $\mathrm{TOL}=\max(5.0, \mathrm{P}_{90}(a_\perp)+3\,\mathrm{MAD}_{\mathrm{plane}})$（全量自动 `11.6 px`，物理上对应法向距 `h≈3.25 m`、斜视 `55.7°` 下的 `40 mm` 波幅；注：远场 `d≈350 px` 处局部波幅仅 `~4–5 px`，后续可改进为按 `d_pred` 比例缩放）。
- **参考系与频率验证**。沿传播向漂移 **U = 15.8 mm/s**，Stokes 估计为 19.7 mm/s。由拉格朗日频率 **0.7833 Hz** 换算，Hilbert 与 Doppler 的欧拉频率估计分别为 **0.7898、0.7896 Hz**，两者满足同一关系 `c_E = c_L + U`。以训练段互谱的波数、方向和频率初始化，对同批轨迹做全局平面波拟合得 **0.7895 Hz**。外部浪高仪主频为 **0.78994 Hz**，可对照频率统计量。
- **互谱欧拉相速**为 1995.67 mm/s，λ 为 2526.7 mm，相位残差 RMS 为 14.9 ms。936 段归入 880 个粒子簇，在本记录及相位展开条件下的联合 95% CI 为 **[1993, 1998] mm/s**。同步删去全部粒子的连续 127 帧，8 窗重算范围为 **1989.9–1996.0 mm/s**。按轨迹中位时刻分箱的旧结果 [1990, 2005] mm/s 仅反映权重变化。标定尺度不确定度约 ±8 mm/s 另计。
- **重建**使用逐片段去中位数的同期留出测试，806 段训练、201 段 72769 点测试。2500 epoch 的 PINN 从 1500 mm/s 得到 c = **1993.4 mm/s**，RMSE **4.683 mm**，R² **0.97359**。测试集的 181 段与训练无共享参考粒子簇，该子集 RMSE 为 4.373 mm。上述误差不含逐段常值偏移。线性无色散 PDE 拟合的 c 与互谱同源；深水工况不能用浅水公式反演水深。
- **方法对照**使用固定的评分平面、201 个留出片段和同一组 72,769 个相对高程标签。全量 2000 epoch 的 PINN、7 参数自由双谐波平面波、同构无 PDE 的 MLP、同帧 Delaunay 的 RMSE 分别为 4.69、4.99、5.18、6.79 mm。双谐波的二次振幅和相位均自由拟合，三阶 Stokes 色散另作理论参照。各档只用实际入选的训练段拟合模型坐标和传播方向。50 段 / 20 段训练的三种子平均 RMSE 分别为双谐波 5.01 / 5.08 mm，PINN 5.23 / 7.54 mm，MLP 15.71 / 22.37 mm，Delaunay 21.29 / 27.07 mm。逐种子结果见 `wave_modeling/real_run/review_20261209/fixed_score/recon_baselines_summary.csv`。
- **DINOv3 底坑修复与探针结论**：已统一补齐 ImageNet 归一化、除零兜底、负 W 保留符号与 PCA 去倾角、`evaluate.py` `GT_HEIGHT=80`；10 帧 3,740 对实测探针显示归一化使全图 AUC `0.836→0.882`、同极线 AUC `0.684→0.721`，但同极线 ±5px 单帧 Top-1 仍仅 `43.2%`，定量坐实同质小圆片单帧语义区分天花板。
- 12 月 9 日快照的波场中心最小二乘振幅 **39.2 mm**（理论 40）、欧拉主频 0.7896 Hz、波成分 rms 27.8 mm。新版片段留出导出为 39.7 mm、0.7896 Hz，同帧训练支持且排除滤波边界的波成分标准差为 28.1 mm。显示时用 `coverage_train_t` 和 `eta_wave_valid_t`。旧 `coverage` 是含留出点的跨时刻并集，仅供历史对照。
- 旧基线备份：`data/trajectories/_baseline_fixed_plane/`、`wave_modeling/real_run/_baseline_fixed_plane/`（以及更早 `_baseline_v3/`、`_baseline_v1/`）。
- 02c 8 月高清实验已剥离至 `particle_processing/02c_detection_v3_hires_exp.py`，生产 02c 严格维持原尺度零形状先验。

## 交互调试台

`.venv_fs/Scripts/python.exe -m streamlit run inspect_app.py` → localhost:8501。
9 页签逐工序检视；检测页 v1/v2/v3 切换+水沫标记视图；②④⑤有帧播放（全分辨率）。
预渲染 mp4 可得真 50fps。

## 稀疏实验口径

- SJTU 双侧独立片段抽稀，各侧以 10% 概率保留跳切后片段，联合概率为 1%。5 个种子均得到相速（1994、1981、1982、1979、1992 mm/s）。
- 共享参考粒子簇实验只对已与 3D 参考簇关联的片段抽样。左侧为 1046/2886（36.2%），右侧为 1120/4874（23.0%）；其余单边片段在抽样前剔除。这项结果的适用范围是已匹配参考池。
- SJTU 共享粒子簇抽稀，以全部 1007 段连接的 937 个参考 ID 簇为分母，每簇以 1% 概率入选并在左右两侧共同保留。5 个种子分别保留 9、7、10、9、14 簇，仅后 3 个得到相速（1999、2007、1981 mm/s）。带输入和产物指纹的五种子复跑记录分别在 `review_20261209/density_verified/segments/` 和 `review_20261209/density_verified/matched-particles/`。
- SUSTech 11/23 的实际图像占比由 `eval_marker_coverage.py` 在双侧固定水域 ROI 上计算。宽阈值（灰度 ≥46、局部对比度 ≥16）下仅 14/711 帧两侧均低于 1%。在这 14 帧上，归档三角插值覆盖中位数左 1.56%、右 1.29%；经左右一致性筛选的左图 SGBM 覆盖中位数为 10.05%，达到 95% 覆盖的帧数均为 0。亮像素可能包含反光。
- 逐帧 Bernoulli 抽稀模拟随机漏检。`7b30b86` 归档的 p=0.5 档产出 551 段、约 4.79 万点、c_E = 1995 mm/s，p=0.25 档匹配归零。

## 关键认知（勿重蹈覆辙）

- **形状先验物理不成立**：标识物圆片成像为椭圆（轴比中位 0.68），圆度/凸度/
  惯性比过滤误伤大量真标识物（v1 召回仅 ~31%）。亮度判据也被推翻（水沫与
  暗标识物分布重叠）。可用判据：连通域面积（≥1500px²=水沫团，精度100%）、
  带内外观分类（n_peaks+边缘梯度，LOO 90.5%）。
- **纯距离关联在高密度下无可行窗口**：关联门打在 EKF 预测位置上（误差~40px），
  而泡沫间距 ~15-29px。dt80 碎裂、dt40 右崩、dt20 雪崩——外观辅助重捕是正解。
- **轨迹间偏移是逐轨迹随机**（非空间场，偏差场假说已证伪），逐片段中位数
  debias 是正确处理。
- **天然水沫必须剔除**（用户明确要求）：变形、质心漂移，不是可靠拉格朗日标记。
  但注意 v3 检测 pkl 保留水沫点（仅打 big_comp 标记），剔除发生在跟踪 --no-foam。
- **坐标系**：canonical 轨迹/检测都在矫正系；DINO 描述子也必须在矫正图采样
  （已修复，旧版在原始图采样错位 10-24px）。
- **预处理右图被 CLAHE 毁掉**（纹理放大）；`data/preprocessed_92/` 形状过滤
  过净不可用；`data/lresult|rresult/` 是师兄处理的同场实验图但水沫未去、
  坐标系不一致——磁盘上不存在现成的去沫图像。
- 浪高仪数据：师兄论文只有统计值（`data/reference/yan2021_gauge/`，已数字化
  图4-10/4-11 曲线）；浪高仪当时在拍摄区域外且不同步，只能比位置无关统计量
  或互相关反演位置，**禁止相位级时程硬对比**。
- 全链路唯一裁判：`wave_modeling/eval_tracks.py`（η std/主峰率/互谱 c+CI），
  任何改动以其数字为准。

## 基线可信度审计（2026-08-04）

三项诊断（新脚本，未改 canonical）结论：

- **c 的诚实 CI ≈ ±10mm/s**（片段级 cluster bootstrap，95% CI [1997,2017]），
  原对级 bootstrap CI[2007,2008] 把有效样本量高估约 200 倍。理论值 1976 落在
  诚实 CI 之外 → +1.6% 是系统偏差（标定尺度/fps/f_meas/物理），非采样噪声。
  基线应表述为「c = 2008 ± 10 mm/s（统计），系统偏差另计」。
  脚本 `wave_modeling/eval_c_block_bootstrap.py`。
- **debias 平反**：短片段（L=20/30 帧）个体振幅被压 44%/23%，但 ≥63 帧片段
  贡献 91% 的点，聚合 η std 仅差 ≈0.8%；min_len 20→100 基线指标无实质变化，
  **不建议**为此提高 min_len；但逐片段振幅/相位分析（含 PINN 训练点筛选）
  应只用 ≥63 帧段。（注：正弦振幅 40mm 的理论标准差即 40/√2=28.3mm，实测
  η std 28.8–29.0mm 本身已与理论一致，旧笔误"29 vs 40 缺口"已纠正。）
  脚本 `wave_modeling/diag_debias_synthetic.py`。
- **PINN：泄漏≈0，但无时间外推能力**。方向先验改纯 train 估计 R² 不变
  （0.9642，四位有效数字相同），泄漏指控不成立；但前 80% 时段训练→后 20%
  预测 R²=-1.21（反相位崩溃）。**R²=0.964 度量的是同时段时空插值技能，
  论文中不得表述为预测/外推能力**。日志 `wave_modeling/real_run/pinn_honest.log`。
- **c 的 +1.6% 系统偏差已查明（2026-08-04，diag_c_bias_budget.py）**：
  纯口径伪影，非链路缺陷。分解：①理论值 1976 按名义 0.79Hz，而本窗口
  实测主频 0.7833Hz（多估计器一致；8192 栅格 argmax 把链路 f_meas 压到
  0.7812，抛物线插值精测 0.7833）贡献 +0.87%；②解缠绕候选周期用名义
  T_WAVE 而非 1/f_meas 贡献 -0.78%。自洽修正后 **c=1992mm/s vs 线性深水
  @实测f=1993，残余 -0.07%**。排除项：水深（方向相反且 7.5m 池即深水）、
  标定尺度（λ 双标定互差<0.4%）、fps（λ 不含时钟且与 0.783Hz 色散吻合）。
  物理实质：造波机本窗口实际产出 ≈0.783Hz。**已修复（2026-08-04）**：
  解缠绕候选周期改 1/f_meas（eval_tracks.py、diag_hovmoller_xcorr.py、
  eval_c_block_bootstrap.py），测频加抛物线插值
  （peak_freq_interp，diag_hovmoller_xcorr.py）；裁判打印增加
  「线性深水@实测f」对比行。run_real_pinn.measure_direction 仍按名义
  口径（仅求方向）；PINN 已用 --c 1992 重训验证（--tag c1992），
  R²=0.964 不变，产物 field_comparison_c1992.png / pinn_real_c1992.pt。

- **2026-12-08 全链物理核验与逐层消融修复（归档，当前数据见文首）**：
  核验报告 `brain/1b3d7d0b-.../code_audit_report.md`。逐层修复并经新裁判验证：
  ① **裁判与参考系修复**：互谱改重叠窗口内平均位置（消除 U·Δt̄ 偏差 +0.7%，残差 43.8→27.1 ms），分离拉格朗日 f_L=0.7833 Hz 与欧拉 f_E=0.7898 Hz（=浪高仪 0.78994），改对照三阶深水 Stokes 理论（1997 mm/s）；主峰率补零填充去盲区（94%→100%）；补 7 参数自由双谐波平面波留出基线。上文 08-04“造波机实际产出 0.783 Hz”“0.07% 吻合线性色散”结论作废。
  ② **2a 匹配极线漂移校正**（`rematch_rectified.py`）：自适应估计时变 dy0(t)（首 −3.28→末 −2.49 px），去漂移 |dy| 门收紧至 1.5 px；早期 0–199 帧点数 +28%，偏移 std 20.8→14.0 mm；`--hung-only` 不再无谓加载 DINO（论文中 DINO 定位为对比/消融路线）。
  ③ **2b 检测分水岭与峰距修复**（`02c_detection_v3_localmax.py`）：改 `skimage.segmentation.watershed(-sm, mask=sub_in)` 只用本连通域峰（重复点归零、面积零膨胀、合成质心偏差 0.41→0.009 px），圆形峰距半径 r=6（盘 `d²≤36` → 最小间距 `√37≈6.08 px`，消除单粒双高光误拆，代价为非水沫检测约 −9%、远端紧贴圆片可能合并）；残差 RMS 27.1→18.7 ms。
  ④ **2c 跟踪与跳切收紧**（`03b_tracker_appearance.py` / `clean_tracks_jumpcut.py`）：一级门与跳切同步收紧至 5 px（轨道速度随深度变化：中场 ~2.1、近端 ~2.7–3.0 px/帧；断档重捕门 `2.5g+3` 与跳切门 `2.5g+2` 差 1 px），重捕改轨道曲率自适应门 + 距离/NCC 联合代价，Q_PROC=0.2；3D 总点反增至 37.5 万（+28%），残差 RMS 再降至 14.9 ms，物理粒子级 CI 收窄至 [1993,1998]（2T 轨迹中位时刻分组的权重敏感性范围 [1990,2005]）。
  ⑤ **PINN 与可视化升级**：生产默认 `learn_c=True`（初值 1500 mm/s，R² 0.964→**0.9744**，RMSE 5.46→**4.61 mm**，隐式相速 `c = 1993.0 mm/s`；与互谱同源非独立测量）；保存 PCA 基底 `vt` 消除叠加 4° 旋转错位（缺失时显式报错禁止静默回退）；`final_visualize.py` 改最小二乘振幅与 Stokes 对照。
  ⑥ **自动视差平面与自适应容差升级**（`rematch_rectified.py` / `rematch_dino_common.py` / `rematch_dino_v2.py` / `inspect_app.py`）：移除写死在源码中的 SJTU 视差平面常数，改为 `dy` 同带条件采样向量化 RANSAC 自动估计平均液面 + 由逐帧扣平面波浪视差波幅自洽计算 $\mathrm{TOL}=\max(5.0, \mathrm{P}_{90}(a_\perp)+3\,\mathrm{MAD}_{\mathrm{plane}})$（全量 `11.7 px`）；同时输出跳切前物理粒子 ID 边车文件 `*_ids.pkl`。
  ⑦ **2026-12-09 审稿级自查纠偏（`audit_geometric_leak.py` 等）**：补齐稀疏对比表中的 7 参数双谐波列（稀疏下优于 PINN）；校正 `f_E`（约 0.05%）、Hilbert/Doppler 等价性与时间块/粒子级 CI 口径；定量查明独立实验模块 `wave_modeling/visual_wave/` 因查询测试标识物 `η=0` 投影脚点存在**隐式立体几何泄漏**（`0%` 测试点距掩膜 `≥1` patch，零外观 `Offset_oracle` 在 SUSTech 同窗复核 `R²=0.879`，DINO `0.603`；SJTU 新轨迹 37498 点上的几何对照 `R²=0.696`，旧归档为 0.699），**禁止在无独立真值前将其写入论文宣称“纯水面外观回归”**。

## 数据文件

- pkl/npz 不进 git；重跑前备份 `data/trajectories/` 与 `wave_modeling/real_run/`。
- canonical：detections_*_v3.pkl(+_meta)、trajectories_2d_*_v3nf(+_jumpcut)、
  desc_v3nftracks_*、trajectories_3d_v3nf_hung_dino.pkl。
- `.ref_extract/` 是论文提取与调试图像的暂存区（大二进制，勿提交 git）。

## 环境

`.venv_fs/Scripts/python.exe`（全部依赖已装：torch+cu128, cv2, streamlit, plotly, ruff）。
打印中文/特殊符号时设 `PYTHONIOENCODING=utf-8`（GBK 控制台会炸）。

## 软件工程防错门禁

- **统一自检入口** `.venv_fs/Scripts/python.exe scripts/guard.py` 检查未跟踪 `.py`、大文件和二进制、AST/Ruff 致命错误 `E9,F63,F7,F82`、定稿快照只读锁和大小，并分 4 组运行回归测试，各组单独校验最低数量。暂存模式直接检查 Git 索引对象的大小和语法，Ruff 与单测使用工作树。修改核心算法后运行 `--golden` 附加逐字节 SHA-256 与 2026-12-09 论文金标准物理指标契约断言。
- **Git 提交钩子**：仓库通过 `git config core.hooksPath .githooks` 启用 `.githooks/pre-commit`（自动调用 `scripts/guard.py --staged`）。**禁止使用 `--no-verify` 绕过门禁**；新克隆环境首次需运行一次 `git config core.hooksPath .githooks`。
- **定稿快照只读锁**：`wave_modeling/real_run/review_20261209/`、`wave_modeling/real_run/_before_pipeline_update/` 与 `camera_calibration/params/*.npz` 已在文件系统设为只读，并由 `scripts/snapshots_manifest.json` 记录 SHA-256 指纹（里程碑标签 `v2026.12.09-review`）。新实验必须指定独立 `--output-dir`，**严禁擅自解锁或覆写定稿快照**。
