# AGENTS.md — 波浪三维重建项目

> 给接手者的速览。详细技术论证见 `README.md`（含全部判决记录与数字）。

## 当前生产配方（2026-12-08，v3 物理修复版）

`run_full_pipeline.py` 一键驱动，mtime 自动跳过未过期环节，`--force` 全量重建：

```
v3 检测(02c_detection_v3_localmax.py: 白顶帽 + 圆形局部极大值 r=6 + skimage强度分水岭, 零形状先验)
→ 物理外观跟踪(03b_tracker_appearance.py: 5px紧门 + 轨道曲率自适应重捕 + 距离/NCC联合代价, --no-foam)
→ 物理跳切清洗(5px单帧/2.5px·gap+2) → 极线漂移校正dy0(t)+视差平面+匈牙利一对一匹配(--hung-only, 不依赖DINO)
→ 欧拉/拉格朗日互谱裁判(eval_tracks.py) + 平面波基线(eval_planewave_baseline.py)
→ PINN自主反演(run_real_pinn.py: 默认 learn_c=True) → final_visualize.py
```

**当前基线**（2026-12-08 物理修复 + 欧拉参考系口径）：
- 3D **936 段（≥30 帧）/ 37.4 万点**（总 1007 段 / 37.6 万点，较旧 v3 增 +28%），≥100 帧长段 426 条；轨迹间偏移 std **12.2 mm**（旧 20.8 mm，−41%）；单帧 >15 mm 跳变 **0.47%**（旧 1.10%，−57%）；主峰率 **100%**（去粗 bin 盲区）。
- **参考系与外部验证**：沿传播向漂移 **U = 15.8 mm/s**（Stokes 漂移量级）；拉格朗日频率 **f_L = 0.7833 Hz** → **欧拉频率 f_E = 0.7898 Hz**（Hilbert 0.7898 / Doppler 0.7896，**与浪高仪 0.78994 Hz 吻合到 10⁻⁴ Hz**）。
- **互谱欧拉相速（窗口内平均位置）**：λ = **2527 mm**（三阶 Stokes 2529），**c_E = 1996 mm/s**（三阶 Stokes 1997 偏 **−0.09%**，线性深水 1977 偏 +0.95%），拉格朗日 c_L = 1979 mm/s；相位残差 RMS **14.9 ms**（旧中位口径 43.8 ms，−66%）；片段级 95% 统计 CI **[1993, 1998]**（半宽 ±2.5 mm/s；系统误差另计）。
- **PINN（默认 `learn_c=True`，初值 1500 mm/s 自主反演）**：留出 **R² = 0.9732 / RMSE = 4.72 mm**（旧 0.964 / 5.46 mm，误差方差降 25%；同时段时空插值技能，无外推能力），反演 c = 1990.8 mm/s（500–6000 mm/s 6 组初值全收敛 1990.1–1994.0 mm/s）；对照 7 参数二阶 Stokes 平面波留出基线 R² = **0.9697 / RMSE = 5.02 mm**（A1 = 39.7 mm，二阶谐波 A2 = 2.0 mm vs 理论 1.97 mm）。
- 最终波场中心最小二乘振幅 **39.2 mm**（理论 40）、欧拉主频 0.7895 Hz、波成分 rms 27.5 mm。
- 旧基线备份：`data/detections/_baseline_v3/`、`data/trajectories/_baseline_v3/`、`wave_modeling/real_run/_baseline_v3/`（及更早 `_baseline_v1/`）。
- 02c 8 月高清实验已剥离至 `particle_processing/02c_detection_v3_hires_exp.py`，生产 02c 严格维持原尺度零形状先验。

## 交互调试台

`.venv_fs/Scripts/python.exe -m streamlit run inspect_app.py` → localhost:8501。
9 页签逐工序检视；检测页 v1/v2/v3 切换+水沫标记视图；②④⑤有帧播放（全分辨率）。
预渲染 mp4 可得真 50fps。

- **稀疏性能边界（2026-12-08 物理修复后重跑，图 thin_traj_density_sweep.png / thin_density_sweep.png）**：
  ① 物理稀疏（整轨迹抽稀，有效双视密度 q=p²）：**q=0.01（开题 1% 目标线）
  链路产出高精度 c_E 与振幅**（19 段/主峰率 100%/c_E=**1994 [1979,2003]**，CI 宽仅 24 mm/s vs 旧版 274 mm/s 提升 11×），
  q=0.0025 互谱有效对不足（3 seed 全灭），q≈1e-4 匹配归零；η std 全程稳在 ~28.8–29.2 mm（理论 28.3）。
  ② 可见性稀疏（逐帧 Bernoulli 抽稀，模拟随机漏检）：经物理自适应重捕修复后，
  **p=0.5（50% 逐帧漏检）产量从 54 段暴涨 10× 至 549 段**（主峰率 97%、c_E=1995 [1986,2005]）；
  p=0.25 匹配归零。论文中两种抽稀口径须分开陈述。
  脚本 thin_tracks_density_sweep.py / thin_density_sweep.py（均已去掉无谓的 DINO 重算，幂等可续跑）。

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

- **2026-12-08 全链物理核验与逐层消融修复（已完成并晋升 canonical）**：
  核验报告 `brain/1b3d7d0b-.../code_audit_report.md`。逐层修复并经新裁判验证：
  ① **裁判与参考系修复**：互谱改重叠窗口内平均位置（消除 U·Δt̄ 偏差 +0.7%，残差 43.8→27.1 ms），分离拉格朗日 f_L=0.7833 Hz 与欧拉 f_E=0.7898 Hz（=浪高仪 0.78994），改对照三阶深水 Stokes 理论（1997 mm/s）；主峰率补零填充去盲区（94%→100%）；补 7 参数二阶 Stokes 平面波留出基线。上文 08-04“造波机实际产出 0.783 Hz”“0.07% 吻合线性色散”结论作废。
  ② **2a 匹配极线漂移校正**（`rematch_rectified.py`）：自适应估计时变 dy0(t)（首 −3.28→末 −2.49 px），去漂移 |dy| 门收紧至 1.5 px；早期 0–199 帧点数 +28%，偏移 std 20.8→14.0 mm；`--hung-only` 不再无谓加载 DINO（论文中 DINO 定位为对比/消融路线）。
  ③ **2b 检测分水岭与峰距修复**（`02c_detection_v3_localmax.py`）：改 `skimage.segmentation.watershed(-sm, mask=sub_in)` 只用本连通域峰（重复点归零、面积零膨胀、合成质心偏差 0.41→0.009 px），圆形峰距半径 r=6（d≥7 px，消除单粒双高光误拆）；残差 RMS 27.1→18.7 ms，单帧 >15 mm 跳变腰斩。
  ④ **2c 跟踪与跳切物理化**（`03b_tracker_appearance.py` / `clean_tracks_jumpcut.py`）：一级门与跳切同步收紧至 5 px（轨道速度上限 ~2.2 px/帧），重捕改轨道曲率自适应门 + 距离/NCC 联合代价，Q_PROC=0.2；3D 总点反增至 37.4 万（+28%），残差 RMS 再降至 14.9 ms，片段级 CI 收窄至 [1993,1998]（±2.5），单帧跳变降至 0.47%，二阶平面波留出 R² 升至 0.9697（RMSE 5.02 mm）。
  ⑤ **PINN 与可视化升级**：生产默认 `learn_c=True`（初值 1500 mm/s 自主反演，R² 0.964→**0.9732**，RMSE 5.46→**4.72 mm**；500–6000 mm/s 6 组全收敛 1990–1994 mm/s，物理精度按 ~1% 表述、不作独立互证）；保存 PCA 基底 `vt` 消除叠加 4° 旋转错位；`final_visualize.py` 改最小二乘振幅与 Stokes 对照。

## 数据文件

- pkl/npz 不进 git；重跑前备份 `data/trajectories/` 与 `wave_modeling/real_run/`。
- canonical：detections_*_v3.pkl(+_meta)、trajectories_2d_*_v3nf(+_jumpcut)、
  desc_v3nftracks_*、trajectories_3d_v3nf_hung_dino.pkl。
- `.ref_extract/` 是论文提取与调试图像的暂存区（大二进制，勿提交 git）。

## 环境

`.venv_fs/Scripts/python.exe`（全部依赖已装：torch+cu128, cv2, streamlit, plotly）。
打印中文/特殊符号时设 `PYTHONIOENCODING=utf-8`（GBK 控制台会炸）。
