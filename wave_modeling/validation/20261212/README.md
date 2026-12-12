# 波面重建第二轮复核

2026 年 12 月 12–13 日复跑，沿用已有的 SJTU 双目匹配、SUSTech 原片和 For Liu 数据。这里保留小型结果表与输入指纹。原始图像、权重、逐点轨迹和模型仍在本地。使用的包版本见 [environment.json](environment.json)。

## SJTU 规则波

[相速及噪声对照](phase.json)和[十组稀疏复算](sparse_phase.json)给出了各自的分母。全量 936 段归入 880 个参考粒子簇，其中 436 个簇贡献有效相位对。固定展开分支和频率后，逐簇删除得到二维慢度的 jackknife 协方差。以最大特征值的平方根乘以 `sqrt(2 F(2,G−3;0.95))` 为参考半径，G 是有贡献的簇数。慢度模长不超过半径、少于四簇、逐簇删除后失去二维几何的情况均拒绝测速。

九个固定点同相振荡并加独立噪声时，100 组种子仍有 2 组误报。对应的传播信号 100 组均可识别。这个筛查依赖观测质量，不能保证真实水面一定符合平面行波假设。全量欧拉相速 1995.67 mm/s，条件重采样区间 1993.30–1998.06 mm/s，未包括标定及整段共模误差。

### 同窗相对高程

四组各训练 2,500 轮。每种划分内，两种训练预处理使用逐字节相同的留出点和目标值。主评分以整个测试片段的实测中位数为零点，所有点都保留。两种划分的留出集合不同，不能把两组分数之差当成算法增益。完整记录见 [pinn_holdouts.json](pinn_holdouts.json)。

| 划分 | 训练短段零点 | 留出点 | 直接推理 RMSE (mm) | 短段 RMSE (mm) | 原始网格插值 RMSE (mm) |
|---|---|---:|---:|---:|---:|
| 片段 | 中位数 | 72,769 | 4.683 | 15.199 | 4.727 |
| 片段 | 谐波截距 | 72,769 | 4.691 | 15.375 | 4.698 |
| 参考粒子簇 | 中位数 | 72,488 | 4.446 | 15.927 | 4.501 |
| 参考粒子簇 | 谐波截距 | 72,488 | 4.453 | 16.067 | 4.472 |

片段划分有 20 条测试段与训练共享参考粒子簇。按簇划分先连接所有共享任一侧源 ID 的轨迹，再按长度筛选。750 个训练簇与 187 个留出簇交集为空。后者的 10 个查询位于训练网格包围盒之外，网格评分保留并线性外插这些点。

**短段对照** 用训练段估计的拉格朗日主频，在少于 63 次观测的训练段上按实际时间拟合常数、正弦和余弦。条件数超过 20 或秩不足则保留中位数。按簇留出的长轨迹截成 3,283 个不重叠的 20 点窗口后，以各完整轨迹中位数作内部参照，零点估计 RMSE 从 27.24 降至 2.37 mm。这些窗口来自同一批轨迹，不能当作独立重复。主评分没有改善，故维持生产默认值。

**零点敏感性** 若预测也按各自片段减去预测中位数，按簇留出的中位数训练模型得到 1.898 mm，谐波训练模型为 1.822 mm。这需要完整查询片段，只衡量去常值后的波形一致性。所有结果均属同期插值，不能推断时间外推或独立绝对高程精度。

**同帧支持域** 新图和调试台使用 `coverage_train_t`。每个时刻对应最近采集帧，距该帧最近训练点小于 400 mm 才展示。无训练点的帧距离为正无穷。片段基线中旧 `coverage` 的 8,338 个显示网格跨 200 个时刻平均有 19.33% 不满足条件。原始网格插值在支持内 71,747 点为 4.696 mm，支持外 1,022 点为 6.549 mm。带通是展示用分量，另有边界有效性标记。

## For Liu B1

每个种子在 650 个已知身份组中留出 162 组。其余 488 组按顺序保留 24、49、122、488 组。所有 60 个内层折都从该折训练轨迹拟合平均面，重新投影、取样和选择正则参数。B1 同一批无标签图像可跨折共用，共同支持集在种子 42、43、44 上分别有 1,991、1,801、1,703 个点。各方法比较采用相同的查询身份，平均值按三个种子等权。

- [逐种子结果](forliu_blind_sparse_by_seed.csv)、[汇总](forliu_blind_sparse_summary.csv)和[折记录](forliu_blind_sparse_meta.json)可直接检查。5% 档锚点加 DINO 为 23.10 mm，锚点加像素为 24.05 mm。10% 档前者从共用平均面的 21.23 更新为 21.37 mm。100% 档几何插值为 14.13 mm，低于融合的 14.77 mm。
- [亮区分层](forliu_visibility_summary.csv)和[逐种子分层](forliu_visibility_by_seed.csv)按双侧实际输入帧审核。四档的两帧连通亮区均在盲洞内且有锚点的交集共 4,260 点次。5% 档在该交集上，单帧 L6、双帧 L6+12、带锚点的双帧融合、几何插值依次为 22.10、22.60、22.58、36.05 mm。100% 档几何插值和融合为 12.57、13.82 mm。错时列按对时样本的同一子集计算。
- [运行输入指纹](run_inputs_sha256.json)和[预测归属](forliu_visibility_audit.json)记录本地原始文件的字节摘要。Git 检出时换行符可能不同。旧的片段级 CSV 只作历史记录。5,495 个点次来自同一试验的重复抽样，不是独立重复试验。跨 B1/B2/B3 未知身份和分离反光仍是限制。

## SUSTech 盲洞

原图重跑使用训练期 53 个参考簇和测试期 12 个参考簇，已知交集为空。网格有 140 个位置、74 个训练时刻、261 个波浪时刻和 43 个静水时刻。[双帧半径扫描](sustech_radius_sweep.csv)和[多时滞扫描](zerodc_multilag_summary.csv)中的 `verified_safe` 只检查标记中心余量。双帧 R56 的单点完整亮区检查通过 849 个，相交 0 个，未知 542 个。五帧 R88 分别为 637、29、725 个。

**网格选择** 在训练窗中分别计算左右相机各有符号帧差的目标中心相对平面查询点的偏移范围，按紧致亮区最大半径和掩膜膨胀扩张。对每个贡献时刻取所有时滞外包矩形。两侧矩形都完整落在各自盲洞内或裁片外时，`Guarded` 才使用该节点。矩形缺失时拒绝该节点。权重只使用查询几何、时间和训练窗估计，测试实测轨迹仅参与事后审核。训练范围可能低估测试运动。

**整次预测审核** 每个有权重的节点在左右视图和实际输入帧上都须有可归属的膨胀亮区，且亮区不得触及裁片中的盲洞外像素。任一相交优先归入相交，剩余证据不全的查询归入未知。相交、未知和无支持的预测在核验表中留空，不回退到单点。旧 `Query` 模板只按 10.8 px 余量选格，同批数据 R56 和 R88 分别仅 1、0 个预测通过整次审核。`Observed` 另用实测目标位置选节点并重新归一化，只作事后诊断。

| 路线 | 查询 | 相交 | 未知 | 整次通过 | 同时通过单点审核 | 共同子集簇数 |
|---|---:|---:|---:|---:|---:|---:|
| [R56 双帧](r56_guarded_checked.csv) | 1,391 | 212 | 874 | 305 | 298 | 7 |
| [R88 五帧](r88_guarded_checked.csv) | 1,391 | 202 | 983 | 206 | 185 | 7 |

按各路线的 `checked_with_b0` 共同子集计算以下 RMSE，单位 mm。最后一列是单点减补偿后网格的误差差值，按参考簇配对重采样 2,000 次。两条路线使用的子集不同。

| 路线 | 单点 | 网格原值 | 网格仅掩膜 | 网格方差及斜率补偿后 | 改善量 95% 区间 |
|---|---:|---:|---:|---:|---:|
| [R56](r56_stencil_summary.csv) | 10.109 | 9.949 | 13.681 | 8.988 | [−0.731, 2.821] |
| [R88](r88_stencil_summary.csv) | 9.341 | 9.373 | 9.901 | 8.514 | [−0.329, 2.012] |

补偿使用训练网格的方差和分组折外斜率。这里的折外预测固定外层训练几何与背景，只对解码器及其正则参数做交叉拟合。位移框和配对区间见 [R56 审核记录](r56_stencil_audit.json)与 [R88 审核记录](r88_stencil_audit.json)。两个区间均含零。审核子集覆盖有限，且无法排除分离反光、其他标记和误关联。结果只描述有标记场景的同期融合。

**静水与稠密频率** [全网格诊断](visual_physics_coupling_meta.json)中，0.40–3.76 s 静水对照的原始输出均值分别为 −13.61 和 0.04 mm，相对零值的 RMSE 为 15.04 和 1.78 mm。R56 有明显常值偏移。参考面来自训练窗，不能把静水相对零值偏差当成外部绝对误差。[独立剖面检验](dense_validation_summary.json)使用另一组 25 个位置。合窗估计 1.483 Hz 的 206 个有效网格时刻中有 204 个来自过渡窗，测试窗单独筛选后有效数为零。无轨迹且无亮掩膜的数据也为零。

[全网格模型和参数对照](visual_physics_coupling_summary.csv)包含可见标记场景的融合与 PINN 拟合，使用同期图像，不能用来替代上述逐查询审核。

## 传统视觉基准

两套传统基准均使用真实原图和 DINOv3 权重重跑。与盲洞路线分表报告。

- [SUSTech](traditional/sustech_benchmark_summary.csv) 的内层验证保留训练窗末段，剔除共享簇并为双向 4 帧输入留出间隔。14.1–20 s 和 16–20 s 分别保留 2,276/194 和 1,150/134 个训练/验证点。两者均为零已知簇交叉。各折单独拟合背景和投影，记录见[分组与背景帧](traditional/sustech_benchmark_meta.json)。
- [For Liu 跨块](traditional/forliu_benchmark_summary.csv)中，跨 B1 和 B2/B3 的未知身份没有恢复。[B1 稀疏对照](traditional/forliu_sparse_by_seed.csv)与盲洞路线的 60 个训练/验证折和几何逐项一致。折外锚点残差使用预设的正则参数 1000，最终外层预测使用内层选择的参数。
- 旧固定几何解码器 D1–D4 仅通过 `--legacy-fixed-geometry-ablations` 复现，结果单列到 `legacy_fixed_geometry`，未混入当前表格。

## 复现

在仓库根目录运行。需要本地轨迹及绑定的 `_ids.pkl`、原始图像、标定与 DINOv3 权重。实验目录使用新名字，避免与历史产物混合。

仅检查已提交表格时，可直接运行 `python wave_modeling/validation/20261212/verify.py`。该检查只使用 Python 标准库。

~~~powershell
$env:PYTHONIOENCODING = 'utf-8'
$py = '.venv_fs/Scripts/python.exe'
$out = "wave_modeling/real_run/check_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $out | Out-Null
& $py -B wave_modeling/eval_c_block_bootstrap.py --output "$out/phase.png"
foreach ($split in 'segment','cluster') {
    foreach ($mode in 'median','harmonic') {
        $dir = "$out/${split}_$mode"
        & $py -B wave_modeling/run_real_pinn.py --split-mode $split --debias-mode $mode --output-dir $dir
        if ($LASTEXITCODE) { throw 'PINN training failed' }
        & $py -B wave_modeling/final_visualize.py --checkpoint "$dir/pinn_real.pt" --output-dir $dir
        if ($LASTEXITCODE) { throw 'Wave field export failed' }
    }
}
& $py -B -m wave_modeling.eval_pinn_holdout --output-dir $out
& $py -B -m wave_modeling.visual_wave.eval_forliu_blind_sparse --output-dir "$out/forliu/full"
& $py -B -m wave_modeling.visual_wave.audit_forliu_predictions --input-dir "$out/forliu/full" --output-dir "$out/forliu/strata"
& $py -B -m wave_modeling.visual_wave.run_benchmarks --datasets forliu --out-dir "$out/classic_forliu"
& $py -B -m wave_modeling.visual_wave.run_benchmarks --datasets sustech --out-dir "$out/classic_sustech"
foreach ($stage in 'run_blind_hole_study','eval_zerodc_multilag','eval_visual_physics_coupling','eval_blind_dense_wavefield') {
    & $py -B -m "wave_modeling.visual_wave.$stage" --output-dir "$out/visual"
    if ($LASTEXITCODE) { throw "$stage failed" }
}
~~~
