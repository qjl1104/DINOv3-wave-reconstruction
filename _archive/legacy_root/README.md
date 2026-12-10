# Legacy Root Scripts (Archived 2026-12-09)

本目录存放项目早期迭代阶段遗留在仓库根目录的旧版入口与临时测试脚本，均**不再参与现役生产或论文评测**：

- `main.py`：v1 早期串行入口（依赖已淘汰的 `01~08` 旧管线，现已废弃）
- `hong.py` / `hong_pro.py` / `hong_test.py`：早期轮廓圆片检测与实时界面原型
- `compare_chain_v2det.py`：2026-07 v2 放宽形状检测对比实验脚本
- `test.py`：早期杂项测试草稿

**现役唯一根目录入口**：
- 全链路生产驱动：`run_full_pipeline.py`
- 交互工序调试台：`inspect_app.py`
