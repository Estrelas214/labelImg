# LabelImg 智能标注系统（源码包）

在 [HumanSignal/labelImg](https://github.com/HumanSignal/labelImg) 基础上扩展的智能标注工具。原工程的标注流程保持可用，新增能力通过 `extensions` 包注入，不改动原文件结构。

## 1 组成

| 目录 / 文件 | 说明 |
| --- | --- |
| `labelImg.py`、`libs/`、`resources/`、`data/` | 原工程代码，未改动 |
| `labelImg_ai.py` | 启动入口，挂载「智能标注」菜单 |
| `extensions/prompt_parser.py` | 提示词解析，映射到 `classes.txt` 中的类别 |
| `extensions/detector.py` | YOLO 推理封装，缺依赖或权重时给出明确提示 |
| `extensions/batch_worker.py` | 后台批量标注线程，按 VOC / YOLO 写盘 |
| `extensions/diff.py` | AI 结果与人工结果的差异比较（IoU 匹配） |
| `extensions/ui_batch.py`、`ui_review.py`、`ui_dashboard.py` | 批量标注、纠错复核、统计面板界面 |
| `extensions/dataset_stats.py` | 数据集指标聚合 |
| `extensions/ai_menu.py` | 主窗口菜单挂载 |
| `tests/test_ext_*.py` | 扩展模块单元测试 |
| `run_tests.py` | 测试入口，输出用例级结果与汇总 |
| `tools/acceptance_check.py` | 集成验收脚本，串联标注、写盘、差异、统计 |
| `tools/train_finetune.py` | 纠错样本构建、微调训练、权重安全切换 |
| `requirements-ai.txt` | 智能标注功能所需依赖 |

## 2 安装与运行

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements-ai.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
pyrcc5 -o libs/resources.py resources.qrc
python labelImg_ai.py
```

`pyrcc5` 由 PyQt5 提供；若 `libs/resources.py` 已存在可跳过。推理需要 `weights/current.pt`，未放置权重时批量标注会提示「未找到权重文件」，其余功能不受影响。

## 3 三个新增模块

- **批量自动标注**：菜单「智能标注 → 批量自动标注…」，选择图片文件夹，写提示词（如「给这批图片标注人和汽车」），确认匹配结果后开始。结果按所选格式写盘，与人工标注文件完全一致。
- **纠错复核**：在画布上修改标注后，打开「纠错复核…」查看误检、漏检、位置调整、类别修正四类差异，点「记录修正」写入 `feedback/corrections.json`。
- **数据统计与分析**：选择数据集根目录（含 `images/` 与 `labels/`），查看九项指标、类别分布与每图框数分布，可导出 CSV。

增量学习：`python tools/train_finetune.py build --root <数据集根目录>` 构建训练集，`train` 执行微调，`promote` 在验证集上比较后切换权重（旧权重备份为 `weights/backup.pt`）。

## 4 测试

```bash
python run_tests.py          # 单元测试，67 个用例
python tools/acceptance_check.py   # 集成验收，5 项检查
```

无显示环境由脚本自动设置 `QT_QPA_PLATFORM=offscreen`。

## 5 许可

沿用原工程 MIT 协议，见 `LICENSE`。