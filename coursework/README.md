# 次日光伏功率预测

[实验报告](实验报告.pdf)　[汇报 PPT](课堂汇报.pptx)　[第一、二题](q12/experiment.py)　[第三题](q3/solution.py)

## 环境与数据

在 `coursework` 目录运行以下命令。实验使用 Windows 11 x64、Python 3.13.9 和 CPU。依赖版本见 [requirements.txt](requirements.txt)，绘图需安装宋体或 Noto Serif CJK SC 等中文字体。

```bash
python -m pip install -r requirements.txt
```

- 第一、二题采用明月·万象[版本 065315c](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8)的路线 B，数据位于 `../packages/energy-expert/dataset/PVOD/station00.csv`。
- 第三题使用 `q3/train.csv`，预测接口为 `q3/solution.py` 中的 `fit` 和 `predict`。`run.py` 沿用课程原件。单独运行第三题只需安装 [q3/requirements.txt](q3/requirements.txt)。

## 实验复现

```bash
python q12/experiment.py
python q3/evaluate.py
python q3/check.py
python figures.py
```

第一条命令调用原项目的 `pvod_models_pipeline.py`，再按相同窗口比较四种方法。预测长度、步长和日周期均为 96 点，搜索 3 组参数，保留排名前 2 的模型。Optuna 采样种子为 0，项目绘图、极端随机树和区块重抽样种子为 42。

运行后，`results/pvod` 保存滚动预测和场景误差，`results/sim` 保存三站验证、消融及状态分组结果，`results/figures` 保存报告插图。以上文件由脚本生成。

## 第三题评测

```bash
cd q3
python run.py
```

公开验证的 nMAE 为昨日同期法 2.4727%、相似日法 1.5034%。离线评测使用 `python run.py INPUT_DIR predictions.csv`，其中 `INPUT_DIR` 包含课程指定的 `history.csv` 和 `forecast.csv`。
