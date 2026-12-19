# 基于辐照状态转移的次日光伏功率预测

随机过程期末作业。GitHub 组织为 [sjgc-homework](https://github.com/sjgc-homework)，项目仓库为 [sjgc-homework/Wanxiang](https://github.com/sjgc-homework/Wanxiang)。上游复现版本为 [065315c](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8)。

[实验报告 PDF](实验报告.pdf)　[报告 Word 源文件](实验报告.docx)　[课堂汇报 PPT](课堂汇报.pptx)　[7 分钟讲稿](汇报讲稿.md)

## 运行位置与依赖

克隆仓库后进入 `coursework`，或解压提交包后进入同名目录。以下命令均从这个目录开始。实测环境为 Windows 11 x64、Python 3.13.9、CPU。建议新建 Python 3.13 虚拟环境。安装依赖后所有实验均可离线运行，无需外部 API。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS 或 Linux 使用 `source .venv/bin/activate` 激活环境。若只运行第三题，在环境中安装 `python -m pip install -r q3/requirements.txt` 即可。绘图优先用微软雅黑，也支持 Noto Sans CJK SC、思源黑体、苹方和黑体。图表已经附在 `results/figures` 中。

- `../packages/energy-expert/dataset/PVOD/station00.csv` 是第一、二题使用的原始时间序列。实验脚本直接导入同级项目源码，大小写与上游目录名 `eneygyexpert` 一致。
- `q3/train.csv` 是课程公开训练表。保留学生包 `run.py` 原件，原解法另存为 `q3/baseline.py`。提交接口是 `q3/solution.py` 中的 `fit` 与 `predict`。
- 完整实验的依赖版本见 [requirements.txt](requirements.txt)。本次使用滚动评测实际需要的依赖。为使用 Windows Python 3.13 的二进制包，StatsForecast 采用 2.0.3，上游锁文件为 2.0.2。项目的 SeasonalNaive 适配器按窗口直接复制末 96 点。未加载神经网络和大模型服务。
- MLForecast 1.0.2 内置的 Optuna TPE 采样种子为 0。原项目绘图、极端随机树、第三题的区块重抽样使用种子 42。树模型使用单线程，第三题预测无随机步骤。

## 第一、二题

```bash
python q12/experiment.py
```

脚本启动上游 `examples/pvod_models_pipeline.py`，再用同一套 `train_validation_test` 单独运行极端随机树，保留第一题的选模顺序和组合权重。已有原版输出时可用 `python q12/experiment.py --reuse-official` 只运行新增的比较。封装脚本把工作目录切换到 `packages/energy-expert` 并将该目录加入 Python 模块搜索路径。第一题的等价命令如下，省略输出路径时项目会写入其默认的 outputs 目录。

```bash
python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot
```

`results/pvod/quickstart.log` 保存本次运行的调参和评分记录。三次候选中有一组没有可用特征，原生优化器返回无穷大，其余两组完成 91 窗内层验证。选中配置见 `official/selection.json`。验证 MAE 第一名 AutoRidge 的测试 MAE 为 0.3504，SeasonalNaive 为 0.3727。四种方法共用 32 个窗口，极端随机树的测试 MAE 为 0.2821。PVOD 使用项目原始功率单位。

| 文件，均相对 results/pvod | 用途 |
| --- | --- |
| [official/validation_scores.csv](results/pvod/official/validation_scores.csv) | 两个原始模型的验证成绩，排名按 MAE 升序 |
| [official/test_comparison_scores.csv](results/pvod/official/test_comparison_scores.csv) | 项目两模型和自动生成的组合成绩 |
| [windows.csv](results/pvod/windows.csv) | 逐窗变化量、验证集阈值与四种方法的 MAE |
| [points.csv](results/pvod/points.csv) | 对齐后的 3,072 个测试点，含实测功率、预测功率与气象数据 |
| [scenarios.csv](results/pvod/scenarios.csv) | 按预报与昨日观测的差异分组，列出 MAE、RMSE、平均有符号误差 |

## 第三题

```bash
python q3/evaluate.py
python q3/check.py
python figures.py
cd q3
python run.py
```

在 q3 目录执行最后一条命令。预期输出如下。

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.5034%
```

`evaluate.py` 对同一批样本独立调用原版岭回归和相似日法。每站各时刻等权，包括夜间，先除以本站容量，再对三站的 nMAE 取平均。每段开始时重新拟合，段内参数固定。相似日法结合辐照状态转移、相似日加权中位数与日内预报曲线。在三个场站上使用同一套算法。

| 样本 | 站日数 | 昨日同期 | 原版岭回归 | 相似日法 |
| --- | ---: | ---: | ---: | ---: |
| 7 月 9 日至 11 月 29 日滚动验证 | 432 | 4.1771% | 3.0226% | 2.3645% |
| 其中不重叠的子集 | 54 | 4.5090% | 3.5416% | 2.5581% |
| 12 月学生包公开验证 | 12 | 2.4727% | 1.8383% | 1.5034% |

所有本地成绩均来自公开训练表。正式盲测由教师持有后续数据并离线执行。`check.py` 用 12 个已知样本在临时目录重放外部入口，训练数据截止 11 月 29 日，并核对逆序预测的时间与结果。若持有评测输入，可在 `q3` 内执行 `python run.py INPUT_DIR predictions.csv`，输入目录包含带 case_id 的 history.csv 和 forecast.csv。预测函数本身不读文件，不修改模型。

| 文件，均相对 results/sim | 内容 |
| --- | --- |
| [development.csv](results/sim/development.csv) | 288 个开发站日的转移权重和带宽比较，带宽阶段固定历史权重为 0.8 |
| [summary.csv](results/sim/summary.csv)、[periods.csv](results/sim/periods.csv) | 分站和分时段 nMAE，含三项消融 |
| [cases.csv](results/sim/cases.csv)、[public_points.csv](results/sim/public_points.csv) | 逐站日误差、12 个公开样本的逐点预测 |
| [parameters.json](results/sim/parameters.json)、[daily_indices.csv](results/sim/daily_indices.csv) | 转移矩阵、拟合参数与日指数，可核对 12 月 7 日的对照分析 |
| [paired_blocks.csv](results/sim/paired_blocks.csv) | 以 8 个连续日期为一块，配对重抽样 5,000 次的差值分位数 |

## 分工与材料来源

同学 A 负责 PVOD 时间轴、原项目复现及对应图表。同学 B 负责极端随机树、场景比较和典型误差分析。同学 C 负责自主算法、滚动验证与离线评测接口。实验报告列出详细分工与参考文献。项目源码沿用仓库原有许可证。PVOD 样例与模拟训练表分别来自原项目和课程学生包。
