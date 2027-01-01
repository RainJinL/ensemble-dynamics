# 系综智能 · Ensemble Dynamics

**问题**　相同的观测能由多种局部规律解释。模型能否在预测未知变量时保留这些解释的分布，识别何处值得多算，并在压缩后维持答案的概率质量？

当前里程碑 v0.1.0，2027-01-01。新建的独立统计力学研究，不继承此前两个项目的模型、数据或结论。当前是精确可解的短链原型，下一阶段挑战跨尺度压缩。没有完成通用语言模型、Transformer 基准或新颖性认证。

## 先读哪一页

- [图文实验报告](REPORT.html) 可离线打开。[简短状态](STATE.md) 供每轮恢复，[待定事项](DECISIONS.md) 供负责人检查。
- [数学结构与研究路线](docs/architecture.md) · [数据和结果](docs/results.md) · [文献与工具扫描](docs/research_scan.md)
- [实验 1](docs/experiment-001.md) · [匹配对照](docs/second-neighbor.md) · [实验 2](docs/experiment-002.md) · [实验 3](docs/experiment-003.md) 均在评分前于本地 Git 留痕。
- [运行及协作规则](AGENTS.md) · [Claude 的首项任务](CLAUDE.md) · [交接日志](COLLAB_LOG.md) · [资料来源](NOTICE.md)

## 复现

使用 Python 3.12.16 和 requirements.txt 中的版本。在项目根目录执行下列命令。已具备依赖时可跳过环境安装。核心测试无网络、无 GPU、无需模型密钥。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash reproduce.sh
```

完整脚本在临时目录重训，结束时逐项对照提交的 JSON，并保留输出路径供复查。可选第一个参数为新的输出目录。请确保有足够内存运行最多 5 个进程。原始数组在压缩包 snapshot/results 下随附，未放入 Git。若只克隆了 bundle，复现脚本会生成这些数组。在有数组的工作副本中执行 `python -B verify_evidence.py` 可直接独立复核第二轮。训练达到 55 轮上限会触发 sklearn 的预期提示，另有验证集选轮数的对照。不同计算库和平台可能造成浮点差异，先核查误差再解释。

## 恢复 Git

解压后在含 ensemble-dynamics.bundle 的目录运行，不覆盖已有工作目录。

```bash
git clone ensemble-dynamics.bundle ensemble-dynamics
cd ensemble-dynamics
git remote rename origin archive
git fsck --full
git log --oneline -8
```

snapshot/ 是方便查看的同版文件，不含 .git。切换开发分支前核对版本。共享远端为公开仓库 RainJinL/ensemble-dynamics。没有自动推送脚本、自动合并或后台付费调用。

## 延续研究

完成新一轮提交并在 main 整合后，运行 `python checkpoint.py` 导出带 UTC 时间的本地 ZIP。此导出包含 main 历史和标签，不含其他开发分支。运行前核对 Git 历史、标签和 results 下的数组只含本项目允许归档的资料。若只克隆了 bundle，可先从原始快照复制数组，或将复现输出中的数组复制到当前 results。该脚本不访问网络，也不安排定时任务。

## 许可证

代码与文档采用 [Apache-2.0](LICENSE)，手写数字数据见 [NOTICE](NOTICE.md)。本项目是早期研究，尚无优于 Transformer 的证据。
