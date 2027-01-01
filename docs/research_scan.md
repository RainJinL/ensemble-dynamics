# 系综智能 · 先例与工具核查

2027-01-01（洛杉矶） · 首轮定向扫描 · 公开论文、研究工具与 GitHub

## 最贴近项目的先例

若观测为 x、隐状态为 s、答案为 y，可以先固定能量尺度并定义条件配分函数。分类分数为各答案下所有隐状态的玻尔兹曼权重之和的对数，即 log Z_y = log Σ_s exp[−β H(x,s,y)]。答案概率由各 Z_y 归一化得到。若整体能量可自由缩放，同时拟合 β 和能量尺度就会产生不可辨识性。首轮适合固定 β，或固定势能范数并另做温度校准。

| 已有结果 | 对项目的影响 |
|---|---|
| [Lafferty 等，条件随机场，ICML 2001](https://www.cs.columbia.edu/~jebara/6772/papers/crf.pdf) 与 [Quattoni 等，隐状态条件随机场，TPAMI 2007](https://doi.org/10.1109/TPAMI.2007.1124) | 观测条件下的一元和相邻二元势构成线性链 CRF。按类别对隐状态求和时，先和 HCRF 核对等价性。仅用物理语言重写，不能主张新模型。 |
| [Mensch 与 Blondel，可微动态规划，ICML 2018](https://proceedings.mlr.press/v80/mensch18a.html) 与 [Hassan 等，HMM 并行推断，2021](https://arxiv.org/abs/2102.05743) | 平滑最大化、可微递推和结合律并行扫描都有先例。转移算子的平衡树乘法能缩短并行深度，未必减少总工作量。应分别记实测延迟、内存和运算量。 |
| [Koch-Janusz 与 Ringel，互信息与重整化，2018](https://arxiv.org/abs/1704.06279) 与 [Evenbly 与 Vidal，张量网络重整化，2015](https://arxiv.org/abs/1412.0732) | 学习保留长程信息的粗粒化映射、通过张量网络压缩尺度都已有研究。精确消去中间变量可能诱导多体作用，若只保留两体项，应量化截断误差。 |
| [Kuck 等，神经置信传播，NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/07217414eb3fbe24d4e5b6cafb91ca18-Abstract.html) 与 [García Satorras 与 Welling，神经增强置信传播，AISTATS 2021](https://proceedings.mlr.press/v130/garcia-satorras21a.html) | 参数化消息和神经修正都有先例。小规模可枚举图能验证回路近似偏差。树上的精确性不能推广到任意有环图。 |

## 近期论文线索

以下两篇来自 arXiv 公开索引摘要，未取得全文核验，作为追踪项。不能据此接受性能数字、推断本项目有效或认定优先权。

- [Neural Renormalization Group Flow for Percolation，2026-08](https://arxiv.org/abs/2608.26764) 探索跨尺度共享的粗粒化规则和细粒度重建。可借鉴小尺度训练、大尺度外推及观测量和微观重建双评估。
- [Tensor network structured neural networks，2026-11](https://arxiv.org/abs/2611.41767) 研究张量网络到张量网络的可学习映射。若进入张量列压缩阶段，需对比确定性截断与可学习压缩，并考虑张量表示的规范自由度。

## 工具与 GitHub

| 资源 | 核验与用途 |
|---|---|
| [harvardnlp/pytorch-struct](https://github.com/harvardnlp/pytorch-struct) · MIT · [论文](https://aclanthology.org/2020.acl-demos.38/) | 独立检查线性链的配分函数、边缘和最优路径。只在独立测试环境评估兼容性。 |
| [google-deepmind/PGMax](https://github.com/google-deepmind/PGMax) · Apache-2.0 | JAX 离散因子图与可微有环置信传播，可作为从树扩展到网格时的参考实现。 |
| [jcmgray/quimb](https://github.com/jcmgray/quimb) | 用小张量网络交叉核对收缩顺序、边界条件和截断误差。未确认许可细节，集成前核对。 |
| [Ai2 Asta](https://allenai.org/asta/agents) 与 [allenai/asta-paper-finder](https://github.com/allenai/asta-paper-finder) · 代码 Apache-2.0 | 适合跟踪同义术语与引用链。外部服务和数据源权限另计，检索使用公开关键词即可。 |

仅核查了公开说明与许可标记，本次扫描未安装、运行这些工具或向外部服务发送项目代码。复用代码前应固定版本并核对该版本许可、依赖与通知要求。

## 下一轮判据

**建议检验的问题**是在固定总开销下，能否只为少数区域保留更多边界状态，让近似模型在更长序列、更强耦合和不同观测噪声下继续给出校准良好的边缘概率。

1. **先验证实现。** 小系统全枚举，同一个势函数分别用顺序前后向和分块消元计算 log Z、观测点边缘与梯度。额外检查变量重命名、能量常数平移和正温度缩放。精确计算一致只是正确性证据。
2. **再分开测目标与算法。** 在相同已学势能上对照有限温度求和、零温最优路径和无耦合模型。逐点错误率优先看边缘决策，整条序列准确率优先看联合 MAP。概率质量另报负对数似然或 Brier 分数。对已知合成生成机制，单列知道真实参数的贝叶斯参照。
3. **检验增量。** 在需要近似的任务中，对比固定秩、同样预算的随机分配、谱截断与自适应保留状态，同时计入选择和校准开销。按序列配对，用不同数据和训练种子复验。若同预算下的强基线持平，应停留在算法验证阶段。
4. **更新检索。** 以 HCRF、structured prediction、adaptive bond dimension、real-space mutual information、neural belief propagation 为关键词，优先追踪新全文、独立复现和有影响的上游变动。记录与上次相比的实质变化，避免反复堆积同一摘要。

本次为定向扫描，未完成系统性综述或新颖性认证。
