# 来源与使用范围

实验中的手写数字来自 E. Alpaydin 和 C. Kaynak，1998，[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，UCI Machine Learning Repository，使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。经 [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 取得，从 8×8 图像重新划分训练及测试子集，阈值化、加入掩码及翻转，并附实验预测和派生指标。原作者未为本项目背书。

其余数据为本项目程序生成。引用的论文和工具见 docs/research_scan.md。没有打包第三方实现、访问令牌或模型权重。本仓库的代码与文档采用 Apache-2.0，见 LICENSE。手写数字数据及其派生内容仍按 CC BY 4.0。
