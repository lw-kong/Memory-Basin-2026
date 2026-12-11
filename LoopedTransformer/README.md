# LoopedTrans v7-BetterLT

本目录可直接整体上传 Linux server，不需要压缩，也不依赖项目上级目录或原始大 MAT 文件。它训练六条原始 P6a 周期记忆，沿用 width24／FFN48／L64／两次共享 block 的 LT，共 5691 参数，完整状态为 192 维历史窗口。

四张 GPU 0–3 各跑一个模型，分别采用 CL128/256 × CL weight0.25/0.10；全部从 seed18473 初始化，输入 Gaussian noise std=0.002、目标与评价干净、每组8000updates。相同 seed 及独立采样／噪声流用于比较超参数，不代表四个 seed 的重复实验。具体理由、协议和局限见 [IDEAS.md](IDEAS.md)。

- [Linux 检查、后台训练、日志、状态、停止及续跑命令](RUN.md)。每10秒输出进度、elapsed和阶段ETA；完整CL阶段另给剩余训练ETA。每GPU的CPU线程数可调，默认2。
- [实际交付核查](CHECKS.md)。检查产物留在项目的 `v7_better_lt_checks/`，不放在上传目录。
- 数据及历史来源：[p6a_data.npz](p6a_data.npz)、[p6a_source.json](p6a_source.json)。运行只读取本目录中的小文件。
- [config.py](config.py) 定义正式参数；[protocol.py](protocol.py) 实现同底层序列加噪及clean target；[centers.py](centers.py)实现中心资格与受资格限制的网格初态迭代接口。

每个任务保存best／last、optimizer与RNG、每步loss、干净400步验证、两个checkpoint各48条1000步标准测试及5000步长测、全部六个中心的生成轨迹与2000步保持检查、源码／数据／环境／hash。短测自动生成原有风格的PNG／PDF。失败中心完整保留；程序完成不等于六记忆全部合格。

本批不自动执行完整basin扫描，不按长测或中心结果重选best。训练结束后，可用 `summary.json` 中的 `qualification` 看六记忆有限时间筛选是否全部通过；riddled-like basin 尚需后续扰动、多尺度和时间收敛证据。
