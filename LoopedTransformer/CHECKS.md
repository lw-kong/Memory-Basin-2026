# v7-BetterLT 交付核查

2026-12-08，Windows本机Python3.11.5、NumPy1.26.0、PyTorch2.0.1／CUDA11.8、RTX4070。程序和独立上传目录已准备；没有启动正式8000updates训练，也没有在Linux server四张GPU上运行。本地记录位于项目的 `v7_better_lt_checks/`，不随上传目录分发。

## 数学与训练路径

`check01/checks.json` 已通过CPU／GPU实际模型路径：参数5691；sigma0等于原batched TF与CL损失；clean数组不变；独立噪声流恢复可重放；四个重叠TF窗口共享底层噪声；CL仅cue加噪且后续反馈无真值替换。独立标量递推公式核对了反馈梯度未detach。评价不推进sampler、noise或Torch RNG；首个新输出与`f(W0)`一致。

正式最大尺寸batch48／CL256的一次真实CUDA前向、反向、梯度裁剪、Adam更新通过，峰值PyTorch张量显存2,899,374,080 bytes（约2.90GB／2.70GiB）。这不是设备总显存，也不是正式时长或学习效果估计。`final_cpu/checks.json`另通过当前代码的CPU轻量路径。

## 分类与中心

两条400步样例、六个候选、各200个相位，使用直接残差计算独立核对classifier；相位一致，分数误差小于1e-9。tie、nonfinite和严格阈值边界保留。已检查“等待期离开、末段恢复”仍失败，匹配错误目标失败，失败／被更换的中心不能进入网格初态迭代接口。

`integration01/`用旧v5的18473-best作为代码夹具，转换外层元数据以调用v7诊断接口；它不是v7训练结果，不放入上传目录。实际执行六目标1000步生成＋各自32点块2000步资格检查，失败记录完整保存。原Wc hash不变；M1原32点块重放的2000步零点轨迹逐位一致。2000步及逐周期评分使用统一固定相位，辅助重新对齐不改标签。

该次检查只验证真实路径，不是重新分析旧实验；夹具的资格结果不能归为v7性能。未执行6561点完整网格，未来正式扫描仍须按实际device／dtype／线程／batch重验资格。

## 训练管理、续跑与长测

`integration01/integration.json`记录：

- CPU两update连续路径，与update1停止后续跑的最终权重、best选择、采样及噪声RNG逐位一致。
- 四个真实独立CPU进程由launcher同时启动、分别保存、回收且全部completed；训练在此项使用smoke预算。
- 子进程尚在初始化时请求整批STOP，正常保存／退出；随后整批resume并全部completed。
- 5000步、八cue、六记忆的真实长测与保存完成，共48条轨迹、1200个200步段；每记忆200段完整保存。
- `cuda_launcher/`通过真实launcher的单GPU隔离、两update训练及best／last两类测试。其余三张物理GPU尚未在本机验证。

日志有独立heartbeat，不依赖完成一个update才打印；主日志列出四组状态。发现长测原先沿用“teacher_forced”阶段名称，即使长测不计算TF，已修正为实际评分／逐周期评分阶段，并补上评分进度。`final_cpu`和`cuda_launcher`核对了此次日志更新后的计算路径，数值定义未变。

最终目录的携带性、hash和日志字段由交付末次核查另保存至`portable_check/`及`delivery_validation.json`。原模型文件、P6a数据／来源文件逐位沿用v5；方向直接复制冻结数组，不根据seed重新生成。正式运行会保存自己的代码、ideas、输入及hash快照。

训练图和M1测试图已生成并查看；最后仅修正绘图保存边界，防止较长科学计数法刻度挤掉左侧MSE标签，重绘后标签完整。该显示修正不改计算路径，交付manifest已相应更新。

## 解释范围

检查通过仅表示这些实现路径和小规模执行可工作。尚无v7完整训练结果，六记忆稳定性、局部吸引性及riddled-like basin均待正式证据；程序`completed`、中心资格和科学目标是否达成分开记录。
