"""trackanypoint 评估指标库（自包含）。

模块沿用历史扁平文件名（eval_protocol / eval_rmse_hota_n_sweep /
eval_global100_headtail / eval_per_kp_hota_oks），通用流程只调用其中的
度量函数；原文件 main() 里 DLC/SLEAP 专用入口不会被导入执行。
"""
