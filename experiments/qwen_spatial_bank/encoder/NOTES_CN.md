# Qwen3-VL-Embedding-2B 视觉塔

只取 Qwen 官方固定版本 `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` 的 `model.visual.*` 张量，保留训练后 BF16 数值。公开文件 `model.safetensors` 大小为 4,255,140,312 字节，Hugging Face LFS 和 Qwen 官方 ModelScope 镜像公布的完整文件 SHA-256 均为 `c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1`。ModelScope 对应文件版本为 `df0de7617d1dcc3bc263f1ff3c3aa27e4172ba8f`。根据固定版本 safetensors 索引以 HTTP Range 读取视觉张量覆盖的连续字节，按原始偏移顺序重写索引并移除键前缀。本次使用两个官方端点，实际合并产物及其校验值见 `provenance.json`。本目录内的 `visual.safetensors` 已排除在 Git 索引之外。[官方模型](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda)

`load_encoder` 加载本机 transformers 的 Qwen3VLVisionModel，并严格匹配全部权重键。`encode_images` 对项目的 448×448 RGB 图使用官方处理器，每通道以 0.5 为中心和尺度，将 16×16 像素分块，按 2×2 空间块分组，同一帧重复两次以满足时间分块。语言模型之前的最终 merger 输出按空间行列组织，每张图片有 14×14 个位置，每位置 2,048 维。亮块顺序和真实视觉响应的验证结果见 `encoder_check.json`。调用端负责特征 L2 归一化与最近邻计算。

## 复现

在合成亮块验证中，BF16 前向对同一图像单张/批次计算的最小位置余弦为 0.915295。因此本实验将原 BF16 数值无损拓宽至 FP32 后执行前向；相同检验的最小余弦为 0.999999881，同一输入重复前向的最大元素误差为 0。预处理将第 3 行、第 9 列亮块放入行主序的第 51 个位置（零起始）。局部扰动使邻近第 4 行、第 9 列的特征变化幅度最大。这项合成检验用于核实排布和特征响应，真实缺陷定位性能须在 VisA 上评价。

在项目根目录执行。两种官方来源任选其一，以下以 ModelScope 权重镜像为例；模型配置来自 Hugging Face 固定版本。权重到齐后，推理及验证离线运行。

```powershell
& 'python' -B experiments/qwen_spatial_bank/encoder/fetch_visual.py --modelscope
& 'python' -B experiments/qwen_spatial_bank/encoder/check_encoder.py
```
