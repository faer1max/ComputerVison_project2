# Qwen 能否提供建立异常检测特征库的局部向量？

2026-12-01，仅在课程网关上核实了接口能力。目前缺少在 VisA 上支持 Qwen 替换 DINOv2 的测量结果。

## 课程接口实测

课程凭据查询 `/llm_gw/v1/models` 成功。返回的 embedding 型号只有 `qwen3.7-text-embedding`、`text-embedding-v3` 和 `text-embedding-v4`，均为文本型号。对同一网关的 `/llm_gw/v1/embeddings` 做了两次探测。

| 请求 | 输入 | 响应 |
| --- | --- | --- |
| 文本对照 `text-embedding-v4` | 一句固定测试文字，OpenAI-compatible 输入格式 | HTTP 404 |
| `qwen3-vl-embedding` | 自生成的 96×96 色块图片，使用 DashScope 的 `input.contents` 结构检查此路由有无适配 | HTTP 404 |

均未取得向量，因此无法用这两次请求测量图像重复输入的一致性或对细小缺陷的敏感性。两个 404 只描述该地址和凭据的结果。现有聊天调用的 `image_tokens` 是用量计数。原始探测结果见同目录 `gateway_check.json`，可使用 `probe.py --key-file <课程凭据文件>` 复核。

## 有哪些可比较的特征

官方云服务将多模态 embedding 放在 DashScope 专用接口。单张图默认给出一个代表整张图的向量，适用于整图近邻检索。把图裁成多个区域后分别送入同一模型，可按每个裁剪框的坐标生成粗热图。空间分辨率和计算成本随窗口大小、重叠率而变。[接口兼容性](https://www.alibabacloud.com/help/en/model-studio/embedding-interfaces-compatible-with-openai) · [多模态返回格式](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/multimodal-embedding-api-reference)

Qwen 官方提供 2B 和 8B 开放权重。默认的 `process()` 对最后一个有效 token 的隐藏状态做池化。要得到空间特征，可以在独立环境用视觉塔的 `get_image_features` 和 `image_grid_thw` 建立局部向量与位置的对应关系。基于 2B 官方配置，若处理器输出 448×448 且使用合并后的 token，可推算每图为 14×14 个位置，每个位置 2048 维；实测时应校验实际预处理尺寸、空间顺序和形状。项目里的 DINOv2 当前为 32×32 个位置，每个位置 384 维。较粗网格对小缺陷定位的影响有待实测。[Qwen 官方仓库](https://github.com/QwenLM/Qwen3-VL-Embedding) · [特征提取和池化源码](https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_embedding.py) · [2B 权重配置](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/main/config.json)

## 如何验证替换是否可靠

1. 优先比较开放权重的空间 token 与 DINOv2 patch token。两条支路使用相同正常参考图、种子与验证/测试集、相同旋转和余弦近邻距离、同一异常分数聚合规则。两边的数值阈值分别用相同的正常验证图校准。
2. 单独控制前景掩码。如果为了隔离特征质量暂时共用 DINO 掩码，这组只能回答“能否替换特征库”。再以不依赖 DINO 的前景处理复跑，才可判断整个检测器能否摆脱 DINO。
3. 先验证坐标映射及特征重复性，再按类别、参考种子和缺陷面积分桶比较图像 AUROC、像素 AP/AUPRO、阈值下的召回/误报，另记特征提取时延、记忆库字节数和峰值显存。替换条件及可接受的退化幅度应在看测试结果前确定。

当前机器的项目权重目录和默认 Hugging Face 缓存中未找到 Qwen 权重。本次没有下载权重，没有占用 GPU，也没有将项目图像发送到 embedding 接口。
