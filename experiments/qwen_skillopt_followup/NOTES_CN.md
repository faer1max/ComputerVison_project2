# 切片复核的 SkillOpt 两轮复验

预先固定的对照：参考种子 42、两张正常参考、原图四象限、Qwen3-VL-Plus 与网格输出模板、DINO 灰区及其写回规则均沿用上轮。唯一随训练改变的是视觉检查指导文本。所有新文件独立保存。

从原项目六类官方测试池重新分层抽样，排除上轮试验的全部 34 张照片。训练及选择各 16 张，覆盖 capsules、cashew、candle、chewinggum，正常与小缺陷各半。最终测试 36 张，每类三张正常与三张小缺陷；fryum、pipe_fryum 不参与学习或选择。按固定哈希抽样，三组照片字节去重。不同分组可来自同一种产品或生产场景，因此本实验属于项目内留出检验。

两轮各用不同的 8 张训练图。视觉模型一次读一个象限，训练反馈也按同一象限对齐预测、证据及 4×4 真值。每轮分别抽取至多 8 条成功与 8 条失败轨迹，优先覆盖有缺陷的象限。官方分析器分别提议编辑，再通过官方排序器从两组提议中至多选 1 条应用。第二轮可见第一轮修改及其选择分数，使用当前已接受的规则。使用校园 qwen-plus 作为文本优化器。未运行论文默认的四个 epoch 及 slow/meta 更新。

沿用原选择分数：缺陷图以网格 F1 计分，正常图以明确回答 N 的网格比例计分，对图等权平均。每次候选须严格高于现行规则才采纳。冻结选择后，在最终测试上配对比较初版与入选规则。如果两轮均未采纳，额外盲测预先指定的末轮候选，仅用于诊断，不据此改变采纳决定。报告正常与小缺陷子分数、命中、像素指标、同图配对不确定性，并以原 DINO 为参照。以掩码计算的理想网格写回上限只作离线诊断。

资料：[SkillOpt 论文及消融](https://arxiv.org/html/2605.23904v2)、[固定版本官方实现](https://github.com/microsoft/SkillOpt/tree/1729976294d07511131d391063da5fce22353d60)、[MMAD 工业异常多模态评测](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d91ffbe9c126765755ff52d36b715683-Abstract-Conference.html)。SkillOpt 的论文结果来自其他任务，本实验用工业品真实掩码检验适用性。

## 2026-12-10 的结果与运行状态

上轮 8 张选择图按同一图像配对，候选比初版 2 张提高、1 张持平、5 张下降。平均差值 −0.0599，按正常与小缺陷分层的图像 bootstrap 95% 区间为 [−0.1575, +0.0854]。小缺陷图平均分降 0.0964，正常图降 0.0234。这支持原先拒绝该候选的预设决策，但区间较宽，每种规则每图也只有一组回复。[配对复算](results/previous_gate_reanalysis.json)

本轮 36 张新留出图共有 2,677 个真实缺陷像素。DINO 检出 2,372 个，漏掉的 305 个中仅 27 个落在可写回灰区。原判像素召回为 88.61%，固定灰区下的召回上限为 89.62%，最多净增 1.01 个百分点。若目标换成最大化汇总像素 Dice，让每个 8×8 网格单元事后根据真实掩码自由选 D/N/U，最优 Dice 为 0.0441，DINO 原判为 0.0291。最大化召回与最大化 Dice 可对应不同的网格判断。这些数是写回机制的离线上限，不是 Qwen 或 SkillOpt 的实测分数。[基线和召回上限](results/offline_bounds.json)｜[Dice 上限核算](results/oracle_dice.json)

已启动独立两轮复验，校内 Chat Completions 接口在首批视觉请求返回 HTTP 401，用相同凭据另作单请求亦返回 401。到此次核查时，未取得新视觉回复，未产生新候选或测试成绩。原一轮小试的缓存及本次离线诊断均保留。有效凭据可通过项目既有的 CAMPUS_LLM_KEY 或 CAMPUS_LLM_KEY_FILE 配置提供。

在项目根目录使用已有独立环境可复现，run 只处理缺失的模型回复，summarize 在最终测试结束后生成六类报告：

```powershell
& 'python' -X utf8 -B experiments/qwen_skillopt_followup/experiment.py offline
& 'python' -X utf8 -B experiments/qwen_skillopt_followup/ceiling.py
& 'python' -X utf8 -B experiments/qwen_skillopt_followup/reanalyze_gate.py
& 'python' -X utf8 -B experiments/qwen_skillopt_followup/experiment.py run
& 'python' -X utf8 -B experiments/qwen_skillopt_followup/summarize.py
```
