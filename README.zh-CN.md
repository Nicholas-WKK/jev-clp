# Jev-CLP-0.8B-v1.0 使用与审查说明

英文全称：Jev Decision Model with Contrastive Learning and Pretraining。
中文：Jev：基于对比学习与预训练的决策模型。

本目录是独立推理代码仓库，可直接提交公司 Git。审核通过后，将同一份内容推送到私有 GitHub 即可。
模型权重另行审核、另行打包，不放进代码 Git；本目录不包含训练数据或评测图片。

## 名字、指标、参数在哪里

- 对外模型名：英文 README、模型卡、`jev_clp/__init__.py` 和 `inference-settings.json` 均为 `Jev-CLP-0.8B-v1.0`。榜单 PR 也使用这个名字。
- 原始自测：Public Vision Index=61.439927156678166，11 个子集、12,210 条均成功。完整子集指标见英文 README 和 `metrics/original-vision-scores.json`。
- 发布版本复测：完成后保存在 `metrics/release-vision-scores.json` 与 `metrics/release-comparison.json`。不得把原始自测冒充整理版本复测。
- 参数：`inference-settings.json` 明确记录 BF16、SDPA、min_pixels=784、max_pixels=1638400、右 padding、禁止截断、batch=4、workers=1 等。启动脚本传给官方工具；环境报告记录实际图像预算。
- 自测分数是 Public，官方还要测私有部分并检查单卡串行延迟，尚不能承诺最终 Full 分数或正式排名。

## 审查后如何使用

按英文 README 安装依赖和固定 commit 的官方工具。激活 Python/CUDA 环境，先 cd 到本代码目录。
模型和测试集路径通过命令行指定，不需要改源码。模型地址可以是本地解压目录，也可以是已授权访问的 HF 仓库。

```bash
bash run_public.sh "$MODEL_DIR" "$VISION_SUITE" "$OUT_DIR"
NPROC=8 BATCH_SIZE=4 bash run_public_distributed.sh "$MODEL_DIR" "$VISION_SUITE" "$OUT_DIR_8GPU"
```

第一条直接调用官方 vision pipeline；第二条保持原实验的 8 卡分片和每卡 batch=4，仍使用官方 runner/校验/评分。
官方单请求调用使用同一个引擎的 __call__，也可设置 BATCH_SIZE=1 运行第一条命令。
batch=4 是质量自测参数，不能替代官方 RTX PRO 6000 串行延迟测试。

HF/GitHub 账号和网址尚未确定不是源码缺项：以后将真实地址、不可变 revision/commit 填在榜单提交 PR 中，按 `SUBMISSION.md` 操作。
私有模型、代码和结果仓库都需要给维护者访问权限。代码内不存访问令牌。完整结果通过 export_run.py 另行导出到结果 dataset。

## Wild6Dv2 披露

训练使用 `hongchi/wild6dv2` 的 1,384 段视频。模型作者本人花费一下午时间逐段人工标注相机运动方向；随后通过两次抽帧和正反序生成 5,536 条训练样本。
经人工查看，我们倾向于认为这些视频与 BLINK 多视角评测样本来自不同拍摄视频；由于公开 BLINK 数据缺少原始视频映射，尚未完成视频级排重验证。

## 私有授权

本次仅申请公司审查和授权榜单评测，不添加 MIT/Apache 等通用开源授权。具体范围见 LICENSE，第三方组件仍遵守各自原有许可证。
后续公开代码、权重或扩大使用范围，应另外申请公司审批。

模型包内保留的 HF 自定义加载文件 `modeling_wemm_embedding.py` 与本目录 `jev_clp/modeling_wemm_embedding.py` 完全一致，代码审批可在本仓库审阅这份源码。

## 整理版实际复测结果

完整 12,210 条复测成功，Public Vision Index=61.43992716，与原实验差值 +0.0000000000；答案一致 12210/12,210，所有子集指标一致：True。最大输入 3397 token，未截断；单图最大 1638400 像素。
