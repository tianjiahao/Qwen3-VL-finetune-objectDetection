# Qwen3-VL（中文说明）

本仓库用于 Qwen3-VL 的目标检测/视觉定位相关微调与推理实践，重点场景为：

- 漏水
- 水蒸气泄漏
- 冒火星

本文档已统一为中文，并以当前仓库内实际可运行脚本为准。

## 一、环境与目录约定

以下所有路径均为相对路径，基于项目根目录 `/opt/tjh/Qwen3VL`。

- 项目目录：`.`
- 训练环境：`qwen-lora`（conda 环境）
- 基座模型：`weight/Qwen3-VL-4B-Instruct`
- 训练脚本：`qwen-vl-finetune/scripts/sft_qwen3_4b_t4_lora_paomaodilou_sample.sh`

## 二、数据集说明

当前默认训练集已切换为 500 张平衡版本：

- 数据集别名：`paomaodilou_train500_balanced`
- 标注文件：`dataset/paomaodilou_train500_balanced.jsonl`
- 图像目录：`dataset/train500_images`

验证集：

- 数据集别名：`paomaodilou_val`
- 标注文件：`dataset/paomaodilou_val.jsonl`

## 三、训练命令（推荐）

下面命令使用 3 张卡训练 + 1 张卡做同步 COCO-like 评估。

```bash
cd .
CUDA_VISIBLE_DEVICES=0,1,2 \
COCO_EVAL_VISIBLE_DEVICES=3 \
COCO_EVAL_DEVICE=cuda:0 \
AUTO_RESUME=False \
conda run --no-capture-output -n qwen-lora \
bash qwen-vl-finetune/scripts/sft_qwen3_4b_t4_lora_paomaodilou_sample.sh
```

说明：

- 当你修改了学习率、可训练模块、LoRA 配置等参数后，建议使用 `AUTO_RESUME=False`。
- 否则可能触发 DeepSpeed 优化器状态不兼容（参数组数量不一致）的恢复错误。

## 四、单图预测命令

用于对单张图像执行预测并输出可视化结果。

```bash
cd .
conda run --no-capture-output -n qwen-lora \
python qwen-vl-finetune/tools/visualize_qwenvl_grounding.py \
  --model_path weight/Qwen3-VL-4B-Instruct \
  --adapter_path output/qwen3vl_4b_t4_lora_paomaodilou_train500_balanced_tuned \
  --image dataset/val_images/202505312054414032.jpg \
  --prompt '<image>请检测图中的泄漏/异常现象目标：漏水、水蒸气泄漏、冒火星。输出所有目标的bbox（像素坐标）和每个目标的置信度分数。请仅输出JSON，格式为：{"bboxes_2d": [[x1,y1,x2,y2], ...], "labels": ["漏水", ...], "scores": [0.98, ...]}' \
  --device cuda:0 \
  --max_new_tokens 2048 \
  --output_image output/custom_vis.png
```

输出文件：

- 预测可视化图：`output/custom_vis.png`
- 模型原始响应：`output/custom_vis.response.txt`

## 五、批量预测命令（整目录）

使用新增脚本 `batch_predict_qwenvl_grounding.py` 对目录下所有图片批量预测。

```bash
cd .
conda run --no-capture-output -n qwen-lora \
python qwen-vl-finetune/tools/batch_predict_qwenvl_grounding.py \
  --model_path weight/Qwen3-VL-4B-Instruct \
  --adapter_path output/qwen3vl_4b_t4_lora_paomaodilou_train500_balanced_tuned \
  --input_dir dataset/val_images \
  --output_dir output/val_images_batch_pred \
  --device cuda:0 \
  --max_new_tokens 2048
```

批量输出内容：

- 每张图的可视化结果：`*.png`
- 每张图的原始响应：`*.response.txt`
- 每张图的结构化结果：`*.json`
- 全量汇总文件：`output/val_images_batch_pred/predictions.jsonl`

## 六、COCO-like 评估与监控

仓库内包含以下评估脚本：

- 单次评估：`qwen-vl-finetune/tools/eval_qwenvl_grounding.py`
- checkpoint 监控评估：`qwen-vl-finetune/tools/monitor_cocolike_checkpoints.py`

当前已支持：

- 总体 COCO-like 指标（AP50/AP75/mAP50_95 等）
- 分类别指标输出（per-class）

## 七、常见问题

### 1）恢复训练时报错：参数组数量不一致

典型报错：

`ValueError: loaded state dict has a different number of parameter groups`

原因：

- 改动了训练参数或可训练模块后，旧优化器状态和新参数组不兼容。

解决：

- 使用 `AUTO_RESUME=False` 启动新实验目录。

### 2）预测输出 JSON 被截断

现象：

- `.response.txt` 在 JSON 中途结束。

解决：

- 增大 `--max_new_tokens`，例如 `2048` 或更高。

### 3）单图预测框与 GT 偏移

建议：

- 优先用 `--dataset_jsonl + --index` 方式做同图 GT 叠加检查。
- 再结合批量预测统计偏移方向（例如 dx/dy）做参数调整。

## 八、许可证

如无额外说明，遵循项目原始开源许可证与上游模型许可证要求。
