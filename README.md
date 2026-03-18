# Qwen3-VL 目标检测微调与推理（中文说明）

本仓库已适配本地路径训练与推理，核心脚本：
- 训练脚本：`finetune_qwen3vl_detection.py`
- 推理与评测脚本：`detect.py`

默认路径（可通过命令行参数覆盖）：
- 基础目录：`/data/Qwen3-VL`
- 模型：`weight/Qwen3-VL-4B-Instruct`
- 数据集目录：`dataset`
- 训练集：`dataset/paomaodilou_train500_balanced.jsonl`
- 验证集：`dataset/paomaodilou_val.jsonl`

说明：下文所有命令都默认先执行 `cd /data/Qwen3-VL`，其余路径均为相对路径。

## 1. 环境配置

## 1.1 Python 环境

建议 Python 3.10。

```bash
cd /data/Qwen3-VL
conda create -n qwen3vl-finetune python=3.10 -y
conda activate qwen3vl-finetune
```

## 1.2 安装依赖

```bash
cd /data/Qwen3-VL
pip install -U pip
pip install -r requirements_web_demo.txt
pip install -U "transformers>=4.57.0" datasets peft accelerate bitsandbytes pillow
```

如果你已在固定环境中运行，可直接使用对应 Python：

```bash
python -V
```

## 1.3 GPU 建议

- 训练默认双卡：`0,1`
- 推理默认单卡：`1`
- 训练建议使用 `torchrun` 启动 DDP

---

## 2. 数据格式要求

每条 JSONL 样本需包含：
- `image`：图片路径（相对 `dataset_dir` 或绝对路径）
- `conversations`：至少包含一轮 `human` 和 `assistant/gpt`
- `human` 文本中使用 `<image>` 占位
- `assistant` 输出 JSON，格式示例：

```json
{"bboxes_2d": [[x1,y1,x2,y2]], "labels": ["漏水"], "scores": [0.93]}
```

当前训练默认使用 `normalized` 坐标模式（0~1000），推理端会自动还原到像素坐标后再做 NMS/评测。

---

## 3. 训练数据类别

当前任务类别为 3 类：
- `漏水`
- `水蒸气泄漏`
- `冒火星`

基于 `dataset/paomaodilou_train500_balanced.jsonl` 的统计（样本级与框级）如下：

| 类别 | 样本数（包含该类的图片数） | 框数（该类目标总数） |
| --- | ---: | ---: |
| 漏水 | 89 | 356 |
| 水蒸气泄漏 | 143 | 233 |
| 冒火星 | 275 | 306 |

说明：`漏水` 在样本级覆盖相对偏少（89），因此训练中建议对弱类使用更高重采样目标。

可用以下命令重新统计：

```bash
cd /data/Qwen3-VL
python - <<'PY'
import json
from collections import Counter

path = 'dataset/paomaodilou_train500_balanced.jsonl'
sample_counter = Counter()
box_counter = Counter()

with open(path, 'r', encoding='utf-8') as f:
  for line in f:
    obj = json.loads(line)
    for turn in obj.get('conversations', []):
      if turn.get('from') in ('gpt', 'assistant'):
        data = json.loads(turn['value'])
        labels = data.get('labels', [])
        for lab in set(labels):
          sample_counter[lab] += 1
        box_counter.update(labels)
        break

print('sample_counter', dict(sample_counter))
print('box_counter', dict(box_counter))
PY
```

---

## 4. 训练优化细节

当前训练脚本已内置以下优化策略：

1. 坐标归一化训练
- 参数：`--coord_mode normalized --coord_bins 1000`
- 作用：缓解不同分辨率下绝对像素坐标学习不稳定，提升定位一致性。

2. 标签与目标标准化
- 自动将常见别名归一到标准类别（如 `火花 -> 冒火星`、`蒸汽泄漏 -> 水蒸气泄漏`）。
- 对 assistant JSON 进行排序与格式统一（`--canonicalize_targets` 默认开启），降低序列学习难度。

3. Assistant-only Loss（仅监督答案区）
- 训练只对 assistant 输出计算损失，避免把用户指令和图像提示也当作监督目标。
- Prompt 长度通过 `processor.apply_chat_template(..., tokenize=True)` 计算，确保图像 token 也纳入 mask。

4. 弱类重采样
- 参数：`--enable_class_resample`、`--resample_class_targets`
- 默认策略：`漏水:220,水蒸气泄漏:180`，可按效果继续上调。

5. 训练稳定性
- 默认启用 `4bit QLoRA`、`cosine` 学习率调度、`gradient_checkpointing`、`max_grad_norm=1.0`。
- 内置无效样本过滤（`--filter_invalid_samples`）和全 `-100` 标签兜底，减少 `eval_loss=nan` 风险。

6. 推理后处理联动
- `detect.py` 在评测前执行分数阈值、按类 NMS、边界裁剪和最大检测数限制。
- 若训练用 `normalized`，推理会先还原到像素坐标再评测。

---

## 5. 训练命令

## 5.1 推荐命令（双卡）

```bash
cd /data/Qwen3-VL
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 finetune_qwen3vl_detection.py \
  --model_path weight/Qwen3-VL-4B-Instruct \
  --dataset_dir dataset \
  --train_file dataset/paomaodilou_train500_balanced.jsonl \
  --val_file dataset/paomaodilou_val.jsonl \
  --output_dir output/qwen3vl_detection_lora \
  --coord_mode normalized \
  --coord_bins 1000 \
  --resample_class_targets 漏水:220,水蒸气泄漏:180,冒火星:275
```

## 5.2 常用参数说明

- `--use_4bit/--no-use_4bit`：开启或关闭 QLoRA 4bit
- `--train_batch_size`、`--grad_accum`：控制显存与有效 batch
- `--epochs`、`--learning_rate`：训练轮数与学习率
- `--coord_mode`：`normalized` 或 `pixel`，建议保持 `normalized`
- `--enable_class_resample`：是否按类别重采样
- `--resample_class_targets`：按类别单独设置目标样本数

训练完成后 LoRA 权重默认保存到：
- `output/qwen3vl_detection_lora/final_lora`

---

## 6. 单张图片预测命令

```bash
cd /data/Qwen3-VL
python detect.py \
  --model_path weight/Qwen3-VL-4B-Instruct \
  --lora_path output/qwen3vl_detection_lora/final_lora \
  --image dataset/val_images/xxx.jpg \
  --coord_mode normalized \
  --score_thr 0.20 \
  --nms_iou_thr 0.50 \
  --save_vis_dir output/detect_vis_single \
  --save_pred_jsonl output/pred_single.jsonl
```

说明：
- `--image` 指定单张图
- 会输出可视化图片和预测 JSONL

---

## 7. 批量图片预测命令

## 7.1 按文件夹批量预测（不计算 GT 指标）

```bash
cd /data/Qwen3-VL
python detect.py \
  --model_path weight/Qwen3-VL-4B-Instruct \
  --lora_path output/qwen3vl_detection_lora/final_lora \
  --image_dir dataset/val_images \
  --coord_mode normalized \
  --score_thr 0.20 \
  --nms_iou_thr 0.50 \
  --save_vis_dir output/detect_vis_batch \
  --save_pred_jsonl output/pred_batch.jsonl
```

## 7.2 按标注文件批量预测并评测（COCO-like）

```bash
cd /data/Qwen3-VL
python detect.py \
  --model_path weight/Qwen3-VL-4B-Instruct \
  --lora_path output/qwen3vl_detection_lora/final_lora \
  --ann_file dataset/paomaodilou_val.jsonl \
  --dataset_dir dataset \
  --coord_mode normalized \
  --score_thr 0.20 \
  --nms_iou_thr 0.50 \
  --save_vis_dir output/detect_vis_eval \
  --save_pred_jsonl output/pred_eval.jsonl
```

终端会输出：
- `mAP@50`
- `mAP@50:95`
- `AP_per_class@50`

---

## 8. 常见问题

## 8.1 中文可视化乱码

`detect.py` 已支持中文字体自动探测；若系统缺字库，可手动指定：

```bash
--font_path /usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc
```

## 8.2 显存不足

可尝试：
- 降低 `--train_batch_size`
- 增大 `--grad_accum`
- 保持 `--use_4bit`
- 推理时减小 `--max_new_tokens`

## 8.3 检测框偏移或弱类效果差

建议：
- 继续使用 `--coord_mode normalized`
- 提高弱类重采样目标，如 `漏水:260`
- 适当下调 `--score_thr`（如 `0.15`）观察召回变化

---

## 9. 快速自检

先确认脚本参数可见：

```bash
cd /data/Qwen3-VL
python finetune_qwen3vl_detection.py --help
python detect.py --help
```

如果 `--help` 正常输出，说明环境和脚本入口基本可用。
