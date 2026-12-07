"""用 checkpoints/ 下最新一轮的参数，在 test 集上评估准确率，并支持单句情感预测。

用法：
    python test.py                      # 先在 test 集上评估，然后进入交互输入
    python test.py 这家酒店环境不错      # 直接预测这一句
"""
import os
import sys

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
from datasets import DatasetDict, load_from_disk

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODEL_ID = "google-bert/bert-base-chinese"
CKPT_DIR = "./checkpoints"
CKPT_PREFIX = "bert_chinese_epoch"
CKPT_SUFFIX = ".pth"
BATCH_SIZE = 32
MAX_LENGTH = 512          # 与训练时保持一致
LOG_INTERVAL = 10         # 每 10 批打印一次进度

token = BertTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
LABEL_NAMES = ["negative", "positive"]


class SentimentClassifier(nn.Module):
    """结构与 train.py 完全一致，否则 load_state_dict 会对不上。"""

    def __init__(self, bert: BertModel, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return self.classifier(self.dropout(out.pooler_output))


def find_last_checkpoint(save_dir: str):
    """返回 (最大轮次, 文件路径)；没有则 (0, None)。"""
    if not os.path.isdir(save_dir):
        return 0, None
    last_epoch, last_path = 0, None
    for name in os.listdir(save_dir):
        if not (name.startswith(CKPT_PREFIX) and name.endswith(CKPT_SUFFIX)):
            continue
        num = name[len(CKPT_PREFIX): -len(CKPT_SUFFIX)]
        if num.isdigit() and int(num) > last_epoch:
            last_epoch = int(num)
            last_path = os.path.join(save_dir, name)
    return last_epoch, last_path


def build_model():
    """加载最新一轮参数，返回 (model, ckpt_path, last_epoch)。"""
    last_epoch, ckpt_path = find_last_checkpoint(CKPT_DIR)
    if ckpt_path is None:
        raise SystemExit(f"{CKPT_DIR} 下没有找到 {CKPT_PREFIX}*{CKPT_SUFFIX}，请先运行 train.py")

    pretrained = BertModel.from_pretrained(MODEL_ID, local_files_only=True)
    model = SentimentClassifier(pretrained).to(DEVICE)

    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "model" in state:      # 兼容 {'model':..., 'optimizer':...}
        state = state["model"]
    model.load_state_dict(state)
    model.eval()                                          # 关键：关掉 dropout
    return model, ckpt_path, last_epoch


def predict(text: str, model):
    """输入一句话，返回 (标签名, 置信度, 两类概率列表)。"""
    encoded = token(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="longest",
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)
    token_type_ids = encoded["token_type_ids"].to(DEVICE)

    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids)
        probs = torch.softmax(logits, dim=1)[0].cpu()     # [negative, positive]

    idx = int(probs.argmax())
    return LABEL_NAMES[idx], float(probs[idx]), probs.tolist()


def predict_loop(model):
    """交互式预测：输入一句话回车，空行退出。"""
    print("\n=========== 单句情感预测（直接回车退出）===========")
    while True:
        try:
            text = input("请输入一句话：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not text:
            print("已退出。")
            break
        label, conf, probs = predict(text, model)
        print(f"  -> {label}（置信度 {conf:.2%}，negative={probs[0]:.2%} / positive={probs[1]:.2%}）")


def main():
    # ---------- 1. 数据 ----------
    dataset = load_from_disk("./data/ChnSentiCorp")
    assert isinstance(dataset, DatasetDict), "请确认 ./data/ChnSentiCorp 是 save_to_disk 的目录"
    test_set = dataset["test"]
    texts, labels = test_set["text"], test_set["label"]
    print(f"测试集：{len(texts)} 条")

    # ---------- 2. 模型与参数 ----------
    model, ckpt_path, last_epoch = build_model()
    print(f"加载参数：{ckpt_path}（第 {last_epoch} 轮），设备 {DEVICE}")

    # ---------- 3. 分批推理 ----------
    correct, total = 0, 0
    tp = tn = fp = fn = 0                                 # 以 positive 为正类
    wrong_samples = []

    with torch.no_grad():
        for step, start in enumerate(range(0, len(texts), BATCH_SIZE), start=1):
            batch_texts = texts[start: start + BATCH_SIZE]
            batch_labels = labels[start: start + BATCH_SIZE]

            encoded = token(
                batch_texts,
                truncation=True,
                max_length=MAX_LENGTH,
                padding="longest",
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(DEVICE)
            attention_mask = encoded["attention_mask"].to(DEVICE)
            token_type_ids = encoded["token_type_ids"].to(DEVICE)

            logits = model(input_ids, attention_mask, token_type_ids)
            preds = logits.argmax(dim=1).cpu().tolist()

            for text, gold, pred in zip(batch_texts, batch_labels, preds):
                total += 1
                correct += int(gold == pred)
                if gold == 1 and pred == 1:
                    tp += 1
                elif gold == 1 and pred == 0:
                    fn += 1
                    if len(wrong_samples) < 3:
                        wrong_samples.append((text, gold, pred))
                elif gold == 0 and pred == 1:
                    fp += 1
                    if len(wrong_samples) < 3:
                        wrong_samples.append((text, gold, pred))
                else:
                    tn += 1

            if step % LOG_INTERVAL == 0:
                print(f"  已推理 {min(start + BATCH_SIZE, len(texts))}/{len(texts)}，"
                      f"当前准确率 {correct / total:.4f}")

    # ---------- 4. 结果 ----------
    acc = correct / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall_pos = tp / (tp + fn) if (tp + fn) else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) else 0.0

    print("\n================ 测试集评估结果 ================")
    print(f"模型参数：{ckpt_path}（第 {last_epoch} 轮）")
    print(f"样本总数：{total}")
    print(f"准确率  ：{acc:.4f}（{correct}/{total}）")
    print(f"正类({LABEL_NAMES[1]})  precision={precision:.4f}  recall={recall_pos:.4f}")
    print(f"负类({LABEL_NAMES[0]})  recall={recall_neg:.4f}")
    print(f"混淆矩阵：TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    print("===============================================")

    if wrong_samples:
        print("\n部分错例（供人工检查）：")
        for text, gold, pred in wrong_samples:
            snippet = text.replace("\n", " ")[:60]
            print(f"  真实={LABEL_NAMES[gold]} 预测={LABEL_NAMES[pred]} | {snippet}...")

    # ---------- 5. 交互式单句预测 ----------
    predict_loop(model)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # 直接预测命令行传入的句子：python test.py "这家酒店不错"
        sentence = " ".join(sys.argv[1:]).strip()
        mdl, path, ep = build_model()
        lbl, conf, ps = predict(sentence, mdl)
        print(f"模型：{path}（第 {ep} 轮）")
        print(f"句子：{sentence}")
        print(f"判断：{lbl}（置信度 {conf:.2%}，negative={ps[0]:.2%} / positive={ps[1]:.2%}）")
    else:
        main()