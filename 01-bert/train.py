import os
import time

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
from datasets import Dataset, DatasetDict, load_from_disk
from torch.utils.data import DataLoader
# print(torch.__version__)
# print(torch.backends.mps.is_available())

EPOCH = 3

#定义设备信息
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(DEVICE)

#加载预训练模型
pretrained = BertModel.from_pretrained("google-bert/bert-base-chinese", local_files_only=True).to(DEVICE)
token = BertTokenizer.from_pretrained("google-bert/bert-base-chinese", local_files_only=True)
dataset = load_from_disk("./data/ChnSentiCorp")
#load_from_disk 的返回类型标注是 DatasetDict | Dataset，先断言窄化类型，IDE 就不会再提示 list|Dataset
assert isinstance(dataset, DatasetDict)
train_dataset: Dataset = dataset["train"]

#将传入的字符串进行编码
def collate_fn(data):
    sent = [i["text"] for i in data]
    label = [i["label"] for i in data]
    #编码
    data = token(
        sent,
        # 当句子长度大于max_length(上限是model_max_length)时，截断
        truncation=True,
        max_length=512,
        # 动态补齐到本批次最长长度（max_length 只负责截断），比固定 512 省显存也更快
        padding="longest",
        # 可取值为tf,pt,np,默认为list
        return_tensors="pt",
        # 返回序列长度
        return_length=True
    )
    input_ids = data["input_ids"]
    attention_mask = data["attention_mask"]
    token_type_ids = data["token_type_ids"]
    label = torch.LongTensor(label)
    return input_ids, attention_mask, token_type_ids, label

train_loader = DataLoader(
    dataset=train_dataset,
    #训练批次
    batch_size=90,
    #打乱数据集
    shuffle=True,
    #舍弃最后一个批次的数据，防止形状出错
    drop_last=True,
    #对加载的数据进行编码
    collate_fn=collate_fn)


# ======================= 分类模型：BERT 主干 + 线性分类头 =======================
class SentimentClassifier(nn.Module):
    """freeze_bert=True 时冻结预训练主干，只训练新增的分类头（增量训练）。"""

    def __init__(self, bert: BertModel, num_classes: int = 2,
                 dropout: float = 0.3, freeze_bert: bool = True):
        super().__init__()
        self.bert = bert
        self.freeze_bert = freeze_bert
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            self.bert.eval()          # 冻结后固定用推理模式（关掉 BERT 内部的 dropout）
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids):
        if self.freeze_bert:
            # 不建计算图 -> 不存激活 -> 显存/内存占用大幅下降，也不会回传梯度
            with torch.no_grad():
                out = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
        else:
            out = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        # pooler_output 是 [CLS] 位置再经过一层全连接 + tanh 的句向量，维度 768
        return self.classifier(self.dropout(out.pooler_output))


FREEZE_BERT = True
model = SentimentClassifier(pretrained, freeze_bert=FREEZE_BERT).to(DEVICE)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"可训练参数 {trainable:,} / 总参数 {total:,}（{trainable / total:.2%}）")

# ======================= 损失函数与优化器 =======================
criterion = nn.CrossEntropyLoss()
# 只训练分类头时可以用大一些的学习率；想全量微调就把 FREEZE_BERT 改 False 并调回 5e-5
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3,
    weight_decay=0.01,
)

LOG_INTERVAL = 20      # 每 20 个批次打印一次
SAVE_DIR = "./checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)


def mps_mem_info() -> str:
    """返回 MPS 显存（统一内存）占用字符串，非 mps 设备返回空串。"""
    if DEVICE.type != "mps":
        return ""
    try:
        # current: PyTorch 自己分配的张量；driver: Metal 向系统申请的总量
        cur = torch.mps.current_allocated_memory() / 1024 ** 3
        drv = torch.mps.driver_allocated_memory() / 1024 ** 3
        return f" | MPS {cur:.2f}GB/{drv:.2f}GB"
    except Exception:
        return ""

CKPT_PREFIX = "bert_chinese_epoch"
CKPT_SUFFIX = ".pth"


def find_last_checkpoint(save_dir: str):
    """扫描 save_dir，返回 (已完成的最大轮次, 对应文件路径)；没有则 (0, None)。"""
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


def load_checkpoint(model, optimizer, path):
    """兼容两种格式：纯 state_dict，或 {'model':..., 'optimizer':...} 字典。"""
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
        if optimizer is not None and state.get("optimizer") is not None:
            optimizer.load_state_dict(state["optimizer"])
    else:
        model.load_state_dict(state)


# ======================= 断点续训：有存档就接着跑 =======================
start_epoch, last_ckpt = find_last_checkpoint(SAVE_DIR)
if last_ckpt is not None:
    load_checkpoint(model, optimizer, last_ckpt)
    print(f"检测到 {last_ckpt}（已完成 {start_epoch} 轮），从第 {start_epoch + 1} 轮继续训练")
else:
    print("未发现已保存的参数文件，从头开始训练")

if start_epoch >= EPOCH:
    print(f"已完成 {start_epoch} 轮 >= 目标 {EPOCH} 轮，无需再训练；如需继续请调大 EPOCH")
    raise SystemExit(0)

# ======================= 训练循环 =======================
for epoch in range(start_epoch, EPOCH):
    model.train()
    if FREEZE_BERT:
        model.bert.eval()      # 主干固定推理模式，只让分类头处于训练态

    epoch_start = time.time()
    log_start = epoch_start    # 统计每 LOG_INTERVAL 批的耗时

    # 累计量全部放成张量留在 DEVICE 上，避免每个批次都触发 GPU->CPU 同步
    epoch_loss = torch.zeros((), device=DEVICE)
    epoch_correct = torch.zeros((), device=DEVICE, dtype=torch.long)
    epoch_num = 0

    run_loss = torch.zeros((), device=DEVICE)
    run_correct = torch.zeros((), device=DEVICE, dtype=torch.long)
    run_num = 0

    for step, (input_ids, attention_mask, token_type_ids, label) in enumerate(train_loader, start=1):
        # 数据搬到 mps/cpu
        input_ids = input_ids.to(DEVICE, non_blocking=True)
        attention_mask = attention_mask.to(DEVICE, non_blocking=True)
        token_type_ids = token_type_ids.to(DEVICE, non_blocking=True)
        label = label.to(DEVICE, non_blocking=True)

        # 前向 + 反向 + 更新
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, token_type_ids)   # [batch, 2]
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()

        # 统计：只用 detach 的张量累加，不做 .item()，不打断 GPU 流水线
        with torch.no_grad():
            batch_size_now = label.size(0)
            loss_sum = loss.detach() * batch_size_now          # 按样本数加权
            correct_sum = (logits.detach().argmax(dim=1) == label).sum()

            epoch_loss += loss_sum
            epoch_correct += correct_sum
            epoch_num += batch_size_now
            run_loss += loss_sum
            run_correct += correct_sum
            run_num += batch_size_now

        # 每 LOG_INTERVAL 批才同步一次，同时输出速度与显存
        if step % LOG_INTERVAL == 0:
            cost = time.time() - log_start
            loss_v = (run_loss / run_num).item()
            acc_v = (run_correct / run_num).item()
            print(f"[Epoch {epoch + 1}/{EPOCH}] batch {step}/{len(train_loader)} "
                  f"loss={loss_v:.4f} acc={acc_v:.4f} "
                  f"| {run_num / cost:.0f} 样本/s | 本段 {cost:.1f}s"
                  f"{mps_mem_info()}")
            # 归零用 in-place，避免重新分配张量
            run_loss.zero_()
            run_correct.zero_()
            run_num = 0
            log_start = time.time()

    # 一轮训练结束：保存参数 + 打印本轮汇总
    save_path = os.path.join(SAVE_DIR, f"{CKPT_PREFIX}{epoch + 1}{CKPT_SUFFIX}")
    torch.save(model.state_dict(), save_path)

    total_time = time.time() - epoch_start
    print(f"[Epoch {epoch + 1}/{EPOCH}] 完成 | 用时 {total_time:.1f}s | "
          f"train_loss={(epoch_loss / epoch_num).item():.4f} "
          f"train_acc={(epoch_correct / epoch_num).item():.4f} | "
          f"平均 {epoch_num / total_time:.0f} 样本/s | 已保存 {save_path}"
          f"{mps_mem_info()}")

    # 把上一轮峰值留下的闲置缓存块还给系统，缓解 swap 压力
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
        print(f"  已释放 MPS 缓存 ->{mps_mem_info()}")