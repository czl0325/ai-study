from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset
model_name = "google-bert/bert-base-chinese"
# 下载并加载模型和分词器
# model = AutoModel.from_pretrained(model_name)
# AutoTokenizer.from_pretrained(model_name)
# print(model)
ds = load_dataset("lansinuote/ChnSentiCorp")
ds.save_to_disk("./data/ChnSentiCorp")
print(ds["train"][:10])