# -*- coding: utf-8 -*-
"""
BERT CLASSIFIER 2 — Versão Local Melhorada (GPU + Relatório + Matriz Confusão)
"""

import os
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline,
)

os.makedirs("./bert-brainrot", exist_ok=True)

# ============================================================
# LOGS INICIAIS
# ============================================================

print("=" * 80)
print("🚀 INICIANDO TREINAMENTO BERT CLASSIFIER 2 (LOCAL)")
print("=" * 80)

print("\n🔍 Verificando dispositivo...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"➡️  Usando dispositivo: {device}")

if device == "cuda":
    print(f"➡️  GPU detectada: {torch.cuda.get_device_name(0)}")
    print(f"➡️  Memória Total: {round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)} GB")
print("-" * 80)

# ============================================================
# 1) CARREGAR DATASETS
# ============================================================

BASE = "./dataset_v4"

files = {
    "train": {
        "real": f"{BASE}/train/dataset_train_real.csv",
        "brainrot": f"{BASE}/train/dataset_train_brainrot.csv",
    },
    "validation": {
        "real": f"{BASE}/validation/dataset_validation_real.csv",
        "brainrot": f"{BASE}/validation/dataset_validation_brainrot.csv",
    },
    "test": {
        "real": f"{BASE}/test/dataset_test_real.csv",
        "brainrot": f"{BASE}/test/dataset_test_brainrot.csv",
    },
}

def load_and_label(real_path, brainrot_path):
    df_real = pd.read_csv(real_path)
    df_fake = pd.read_csv(brainrot_path)

    print(f"📥 Carregando: {real_path} ({df_real.shape[0]} linhas)")
    print(f"📥 Carregando: {brainrot_path} ({df_fake.shape[0]} linhas)")

    df_real["label"] = 0
    df_fake["label"] = 1

    df = pd.concat([df_real, df_fake], ignore_index=True)
    print(f"➡️  Dataset combinado: {df.shape}\n")
    return df

df_train = load_and_label(files["train"]["real"], files["train"]["brainrot"])
df_val   = load_and_label(files["validation"]["real"], files["validation"]["brainrot"])
df_test  = load_and_label(files["test"]["real"], files["test"]["brainrot"])

print("-" * 80)
print("📊 Resumo dos datasets:")
print(f"Train: {df_train.shape}")
print(f"Validation: {df_val.shape}")
print(f"Test: {df_test.shape}")
print("-" * 80)

# ============================================================
# 2) FULL TEXT
# ============================================================

def combine_text(row):
    return f"{row['username']} {row['name']} {row['post_desc']}"

print("\n📝 Gerando coluna 'full_text'...")
df_train["full_text"] = df_train.apply(combine_text, axis=1)
df_val["full_text"] = df_val.apply(combine_text, axis=1)
df_test["full_text"] = df_test.apply(combine_text, axis=1)

print("➡️  Exemplo de texto:", df_train["full_text"].iloc[0][:200], "...\n")

# ============================================================
# 3) TOKENIZAÇÃO
# ============================================================

MODEL_NAME = "distilbert-base-uncased"
print(f"🔧 Carregando tokenizer do modelo {MODEL_NAME}...\n")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_batch(batch):
    return tokenizer(
        batch["full_text"],
        padding="max_length",
        truncation=True,
        max_length=64,
    )

print("🔄 Tokenizando datasets...")
train_ds = Dataset.from_pandas(df_train[["full_text", "label"]]).map(tokenize_batch, batched=True)
val_ds   = Dataset.from_pandas(df_val[["full_text", "label"]]).map(tokenize_batch, batched=True)
test_ds  = Dataset.from_pandas(df_test[["full_text", "label"]]).map(tokenize_batch, batched=True)

train_ds = train_ds.remove_columns(["full_text"]).with_format("torch")
val_ds   = val_ds.remove_columns(["full_text"]).with_format("torch")
test_ds  = test_ds.remove_columns(["full_text"]).with_format("torch")

print("✔ Tokenização concluída")
print("-" * 80)

# ============================================================
# 4) MODELO
# ============================================================

print(f"\n🧠 Carregando modelo {MODEL_NAME}...")
id2label = {0: "real", 1: "brainrot"}
label2id = {"real": 0, "brainrot": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)
print("✔ Modelo carregado\n")

# ============================================================
# MÉTRICAS
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = torch.argmax(torch.tensor(logits), dim=1).numpy()
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    return {"accuracy": acc, "f1": f1}

# ============================================================
# 5) TREINAMENTO
# ============================================================

print("⚙️ Preparando treinamento...")

training_args = TrainingArguments(
    output_dir="./bert-brainrot",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=8,
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    weight_decay=0.01,
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available(),
    logging_steps=20,
    logging_strategy="steps",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorWithPadding(tokenizer),
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

print("\n🚀 Iniciando treino...\n")
trainer.train()
print("\n🏁 Treino finalizado!\n")

# ============================================================
# 6) AVALIAÇÃO FINAL
# ============================================================

print("\n📈 Avaliando no dataset de TESTE...")
metrics = trainer.evaluate(test_ds)
print(metrics)

# ============================================================
# 7) RELATÓRIO FINAL DO TESTE
# ============================================================

print("\n🧪 Gerando previsões no conjunto de teste...")

clf = pipeline(
    "text-classification",
    model=trainer.model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1,
    top_k=None,
)

preds = []
probs = []

for x in tqdm(df_test["full_text"], desc="Inferindo"):
    res = clf(x)

    # garantir formato lista
    if not isinstance(res, list):
        res = [res]

    # pegar a classe com maior score
    best = max(res, key=lambda d: d["score"])

    label = best["label"]
    score = float(best["score"])

    preds.append(0 if label == "real" else 1)
    probs.append(round(score * 100, 2))

df_report = pd.DataFrame({
    "post_id": df_test["post_id"],
    "classe_real": df_test["label"],
    "classe_predita": preds,
    "probabilidade_%": probs,
})

report_path = "./bert-brainrot/test_report.csv"
df_report.to_csv(report_path, index=False)

print(f"📄 Relatório salvo em: {report_path}")

# ============================================================
# 8) MATRIZ DE CONFUSÃO
# ============================================================

print("\n📊 Gerando matriz de confusão...")

cm = confusion_matrix(df_test["label"], preds)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["real", "brainrot"],
            yticklabels=["real", "brainrot"])
plt.title("Matriz de Confusão - Teste")
plt.ylabel("Classe Real")
plt.xlabel("Classe Predita")

cm_path = "./bert-brainrot/confusion_matrix.png"
plt.savefig(cm_path)
plt.close()

print(f"🖼 Matriz de confusão salva em: {cm_path}")

print("\n🎉 FIM! Tudo concluído com sucesso!")
