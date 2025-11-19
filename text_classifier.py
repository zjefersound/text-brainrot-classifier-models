# -*- coding: utf-8 -*-
"""
BERT CLASSIFIER 2 — Versão Local COMPLETA (GPU + Logs + Relatório + Matriz Confusão)

Inclui:
- Logs de tempo por etapa
- Métricas completas (accuracy, recall, precision, f1)
- Relatório CSV com post_id, real, predito e probabilidade
- Matriz de Confusão PNG
"""

import os
import time
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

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
# FUNÇÃO PARA LOGAR TEMPO
# ============================================================

def log_time(start, message):
    elapsed = time.time() - start
    print(f"⏱️  {message}: {elapsed:.2f} segundos\n")
    return time.time()

# ============================================================
# INÍCIO
# ============================================================

global_start = time.time()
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
t = time.time()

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
    df_real["label"] = 0
    df_fake["label"] = 1
    return pd.concat([df_real, df_fake], ignore_index=True)

print("📥 Carregando datasets...")
df_train = load_and_label(files["train"]["real"], files["train"]["brainrot"])
df_val   = load_and_label(files["validation"]["real"], files["validation"]["brainrot"])
df_test  = load_and_label(files["test"]["real"], files["test"]["brainrot"])

print(f"Train: {df_train.shape}")
print(f"Validation: {df_val.shape}")
print(f"Test: {df_test.shape}")
t = log_time(t, "Carregamento dos datasets concluído")

# ============================================================
# 2) FULL TEXT
# ============================================================

def combine_text(row):
    # return f"{row['username']} {row['name']} {row['post_desc']}"
    return f"{row['post_title']} {row['post_desc']}"

print("📝 Montando textos (full_text)...")
df_train["full_text"] = df_train.apply(combine_text, axis=1)
df_val["full_text"]   = df_val.apply(combine_text, axis=1)
df_test["full_text"]  = df_test.apply(combine_text, axis=1)
t = log_time(t, "Geração do full_text concluída")

# ============================================================
# 3) TOKENIZAÇÃO
# ============================================================

MODEL_NAME = "distilbert-base-uncased"
print(f"🔧 Carregando tokenizer ({MODEL_NAME})...")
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
t = log_time(t, "Tokenização")

# ============================================================
# 4) MODELO
# ============================================================

print(f"🧠 Carregando modelo {MODEL_NAME}...")
id2label = {0: "real", 1: "brainrot"}
label2id = {"real": 0, "brainrot": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)

print("✔ Modelo carregado")
t = log_time(t, "Carregamento do modelo")

# ============================================================
# MÉTRICAS PARA O TRAINER
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
    }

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

print("🚀 Iniciando treinamento...")
trainer.train()
t = log_time(t, "Treinamento concluído")

# ============================================================
# 6) AVALIAÇÃO NO TESTE
# ============================================================

print("\n📈 Avaliando no dataset de TESTE...")
metrics = trainer.evaluate(test_ds)
print(metrics)
t = log_time(t, "Avaliação no Teste")

# ============================================================
# 7) INFERÊNCIA + RELATÓRIO FINAL
# ============================================================

print("\n🧪 Gerando previsões no conjunto de teste...")

clf = pipeline(
    "text-classification",
    model=trainer.model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1,
    top_k=None,
    truncation=True,         # <--- obrigatório
    max_length=64,           # <--- obrigatório
)

preds = []
probs = []

def flatten_predictions(res):
    """
    Achata listas aninhadas do pipeline HuggingFace e retorna apenas dicts.
    Exemplo: [[[{...}, {...}]]] -> [{...}, {...}]
    """
    while isinstance(res, list):
        if len(res) == 0:
            return []
        res = res[0]
    return res

for x in tqdm(df_test["full_text"], desc="Inferindo"):
    raw = clf(x)

    # Achatar estrutura (remove qualquer nível de listas)
    flat = flatten_predictions(raw)

    # Agora garantir que é lista
    if not isinstance(flat, list):
        flat = [flat]

    # Pegar melhor classe
    best = max(flat, key=lambda d: float(d["score"]))

    label = best["label"]
    score = float(best["score"])

    preds.append(0 if label == "real" else 1)
    probs.append(round(score * 100, 2))

# ============================================================
# 8) GERAR RELATÓRIO COMPLETO
# ============================================================

df_report = pd.DataFrame({
    "post_id": df_test["post_id"],
    "classe_real": df_test["label"],
    "classe_predita": preds,
    "probabilidade_%": probs,
})

report_path = "./bert-brainrot/test_report.csv"
df_report.to_csv(report_path, index=False)

print(f"📄 Relatório salvo em: {report_path}")
t = log_time(t, "Relatório final salvo")

# ============================================================
# 9) MÉTRICAS COMPLETAS
# ============================================================

print("\n📊 CLASSIFICATION REPORT COMPLETO:")
print(classification_report(df_test["label"], preds, target_names=["real", "brainrot"]))

# ============================================================
# 10) MATRIZ DE CONFUSÃO
# ============================================================

print("🖼 Gerando matriz de confusão...")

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

# ============================================================
# TEMPO TOTAL
# ============================================================

total_time = time.time() - global_start
print("\n⏳ Tempo TOTAL de execução:", round(total_time, 2), "segundos")
print("\n🎉 FIM! Tudo concluído com sucesso!")
