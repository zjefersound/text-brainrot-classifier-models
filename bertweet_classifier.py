# -*- coding: utf-8 -*-
"""
BERTweet CLASSIFIER — Versão Local COMPLETA
Inclui:
- Log de execução (.log)
- Salvamento automático do melhor modelo
- Métricas completas
- Relatório final com colunas: post_id, y_pred, y_true, probability
- Matriz de confusão
"""

import os
import time
import logging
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
    classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import torch.nn.functional as F

# =====================================================================
# 📁 Diretórios
# =====================================================================

OUTPUT_DIR = "./bertweet-output"
MODEL_DIR = f"{OUTPUT_DIR}/best-model"
REPORT_DIR = f"{OUTPUT_DIR}/reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# =====================================================================
# 📝 Logger (.log file)
# =====================================================================

log_file = f"{OUTPUT_DIR}/train.log"
logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

def log(msg):
    logging.info(msg)
    print(msg)

# =====================================================================
# ⏱ controle de tempo
# =====================================================================

def log_time(start, message):
    elapsed = time.time() - start
    log(f"⏱️  {message}: {elapsed:.2f} s")
    return time.time()

# =====================================================================
# 🚀 Início
# =====================================================================

global_start = time.time()
log("=" * 80)
log("🚀 INICIANDO TREINAMENTO BERTWEET CLASSIFIER")
log("=" * 80)

device = "cuda" if torch.cuda.is_available() else "cpu"
log(f"➡️ Dispositivo: {device}")
if device == "cuda":
    log(f"➡️ GPU: {torch.cuda.get_device_name(0)}")
t = time.time()

# =====================================================================
# 📥 1. Carregar datasets
# =====================================================================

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
    df_r = pd.read_csv(real_path)
    df_b = pd.read_csv(brainrot_path)
    df_r["label"] = 0
    df_b["label"] = 1
    return pd.concat([df_r, df_b], ignore_index=True)

log("📥 Carregando datasets...")
df_train = load_and_label(files["train"]["real"], files["train"]["brainrot"])
df_val   = load_and_label(files["validation"]["real"], files["validation"]["brainrot"])
df_test  = load_and_label(files["test"]["real"], files["test"]["brainrot"])
log(f"Train: {df_train.shape} | Val: {df_val.shape} | Test: {df_test.shape}")

t = log_time(t, "Carregamento dos datasets")

# =====================================================================
# 2. full_text
# =====================================================================

def combine_text(row):
    return str(row.get("post_title", ""))

log("📝 Construindo full_text...")
df_train["full_text"] = df_train.apply(combine_text, axis=1)
df_val["full_text"] = df_val.apply(combine_text, axis=1)
df_test["full_text"] = df_test.apply(combine_text, axis=1)

t = log_time(t, "Geração do full_text")

# =====================================================================
# 3. Tokenizer – BERTweet
# =====================================================================

MODEL_NAME = "vinai/bertweet-base"
log(f"🔧 Carregando tokenizer {MODEL_NAME}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
tokenizer.model_max_length = 128

def tokenize_batch(batch):
    return tokenizer(
        batch["full_text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

log("🔄 Tokenizando...")

train_ds = Dataset.from_pandas(df_train[["full_text", "label"]]).map(tokenize_batch, batched=True)
val_ds   = Dataset.from_pandas(df_val[["full_text", "label"]]).map(tokenize_batch, batched=True)
test_ds  = Dataset.from_pandas(df_test[["full_text", "label"]]).map(tokenize_batch, batched=True)

train_ds = train_ds.remove_columns(["full_text"]).with_format("torch")
val_ds   = val_ds.remove_columns(["full_text"]).with_format("torch")
test_ds  = test_ds.remove_columns(["full_text"]).with_format("torch")

t = log_time(t, "Tokenização")

# =====================================================================
# 4. Modelo BERTweet
# =====================================================================

log("🧠 Carregando modelo BERTweet...")
id2label = {0: "real", 1: "brainrot"}
label2id = {"real": 0, "brainrot": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)

t = log_time(t, "Carregamento do modelo")

# =====================================================================
# 5. Métricas
# =====================================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }

# =====================================================================
# 6. TrainingArguments — salvando melhor modelo
# =====================================================================

log("⚙️ Configurando treinamento...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,         # mantém só o melhor
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    num_train_epochs=6,
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    fp16=torch.cuda.is_available(),
    weight_decay=0.01,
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

# =====================================================================
# 7. Treinar
# =====================================================================

log("🚀 Iniciando treino...")
trainer.train()
t = log_time(t, "Treinamento concluído")

# Salvar melhor modelo
trainer.model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
log(f"✔ Melhor modelo salvo em: {MODEL_DIR}")

# =====================================================================
# 8. Avaliação final
# =====================================================================

log("📈 Avaliando no conjunto de teste...")
pred_output = trainer.predict(test_ds)

logits = pred_output.predictions
probs = F.softmax(torch.tensor(logits), dim=1).numpy()
y_pred = np.argmax(probs, axis=1)
y_true = df_test["label"].values
prob_max = probs.max(axis=1)

t = log_time(t, "Avaliação final")

# =====================================================================
# 9. Relatório final CSV
# =====================================================================

report = pd.DataFrame({
    "post_id": df_test["post_id"],
    "y_pred": y_pred,
    "y_true": y_true,
    "probability": (prob_max * 100).round(2),
})

report_path = f"{REPORT_DIR}/bertweet_report.csv"
report.to_csv(report_path, index=False)

log(f"📄 Relatório salvo em: {report_path}")
t = log_time(t, "Relatório gerado")

# =====================================================================
# 10. Classification report
# =====================================================================

log("\n📊 CLASSIFICATION REPORT:")
log(classification_report(y_true, y_pred, target_names=["real", "brainrot"]))

# =====================================================================
# 11. Matriz de confusão
# =====================================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    cmap="Blues",
    fmt="d",
    xticklabels=["real", "brainrot"],
    yticklabels=["real", "brainrot"],
)
plt.title("Matriz de Confusão — BERTweet")
plt.xlabel("Predito")
plt.ylabel("Real")

cm_path = f"{REPORT_DIR}/confusion_matrix.png"
plt.savefig(cm_path, bbox_inches="tight")
plt.close()

log(f"🖼 Matriz de confusão salva em: {cm_path}")

# =====================================================================
# 12. Tempo total
# =====================================================================

total = time.time() - global_start
log(f"\n⏳ Tempo total: {round(total, 2)}s")
log("🎉 FIM! Tudo executado com sucesso!")
