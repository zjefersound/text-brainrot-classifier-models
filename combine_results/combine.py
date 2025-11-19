import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
# =========================================================
# 1) Carregar arquivos
# =========================================================

df_img = pd.read_csv("predictions.csv")
df_txt = pd.read_csv("bertweet_report.csv")

# =========================================================
# 2) Normalizar post_id
# =========================================================

def clean_post_id(pid):
    if isinstance(pid, str):
        return (
            pid.replace(".jpeg", "")
               .replace(".jpg", "")
               .replace(".png", "")
               .replace(".webp", "")
               .replace(".gif", "")
        )
    return pid

df_img["post_id"] = df_img["post_id"].apply(clean_post_id)

df_img["post_id"] = df_img["post_id"].astype(str)
df_txt["post_id"] = df_txt["post_id"].astype(str)

# =========================================================
# 3) Merge
# =========================================================

df = df_img.merge(df_txt, on="post_id", suffixes=("_img", "_txt"))

# =========================================================
# 4) Função de ensemble — winner by confidence
# =========================================================

def choose_by_confidence(row):
    """
    Decide a classe final baseada na MAIOR probabilidade associada à classe prevista.
    """
    prob_img = row["probability_img"]
    prob_txt = row["probability_txt"]

    if prob_img >= prob_txt:
        return row["y_pred_img"]     # modelo de imagem vence
    else:
        return row["y_pred_txt"]     # modelo de texto vence

def combination_strategy(row):
    # Se os dois modelos concordam, não precisa somar nada
    if row["y_pred_img"] == row["y_pred_txt"]:
        return row["y_pred_img"]

    # modelo de imagem erra menos em dizer que real é brainrot
    # if row["y_pred_img"] == 0:
    #     return row["y_pred_img"]

    # Média: 
    # Precisamos ter uma métrica uniforme de 0 a 1:
    # Utilizaremos uma taxa de real (real_rate). 0 é brainrot e 1 é real
    # Tendo o real_rate para cada modelo, faremos a media simples: (real_rate_img + real_rate_txt)/2 
    # A linha de corte será 0.5
    
    # Está em porcentagem. Ex: 99.99. Convertendo para escala 0 a 1 
    probability_txt = float(row["probability_txt"]) / 100
    probability_img = float(row["probability_img"])

    real_rate_img = probability_img if int(row["y_pred_img"]) == 1 else 1 - probability_img
    real_rate_txt = probability_txt if int(row["y_pred_txt"]) == 1 else 1 - probability_txt
    real_rate_avg = float(real_rate_img + real_rate_txt) / 2
    
    pred_by_rate = 0
    if real_rate_avg > 0.5:
        pred_by_rate = 1

    y_true = row["y_true_img"]
    return pred_by_rate

# y_true igual entre planilhas
df["y_true"] = df["y_true_img"]

df["y_pred_final"] = df.apply(combination_strategy, axis=1)

# probabilidade final = probabilidade do modelo escolhido
def final_prob(row):
    if row["probability_img"] >= row["probability_txt"]:
        return row["probability_img"]
    else:
        return row["probability_txt"]

df["final_probability"] = df.apply(final_prob, axis=1)

# =========================================================
# 5) Salvar CSV final
# =========================================================

df_out = df[[
    "post_id",
    "y_pred_final",
    "y_true",
    "final_probability",
    "y_pred_img",
    "probability_img",
    "y_pred_txt",
    "probability_txt",
]]

df_out.to_csv("combined_results.csv", index=False)
print("📄 combined_results.csv gerado com sucesso!")

# =========================================================
# 6) Relatório final
# =========================================================

y_true = df["y_true"]
y_pred = df["y_pred_final"]

print("\n===================== RELATÓRIO FINAL =====================")
print("Acurácia:", accuracy_score(y_true, y_pred))
print("Precisão:", precision_score(y_true, y_pred, zero_division=0))
print("Recall:", recall_score(y_true, y_pred, zero_division=0))
print("F1:", f1_score(y_true, y_pred, zero_division=0))

REPORT_DIR = f"./report"

os.makedirs(REPORT_DIR, exist_ok=True)

cm = confusion_matrix(df["y_true"], df["y_pred_final"])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["real", "brainrot"],
            yticklabels=["real", "brainrot"])
plt.title("Matriz de Confusão - Teste")
plt.ylabel("Classe Real")
plt.xlabel("Classe Predita")
cm_path = f"{REPORT_DIR}/confusion_matrix.png"
plt.savefig(cm_path)
plt.close()
print(f"🖼 Matriz de confusão salva em: {cm_path}")

print("\nCLASSIFICATION REPORT:\n")
print(classification_report(y_true, y_pred, target_names=["real", "brainrot"]))
print("============================================================")
