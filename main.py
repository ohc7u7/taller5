# ============================================================
# IMPORTACIONES Y CONFIGURACIÓN INICIAL
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
plt.style.use("default")


# ============================================================
# 1. CARGA DE DATOS Y CREACIÓN DE ETIQUETA BINARIA
# ============================================================
digits = load_digits()
X = digits.data
y_multiclase = digits.target
imagenes = digits.images

digito_objetivo = 5
y_binario = y_multiclase == digito_objetivo

print(f"Observaciones: {X.shape[0]:,}")
print(f"Variables por imagen: {X.shape[1]}")
print(f"Cantidad de imágenes que son {digito_objetivo}: {y_binario.sum():,}")
print(f"Proporción de clase positiva: {y_binario.mean():.3f}")

fig, axes = plt.subplots(2, 5, figsize=(9, 4))
indices_pos = np.where(y_binario)[0][:5]
indices_neg = np.where(~y_binario)[0][:5]
for indice, ax in zip(np.concatenate([indices_pos, indices_neg]), axes.ravel()):
    ax.imshow(imagenes[indice], cmap="gray_r")
    ax.set_title(str(digito_objetivo) if y_binario[indice] else f"no {digito_objetivo}")
    ax.axis("off")
plt.tight_layout()
plt.show()


# ============================================================
# 2. DIVISIÓN DE DATOS (TRAIN / TEST)
# ============================================================
X_train, X_test, y_train, y_test, imagenes_train, imagenes_test = train_test_split(
    X,
    y_binario,
    imagenes,
    test_size=0.25,
    stratify=y_binario,
    random_state=RANDOM_STATE,
)

resumen = pd.DataFrame(
    {
        "filas": [len(X_train), len(X_test)],
        "proporción_positiva": [y_train.mean(), y_test.mean()],
    },
    index=["train", "test"],
)
display(resumen)


# ============================================================
# 3. ENTRENAMIENTO DEL MODELO LINEAL (SGDClassifier)
# ============================================================
clasificador_sgd = Pipeline(
    steps=[
        ("escalamiento", StandardScaler()),
        ("modelo", SGDClassifier(random_state=RANDOM_STATE)),
    ]
)
clasificador_sgd.fit(X_train, y_train)

y_pred_sgd = clasificador_sgd.predict(X_test)
scores_sgd = clasificador_sgd.decision_function(X_test)

print(f"Primeros scores: {np.round(scores_sgd[:10], 2)}")
print(f"Primeras predicciones: {y_pred_sgd[:10]}")


# ============================================================
# 4. MATRIZ DE CONFUSIÓN BINARIA
# ============================================================
cm = confusion_matrix(y_test, y_pred_sgd)
etiquetas = [f"no {digito_objetivo}", str(digito_objetivo)]

cm_df = pd.DataFrame(
    cm,
    index=[f"real_no_{digito_objetivo}", f"real_{digito_objetivo}"],
    columns=[f"pred_no_{digito_objetivo}", f"pred_{digito_objetivo}"],
)
display(cm_df)

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_sgd,
    display_labels=etiquetas,
    cmap="Blues",
    values_format="d",
    ax=ax,
)
ax.set_title(f"Matriz de confusión — detector de {digito_objetivo}")
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"TN: {tn}  FP: {fp}  FN: {fn}  TP: {tp}")


# ============================================================
# 5. ACCURACY, PRECISIÓN, RECALL Y F1-SCORE (SGDClassifier)
# ============================================================
metricas_sgd = pd.DataFrame(
    [
        {
            "accuracy": accuracy_score(y_test, y_pred_sgd),
            "precision": precision_score(y_test, y_pred_sgd, zero_division=0),
            "recall": recall_score(y_test, y_pred_sgd, zero_division=0),
            "f1": f1_score(y_test, y_pred_sgd, zero_division=0),
        }
    ],
    index=["SGDClassifier"],
)
display(metricas_sgd.style.format("{:.3f}"))
print(
    classification_report(
        y_test,
        y_pred_sgd,
        target_names=etiquetas,
        zero_division=0,
    )
)


# ============================================================
# 6. EFECTO DEL UMBRAL DE DECISIÓN (TRADE-OFF PRECISIÓN-RECALL)
# ============================================================
def metricas_para_umbral(threshold):
    y_pred_t = scores_sgd >= threshold
    return {
        "threshold": threshold,
        "positivos_predichos": int(y_pred_t.sum()),
        "precision": precision_score(y_test, y_pred_t, zero_division=0),
        "recall": recall_score(y_test, y_pred_t, zero_division=0),
        "f1": f1_score(y_test, y_pred_t, zero_division=0),
    }

thresholds_a_probar = [-5, -2, 0, 2, 5, 10]
tabla_thresholds = pd.DataFrame([metricas_para_umbral(t) for t in thresholds_a_probar])
display(
    tabla_thresholds.style.format(
        {"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}
    )
)

umbral_recall = -5
umbral_precision = 5

pred_recall = scores_sgd >= umbral_recall
pred_precision = scores_sgd >= umbral_precision

print(f"\nUmbral que prioriza RECALL (threshold={umbral_recall}):")
print(f"  Recall   = {recall_score(y_test, pred_recall, zero_division=0):.3f}")
print(f"  Precisión= {precision_score(y_test, pred_recall, zero_division=0):.3f}")
print(f"  FP       = {confusion_matrix(y_test, pred_recall).ravel()[1]}")

print(f"\nUmbral que prioriza PRECISIÓN (threshold={umbral_precision}):")
print(f"  Precisión= {precision_score(y_test, pred_precision, zero_division=0):.3f}")
print(f"  Recall   = {recall_score(y_test, pred_precision, zero_division=0):.3f}")
print(f"  FN       = {confusion_matrix(y_test, pred_precision).ravel()[2]}")


# ============================================================
# 7. CURVA PRECISION-RECALL Y UMBRAL ÓPTIMO (F1)
# ============================================================
precisions, recalls, pr_thresholds = precision_recall_curve(y_test, scores_sgd)
average_precision = average_precision_score(y_test, scores_sgd)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(recalls, precisions, color="#4C78A8")
ax.set_title(f"Curva Precision-Recall — SGD (AP={average_precision:.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precisión")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

p_t = precisions[:-1]
r_t = recalls[:-1]
f1_t = 2 * p_t * r_t / (p_t + r_t + 1e-12)
mejor_idx = int(np.nanargmax(f1_t))
threshold_f1 = float(pr_thresholds[mejor_idx])

print(f"Threshold que maximiza F1 (test): {threshold_f1:.3f}")
print(f"  Precisión: {p_t[mejor_idx]:.3f}")
print(f"  Recall:    {r_t[mejor_idx]:.3f}")
print(f"  F1:        {f1_t[mejor_idx]:.3f}")


# ============================================================
# 8. CURVA ROC Y AUC (SGDClassifier)
# ============================================================
fpr_sgd, tpr_sgd, _ = roc_curve(y_test, scores_sgd)
auc_sgd = roc_auc_score(y_test, scores_sgd)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(fpr_sgd, tpr_sgd, label=f"SGDClassifier (AUC={auc_sgd:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="azar")
ax.set_title("Curva ROC — SGDClassifier")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate / Recall")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 9. COMPARACIÓN SGD VS RANDOM FOREST
# ============================================================
random_forest = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
random_forest.fit(X_train, y_train)

y_pred_rf = random_forest.predict(X_test)
scores_rf = random_forest.predict_proba(X_test)[:, 1]

comparacion = pd.DataFrame(
    [
        {
            "modelo": "SGDClassifier",
            "accuracy": accuracy_score(y_test, y_pred_sgd),
            "precision": precision_score(y_test, y_pred_sgd, zero_division=0),
            "recall": recall_score(y_test, y_pred_sgd, zero_division=0),
            "f1": f1_score(y_test, y_pred_sgd, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores_sgd),
            "average_precision": average_precision_score(y_test, scores_sgd),
        },
        {
            "modelo": "RandomForestClassifier",
            "accuracy": accuracy_score(y_test, y_pred_rf),
            "precision": precision_score(y_test, y_pred_rf, zero_division=0),
            "recall": recall_score(y_test, y_pred_rf, zero_division=0),
            "f1": f1_score(y_test, y_pred_rf, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores_rf),
            "average_precision": average_precision_score(y_test, scores_rf),
        },
    ]
).set_index("modelo")

display(comparacion.style.format("{:.3f}"))

fpr_rf, tpr_rf, _ = roc_curve(y_test, scores_rf)
precisions_rf, recalls_rf, _ = precision_recall_curve(y_test, scores_rf)
ap_rf = average_precision_score(y_test, scores_rf)
precisions_sgd, recalls_sgd, _ = precision_recall_curve(y_test, scores_sgd)
ap_sgd = average_precision_score(y_test, scores_sgd)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(fpr_sgd, tpr_sgd, label=f"SGD (AUC={auc_sgd:.3f})")
axes[0].plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={roc_auc_score(y_test, scores_rf):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", label="azar")
axes[0].set_title("Comparación — Curvas ROC")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate / Recall")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(recalls_sgd, precisions_sgd, label=f"SGD (AP={ap_sgd:.3f})")
axes[1].plot(recalls_rf, precisions_rf, label=f"Random Forest (AP={ap_rf:.3f})")
axes[1].set_title("Comparación — Curvas Precision-Recall")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precisión")
axes[1].set_xlim(0, 1.02)
axes[1].set_ylim(0, 1.02)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ============================================================
# 10. ACTIVIDAD: CAMBIO DE DÍGITO OBJETIVO (3 y 8)
# ============================================================
for digito_alt in [3, 8]:
    y_alt = y_multiclase == digito_alt
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_alt, test_size=0.25, stratify=y_alt, random_state=RANDOM_STATE
    )
    pipe_alt = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("sgd", SGDClassifier(random_state=RANDOM_STATE)),
        ]
    )
    pipe_alt.fit(X_tr, y_tr)
    y_pred_alt = pipe_alt.predict(X_te)
    scores_alt = pipe_alt.decision_function(X_te)

    print(f"\n--- Dígito objetivo: {digito_alt} ---")
    print(f"  Proporción positiva: {y_alt.mean():.3f}")
    print(f"  Accuracy : {accuracy_score(y_te, y_pred_alt):.3f}")
    print(f"  Precision: {precision_score(y_te, y_pred_alt, zero_division=0):.3f}")
    print(f"  Recall   : {recall_score(y_te, y_pred_alt, zero_division=0):.3f}")
    print(f"  F1       : {f1_score(y_te, y_pred_alt, zero_division=0):.3f}")
    print(f"  ROC AUC  : {roc_auc_score(y_te, scores_alt):.3f}")