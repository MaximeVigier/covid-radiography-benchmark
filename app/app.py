"""Démo Streamlit — Classification de radiographies thoraciques COVID-19.

Version légère pour déploiement public : s'appuie uniquement sur les résultats
déjà calculés et versionnés dans le dépôt (results/metrics, results/figures) —
aucun modèle .keras n'est chargé (trop volumineux pour un dépôt public / le
tier gratuit de Streamlit Community Cloud). Les prédictions y sont donc figées,
pas recalculées à la volée.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

st.set_page_config(page_title="Radiographies thoraciques — benchmark ML vs DL", layout="wide")

st.title("🫁 Classification de radiographies thoraciques — benchmark ML vs Deep Learning")
st.caption(
    "Projet de certification Data Scientist (Liora / Mines Paris-PSL, 2026) — "
    "[dépôt GitHub](https://github.com/MaximeVigier/covid-radiography-benchmark)"
)

st.markdown(
    """
Comparaison systématique de **plus de 30 configurations de modèles**, du classifieur trivial
au CNN profond, sur la classification en 4 classes (COVID-19, opacité pulmonaire, pneumonie
virale, sain) de radiographies thoraciques (**n = 2 084 images en test**).

Cette démo est une lecture interactive des résultats déjà calculés et archivés dans le dépôt
(`results/metrics/*.json`) — les prédictions ne sont pas recalculées ici.
"""
)


@st.cache_data
def load_recap():
    df = pd.read_csv(METRICS_DIR / "model_comparison_recap_final.csv")
    return df


@st.cache_data
def load_model_json(name: str):
    path = METRICS_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


recap = load_recap()

# --------------------------------------------------------------------------- #
# Tableau récapitulatif
# --------------------------------------------------------------------------- #
st.header("📊 Tableau comparatif — tous les modèles")
st.dataframe(
    recap.sort_values("f1_macro", ascending=False).reset_index(drop=True),
    use_container_width=True,
    height=460,
)

st.markdown(
    """
**Deux enseignements principaux :**
1. Un **CNN construit à la main égale un DenseNet pré-entraîné** sur cette tâche — le transfer
   learning n'apporte rien ici, les radiographies sont trop éloignées d'ImageNet.
2. Les **descripteurs manuels s'effondrent** (macro-F1 0,45–0,61) : le rappel COVID du meilleur
   SVM chute à 0,06 malgré 0,62 d'accuracy — le piège classique de l'accuracy sur classes
   déséquilibrées.
"""
)

# --------------------------------------------------------------------------- #
# Étude d'ablation profondeur CNN
# --------------------------------------------------------------------------- #
st.header("🔬 Étude d'ablation — profondeur du CNN from scratch")

ablation_models = [
    ("cnn_1_niveaux", "1 bloc"),
    ("cnn_2_niveaux", "2 blocs"),
    ("cnn_3_niveaux", "3 blocs"),
    ("cnn_4_niveaux", "4 blocs"),
    ("cnn_5_niveaux", "5 blocs"),
    ("cnn_6_niveaux", "6 blocs"),
]

rows = []
for fname, label in ablation_models:
    d = load_model_json(fname)
    if d is None:
        continue
    t = d["test"]
    yt, yp = t["y_true"], t["y_pred"]
    cn = d["class_names"]
    if isinstance(yt[0], int):
        yt = [cn[i] for i in yt]
        yp = [cn[i] for i in yp]
    rows.append(
        {
            "Profondeur": label,
            "Accuracy": round(accuracy_score(yt, yp), 3),
            "Macro-F1": round(f1_score(yt, yp, average="macro"), 3),
        }
    )

if rows:
    ablation_df = pd.DataFrame(rows)
    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(ablation_df["Profondeur"], ablation_df["Accuracy"], marker="o", label="Accuracy")
        ax.plot(ablation_df["Profondeur"], ablation_df["Macro-F1"], marker="o", label="Macro-F1")
        ax.set_ylim(0.6, 1.0)
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
    with col2:
        st.dataframe(ablation_df, hide_index=True, use_container_width=True)
    st.caption(
        "Le gain sature à 4-5 blocs ; au-delà le sur-apprentissage augmente sans gain en test "
        "(cf. colonne overfitting du tableau récapitulatif)."
    )

# --------------------------------------------------------------------------- #
# Biais de source
# --------------------------------------------------------------------------- #
st.header("⚠️ Biais de source — la limite honnête du dataset")
st.markdown(
    """
Les images COVID proviennent de **quatre sources distinctes** (Eurorad, GitHub, PadChest, SIRM).
Le rappel COVID d'un même modèle varie fortement selon la source d'origine de l'image — signe
qu'une partie du signal appris tient à la provenance plutôt qu'à la pathologie.
"""
)
bias_path = METRICS_DIR / "source_bias_covid_recall.csv"
if bias_path.exists():
    bias_df = pd.read_csv(bias_path)
    st.dataframe(bias_df, use_container_width=True, hide_index=True)

fig_bias = FIGURES_DIR / "source_bias_covid_recall.png"
if fig_bias.exists():
    st.image(str(fig_bias), caption="Rappel COVID par source d'image et par modèle")

fig_gradcam = FIGURES_DIR / "gradcam_planche.png"
if fig_gradcam.exists():
    st.image(
        str(fig_gradcam),
        caption="Cartes Grad-CAM — certaines activations se situent en périphérie du champ "
        "pulmonaire sur les cas mal classés, cohérent avec l'hypothèse de biais de source.",
    )

st.warning(
    "Conséquence : ces performances ne sont pas transposables telles quelles à un usage "
    "clinique sans validation externe sur une cohorte indépendante."
)

# --------------------------------------------------------------------------- #
# Détail par modèle — matrice de confusion + rapport
# --------------------------------------------------------------------------- #
st.header("🔍 Détail par modèle")

available = {
    "DenseNet (transfer learning)": "densenet",
    "VGG16 (transfer learning)": "vgg16",
    "InceptionV3 (transfer learning)": "inceptionv3",
    "CNN from scratch — 5 blocs": "cnn_5_niveaux",
    "CNN from scratch — 4 blocs (tuned)": "cnn_4_niveaux_tuned",
    "SVM (pondéré)": "svm_weighted",
    "SVM": "svm_normal",
    "Random Forest": "rforrest",
}

choice = st.selectbox("Choisir un modèle", list(available.keys()))
data = load_model_json(available[choice])

if data:
    t = data["test"]
    cn = data["class_names"]
    yt, yp = t["y_true"], t["y_pred"]
    if isinstance(yt[0], int):
        yt = [cn[i] for i in yt]
        yp = [cn[i] for i in yp]

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Accuracy (test)", f"{accuracy_score(yt, yp):.3f}")
        st.metric("Macro-F1 (test)", f"{f1_score(yt, yp, average='macro'):.3f}")
        report = classification_report(yt, yp, output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
    with c2:
        cm = confusion_matrix(yt, yp, labels=cn)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=cn, yticklabels=cn, cmap="Blues", ax=ax)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        st.pyplot(fig)
else:
    st.info("Résultats non disponibles pour ce modèle dans ce dépôt.")

st.markdown("---")
st.markdown(
    "Méthode complète, contribution personnelle détaillée et instructions de reproduction : "
    "voir le [README du dépôt](https://github.com/MaximeVigier/covid-radiography-benchmark#readme)."
)
