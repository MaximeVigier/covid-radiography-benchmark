# Classification de radiographies thoraciques : benchmark ML vs deep learning

### [→ Voir la présentation interactive](https://maximevigier.github.io/covid-radiography-benchmark/)

[![Aperçu de la présentation interactive](site/captures/01_accueil.png)](https://maximevigier.github.io/covid-radiography-benchmark/)

*Page web interactive (D3.js) : sources des images, benchmark avec intervalles de confiance, matrices de confusion, analyse du biais de source. Générée depuis le dépôt par [`site/build_data.py`](site/build_data.py).*

Classification en 4 classes (COVID-19, opacité pulmonaire, pneumonie virale, sain) de radiographies
thoraciques, avec comparaison systématique de **plus de 30 configurations de modèles**, du classifieur
trivial au CNN profond.

> Projet réalisé en équipe de 4 dans le cadre de la certification **Data Scientist Liora (ex-DataScientest)
> × Mines Paris-PSL**, 2026. Dépôt d'origine : [cyrilmarat/Liora_Covid](https://github.com/cyrilmarat/Liora_Covid).
> Ce dépôt regroupe **ma contribution personnelle** (détaillée en fin de README), ainsi que les résultats
> consolidés de l'équipe, nécessaires à la lecture du benchmark.

---

## Résultat principal

Sur le jeu de test (**n = 2 084 images**, 4 classes) :

| Modèle | Accuracy | Macro-F1 | Rappel COVID |
|---|---|---|---|
| **DenseNet** (transfer learning) | **0,911** | **0,916** | 0,840 |
| **CNN construit from scratch, 5 blocs** | **0,911** | **0,916** | 0,807 |
| CNN from scratch, 4 blocs | 0,909 | 0,911 | 0,828 |
| VGG16 (transfer learning) | 0,901 | 0,910 | 0,849 |
| InceptionV3 (transfer learning) | 0,881 | 0,885 | 0,780 |
| CNN from scratch, 2 blocs | 0,872 | 0,869 | 0,718 |
| CNN from scratch, 1 bloc | 0,748 | 0,677 | 0,101 |
| SVM sur descripteurs (meilleur ML classique) | 0,617 | 0,452 | 0,059 |
| Random Forest | 0,569 | 0,444 | 0,294 |
| DummyClassifier (référence) | 0,35 | 0,25 | |

Métriques recalculées depuis les prédictions brutes archivées dans [`results/metrics/`](results/metrics/)
(un fichier JSON `y_true` / `y_pred` par modèle), donc reproductibles sans réentraîner.

**Deux enseignements :**

1. **Un CNN construit à la main égale un DenseNet pré-entraîné** sur cette tâche. Le transfer learning
   n'apporte rien ici : les radiographies sont trop éloignées d'ImageNet pour que les features génériques
   dominent, et le jeu est assez grand pour apprendre de zéro.
2. **Les descripteurs manuels s'effondrent** (macro-F1 de 0,45 à 0,61). Le rappel COVID du SVM tombe à 0,06 :
   il ne détecte quasiment aucun cas positif malgré une accuracy de 0,62. C'est le piège classique
   de l'accuracy sur classes déséquilibrées.

## Étude d'ablation sur la profondeur

En faisant varier le nombre de blocs convolutifs à architecture constante :

| Profondeur | 1 bloc | 2 blocs | 3 blocs | 4 blocs | 5 blocs | 6 blocs |
|---|---|---|---|---|---|---|
| Accuracy | 0,748 | 0,872 | 0,905 | 0,909 | **0,911** | 0,905 |
| Macro-F1 | 0,677 | 0,869 | 0,911 | 0,911 | **0,916** | 0,909 |

Le gain sature à 4 ou 5 blocs ; au-delà, le sur-apprentissage augmente (écart F1 train/val +0,08) sans gain
en test. Chaque configuration a été suivie via son écart train/validation, consigné dans
[`results/metrics/model_comparison_recap_final.csv`](results/metrics/model_comparison_recap_final.csv).

## Biais de source : la principale limite du dataset

Les images COVID du dataset proviennent de **quatre sources distinctes** (Eurorad, GitHub, PadChest, SIRM).
En stratifiant le rappel COVID par source, on constate qu'il varie fortement d'une source à l'autre
pour un même modèle ([`results/metrics/source_bias_covid_recall.csv`](results/metrics/source_bias_covid_recall.csv)).

Un modèle peut donc apprendre en partie **la provenance de l'image plutôt que la pathologie** :
différences de contraste, de format, de post-traitement. Les cartes Grad-CAM
([`results/figures/gradcam_planche.png`](results/figures/gradcam_planche.png)) montrent d'ailleurs
des activations en périphérie du champ pulmonaire sur certains cas mal classés.

**Conséquence** : ces performances ne sont pas transposables telles quelles à un usage clinique. Une
validation externe sur une cohorte indépendante et acquise dans les mêmes conditions serait indispensable.

### Vérifications du résultat

En reliant chaque image du test à sa source d'origine (fichiers de métadonnées du dataset) :

- **Les classes sont confondues avec les sources.** Aucune source ne fournit à la fois des cas COVID
  et des cas sains. Les 1 345 pneumonies virales viennent toutes d'un hôpital pédiatrique de Canton
  (enfants de 1 à 5 ans), qui fournit aussi 13 % des cas sains.
- **Un raccourci existe.** Avec 4 statistiques globales par image (luminosité dans et hors du masque,
  surface, netteté), une forêt aléatoire retrouve 71 % des pneumonies virales sans analyser aucune forme.
- **Les écarts entre les meilleurs modèles ne sont pas significatifs.** Par bootstrap apparié
  (1 000 tirages), l'écart de F1 entre DenseNet et le CNN maison à 5 blocs est compris entre
  -0,012 et +0,013.

Une version 2 devrait valider en excluant une source entière de l'entraînement (*leave-one-source-out*)
et restreindre l'étude aux adultes. Scripts : [`site/build_data.py`](site/build_data.py), [`site/verifications.py`](site/verifications.py).

## Méthode

- **Données** : COVID-19 Radiography Database (Kaggle), 4 classes, split train / validation / test stratifié.
- **Nettoyage** : détection et suppression de doublons (similarité cosinus), retrait d'images floues et
  d'outliers de luminosité, contrôle de la distribution des pixels par source.
- **Prétraitement** : égalisation d'histogramme puis **CLAHE**, segmentation pulmonaire par masque (U-Net),
  comparaison systématique avec/sans masque.
- **Descripteurs (voie ML classique)** : statistiques d'intensité globales et par zone (intérieur/extérieur
  du masque), texture — validés par tests statistiques (ANOVA, Kruskal-Wallis) avant modélisation.
- **Modèles ML** : Dummy, régression logistique (OneVsRest), KNN, Random Forest, SVM, XGBoost,
  chacun en baseline, pondéré, et avec GridSearch.
- **Modèles DL** : CNN from scratch (1 à 6 blocs, variantes L2 / class weights / tuning), VGG16, ResNet50,
  ResNet101V2, InceptionV3, DenseNet, EfficientNet, CovidNet, ensembles (hard voting, stacking).
- **Évaluation** : macro-F1 comme métrique principale (classes déséquilibrées), matrices de confusion,
  courbes précision-rappel, Grad-CAM pour l'interprétabilité, analyse du rappel par source.

## Structure

```
notebooks/01_exploration/     exploration du dataset, doublons, étude avec/sans masque
notebooks/02_preprocessing/   pipeline CLAHE + masques, génération des descripteurs
notebooks/03_models/          CNN from scratch, baselines ML, figures de comparaison
results/metrics/              prédictions brutes par modèle (JSON) + tableau récapitulatif
results/figures/              matrices de confusion, courbes PR, Grad-CAM, F1 par époque
data/features/                descripteurs extraits (train / validation / test)
app/                          application Streamlit de démonstration
site/                         génération de la page interactive (données, vérifications, assemblage)
docs/                         page interactive publiée (GitHub Pages) et schémas
```

## Reproduire les métriques

```bash
pip install -r requirements.txt
python -c "
import json,glob,os
from sklearn.metrics import accuracy_score, f1_score, classification_report
for f in sorted(glob.glob('results/metrics/*.json')):
    d=json.load(open(f)); cn=d['class_names']; t=d['test']
    yt,yp=t['y_true'],t['y_pred']
    if isinstance(yt[0],int): yt=[cn[i] for i in yt]; yp=[cn[i] for i in yp]
    print(f'{os.path.basename(f)[:-5]:24} acc={accuracy_score(yt,yp):.3f}  macroF1={f1_score(yt,yp,average=\"macro\"):.3f}')
"
```

Les images sources ne sont pas versionnées (volume). Elles se récupèrent sur Kaggle :
*COVID-19 Radiography Database*.

---

## Ma contribution dans ce projet d'équipe

Projet mené à 4. Mon périmètre :

- **Exploration et analyse statistique du dataset** : distribution des pixels, luminosité par zone
  (intérieur / extérieur du masque pulmonaire), tests ANOVA et Kruskal-Wallis, détection de doublons,
  identification et formalisation de **l'hypothèse de biais de source**, devenue une des
  conclusions principales du rapport.
- **Pipeline de prétraitement** : séparation train/val/test après CLAHE, exclusion des doublons,
  outliers et images floues, génération des fichiers de descripteurs.
- **Modèles de machine learning classique** : régression logistique, KNN, Random Forest, XGBoost —
  baselines, versions pondérées, GridSearch, et le tableau comparatif consolidé.
- **Un CNN construit from scratch** (`notebooks/03_models/cnn_from_scratch.ipynb`).
- **Consolidation des résultats de toute l'équipe** : scripts de collecte des prédictions, tableau
  comparatif unifié, et **la quasi-totalité des figures de synthèse** (matrices de confusion, courbes
  précision-rappel, F1 par classe et par époque, Grad-CAM, feature importance).
- **Application Streamlit** : structure de présentation des résultats, tableau récapitulatif interactif,
  regroupement des modèles par famille.
- **Rédaction du rapport final** et de la présentation.

Les modèles de transfer learning (VGG16, ResNet, InceptionV3, DenseNet, EfficientNet, CovidNet) et les
méthodes d'ensemble ont été entraînés par mes coéquipiers ; leurs résultats sont inclus ici parce que le
benchmark n'a de sens que complet.

## Auteur

**Maxime Vigier**, docteur en biotechnologie, data scientist
[GitHub](https://github.com/MaximeVigier) · maxime.vigier2@gmail.com

## Licence

MIT (voir [LICENSE](LICENSE)). Le dataset reste sous sa licence d'origine (Kaggle).
