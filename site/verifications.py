"""Audit du benchmark COVID : intervalles de confiance et test de raccourci (shortcut).

1. Bootstrap (2 000 tirages) du macro-F1 et du rappel COVID sur le test pour chaque modèle.
2. Test de raccourci : peut-on prédire la classe SANS regarder les poumons, avec seulement
   les descripteurs hors du masque pulmonaire (luminosité extérieure, netteté globale) ?
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
CN = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
rng = np.random.default_rng(0)


def load(f):
    d = json.load(open(ROOT / f"results/metrics/{f}.json"))
    yt, yp = d["test"]["y_true"], d["test"]["y_pred"]
    if isinstance(yt[0], int):
        yt = [CN[i] for i in yt]; yp = [CN[i] for i in yp]
    return np.array(yt), np.array(yp)


B = 2000
res = {}
models = ["densenet", "cnn_5_niveaux", "cnn_4_niveaux", "vgg16", "cnn_3_niveaux", "inceptionv3"]
idx = None
for f in models:
    yt, yp = load(f)
    n = len(yt)
    if idx is None:
        idx = rng.integers(0, n, (B, n))
    f1 = np.array([f1_score(yt[i], yp[i], average="macro") for i in idx])
    rc = np.array([recall_score(yt[i], yp[i], labels=["COVID"], average="macro") for i in idx])
    res[f] = (f1, rc)
    print(f"{f:16} F1 {f1_score(yt, yp, average='macro'):.3f} [{np.percentile(f1, 2.5):.3f}-{np.percentile(f1, 97.5):.3f}]"
          f"  rappel COVID {recall_score(yt, yp, labels=['COVID'], average='macro'):.3f} [{np.percentile(rc, 2.5):.3f}-{np.percentile(rc, 97.5):.3f}]")

# comparaison appariée DenseNet vs CNN 5 blocs (même ordre de lignes => mêmes tirages)
d = res["densenet"][0] - res["cnn_5_niveaux"][0]
print(f"\nDenseNet - CNN5 : diff F1 IC95 [{np.percentile(d, 2.5):+.3f} ; {np.percentile(d, 97.5):+.3f}]")
d = res["densenet"][0] - res["cnn_3_niveaux"][0]
print(f"DenseNet - CNN3 : diff F1 IC95 [{np.percentile(d, 2.5):+.3f} ; {np.percentile(d, 97.5):+.3f}]")

# test de raccourci
tr = pd.read_csv(ROOT / "data/features/train_features.csv")
te = pd.read_csv(ROOT / "data/features/test_features.csv")
for cols in [["lum_exterieur_masque"], ["lum_exterieur_masque", "variance_laplacien"],
             ["lum_interieur_masque", "lum_exterieur_masque", "surface_masque", "variance_laplacien"]]:
    rf = RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=0)
    rf.fit(tr[cols], tr.classe)
    p = rf.predict(te[cols])
    print(f"\nRaccourci {cols}: F1 {f1_score(te.classe, p, average='macro'):.3f}",
          dict(zip(CN, np.round(recall_score(te.classe, p, labels=CN, average=None), 3))))
