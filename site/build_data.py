"""Génère docs/data.js et docs/img/ pour la page de présentation du benchmark.

Tout est recalculé depuis le dépôt :
- results/metrics/*.json  : prédictions brutes (y_true / y_pred) des modèles archivés ;
- results/metrics/model_comparison_recap_final.csv : tableau consolidé par l'équipe ;
- data/features/*_features.csv : liste des fichiers de chaque split.
Les métadonnées de source (fichiers *.metadata.xlsx) et les vignettes viennent du dataset
Kaggle « COVID-19 Radiography Database », non versionné (chemin RAW ci-dessous).

Hypothèse d'alignement : les modèles Keras ont été évalués avec image_dataset_from_directory
(shuffle=False), donc dans l'ordre des classes puis des fichiers triés. On reconstruit cet ordre
depuis test_features.csv et on vérifie que la suite des classes coïncide exactement avec y_true.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("C:/Users/Maxime/dev/archive/projet-covid19/COVID-19_Radiography_Dataset")
PROC = Path("C:/Users/Maxime/dev/archive/projet-covid19/COVID-19_Radiography_Dataset_processed")
OUT = ROOT / "docs"
IMG = OUT / "img"
IMG.mkdir(parents=True, exist_ok=True)

CN = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
B = 1000
rng = np.random.default_rng(0)

SRC = [  # (motif dans l'URL, clé, libellé, description)
    ("bimcv", "bimcv", "BIMCV-COVID19+", "hôpitaux de la Communauté valencienne, Espagne"),
    ("armiro", "cxnet", "COVID-CXNet", "dépôt GitHub, images collectées sur le web"),
    ("eurorad", "eurorad", "Eurorad", "cas cliniques publiés par la Société européenne de radiologie"),
    ("ml-workgroup", "mlwg", "ml-workgroup", "dépôt GitHub, cas publiés"),
    ("ieee8023", "ieee", "covid-chestxray-dataset", "dépôt GitHub (Cohen et al.), images d'articles"),
    ("sirm", "sirm", "SIRM", "Société italienne de radiologie"),
    ("rsna", "rsna", "RSNA Pneumonia", "challenge Kaggle, adultes, NIH (USA)"),
    ("paultimothymooney", "gz", "Guangzhou", "hôpital pédiatrique de Canton, enfants de 1 à 5 ans"),
]


def src_key(url):
    for pat, k, *_ in SRC:
        if pat in url:
            return k
    raise ValueError(url)


# ---------------------------------------------------------------- sources
meta = []
for c in CN:
    m = pd.read_excel(RAW / f"{c}.metadata.xlsx")
    meta.append(pd.DataFrame({"key": m["FILE NAME"].str.lower(), "src": m["URL"].map(src_key), "classe": c}))
meta = pd.concat(meta, ignore_index=True)
flux_all = meta.groupby(["src", "classe"]).size()

test = pd.read_csv(ROOT / "data/features/test_features.csv")
test["key"] = test.filename.str.replace(".png", "", regex=False).str.lower()
test = test.merge(meta[["key", "src"]], on="key", how="left")
assert test.src.notna().all()
split_n = {s: len(pd.read_csv(ROOT / f"data/features/{s}_features.csv")) for s in ["train", "validation", "test"]}

# ordre Keras : classe (alphabétique) puis nom de fichier trié
keras_order = pd.concat([test[test.classe == c].sort_values("filename") for c in CN]).reset_index(drop=True)


# ---------------------------------------------------------------- modèles archivés
ARCH = {
    "densenet": ("DenseNet121", "tl"), "vgg16": ("VGG16", "tl"), "inceptionv3": ("InceptionV3", "tl"),
    "cnn_1_niveaux": ("CNN maison · 1 bloc", "cnn"), "cnn_2_niveaux": ("CNN maison · 2 blocs", "cnn"),
    "cnn_3_niveaux": ("CNN maison · 3 blocs", "cnn"), "cnn_4_niveaux": ("CNN maison · 4 blocs", "cnn"),
    "cnn_5_niveaux": ("CNN maison · 5 blocs", "cnn"), "cnn_6_niveaux": ("CNN maison · 6 blocs", "cnn"),
    "cnn_4_niveaux_tuned": ("CNN maison · 4 blocs, tuné", "cnn"),
    "svm_normal": ("SVM", "ml"), "svm_weighted": ("SVM pondéré", "ml"), "rforrest": ("Random Forest", "ml"),
}
models = {}
idx = rng.integers(0, len(test), (B, len(test)))
for f, (name, fam) in ARCH.items():
    d = json.load(open(ROOT / f"results/metrics/{f}.json"))
    yt, yp = d["test"]["y_true"], d["test"]["y_pred"]
    if isinstance(yt[0], int):
        yt = [CN[i] for i in yt]; yp = [CN[i] for i in yp]
        frame = keras_order
    else:
        frame = test
    yt, yp = np.array(yt), np.array(yp)
    assert (frame.classe.values == yt).all(), f
    cm = confusion_matrix(yt, yp, labels=CN)
    f1b = np.array([f1_score(yt[i], yp[i], average="macro") for i in idx])
    rcb = np.array([recall_score(yt[i], yp[i], labels=["COVID"], average="macro") for i in idx])
    # rappel COVID et détail par source
    by_src = {}
    for (c, s), g in pd.DataFrame({"c": yt, "p": yp, "s": frame.src.values}).groupby(["c", "s"]):
        by_src[f"{c}|{s}"] = {p: int((g.p == p).sum()) for p in CN}
    models[f] = {
        "name": name, "fam": fam,
        "acc": round(accuracy_score(yt, yp), 4),
        "f1": round(f1_score(yt, yp, average="macro"), 4),
        "f1_ci": [round(np.percentile(f1b, 2.5), 4), round(np.percentile(f1b, 97.5), 4)],
        "rec": [round(x, 4) for x in recall_score(yt, yp, labels=CN, average=None)],
        "rec_covid_ci": [round(np.percentile(rcb, 2.5), 4), round(np.percentile(rcb, 97.5), 4)],
        "cm": cm.tolist(), "src": by_src,
    }
    models[f]["_yp"] = yp
    models[f]["_frame"] = frame
    print(f"{f:22} acc {models[f]['acc']:.3f}  F1 {models[f]['f1']:.3f} {models[f]['f1_ci']}")

# écart apparié DenseNet vs CNN maison 5 blocs (même ordre de lignes)
yt_k = keras_order.classe.values
pairs = {}
for a, b in [("densenet", "cnn_5_niveaux"), ("densenet", "cnn_3_niveaux"), ("vgg16", "cnn_3_niveaux")]:
    ya, yb = models[a]["_yp"], models[b]["_yp"]
    dd = np.array([f1_score(yt_k[i], ya[i], average="macro") - f1_score(yt_k[i], yb[i], average="macro") for i in idx])
    pairs[f"{a}-{b}"] = [round(np.percentile(dd, 2.5), 4), round(np.percentile(dd, 97.5), 4)]
print(pairs)

# ---------------------------------------------------------------- tableau consolidé de l'équipe
recap = pd.read_csv(ROOT / "results/metrics/model_comparison_recap_final.csv")
REPLACED = {"DenseNet", "VGG16", "inception V3", "CNN 1 couche", "CNN 2 couches", "CNN 3 couches", "CNN 4 couches",
            "CNN 5 couches", "CNN 6 couches", "CNN 4 couches (tuned)", "SVM (GridSearch best)",
            "Random Forest (GridSearch best, balanced)"}


def fam(n):
    if n.startswith("Dummy"):
        return "ref"
    if n.startswith("CNN"):
        return "cnn"
    if any(k in n for k in ["Regression", "KNN", "Random Forest", "XGBoost", "SVM"]):
        return "ml"
    return "tl"


bench = [{"name": m["name"], "fam": m["fam"], "f1": m["f1"], "ci": m["f1_ci"], "archived": True}
         for m in models.values()]
for _, r in recap.iterrows():
    if r.modele in REPLACED:
        continue
    n = r.modele.replace("Regression logistique", "Régression logistique").replace("ponderation", "pondération")
    m_ = re.match(r"CNN (\d) couches? \((.+)\)", n)
    if m_:
        k, opt = m_.groups()
        opt = opt.replace("L2+W", "L2 + pondération")
        n = f"CNN maison · {k} blocs, {opt}"
    n = n.replace("CNN v1 (from scratch)", "CNN maison · première version")
    bench.append({"name": n, "fam": fam(r.modele), "f1": float(r.f1_macro), "ci": None, "archived": False})
bench.sort(key=lambda b: -b["f1"])
print(len(bench), "configurations dans le benchmark")

# ---------------------------------------------------------------- test de raccourci
tr = pd.read_csv(ROOT / "data/features/train_features.csv")
short = {}
for k, cols in {"4desc": ["lum_interieur_masque", "lum_exterieur_masque", "surface_masque", "variance_laplacien"]}.items():
    rf = RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=0)
    rf.fit(tr[cols], tr.classe)
    p = rf.predict(test[cols])
    short[k] = {"f1": round(f1_score(test.classe, p, average="macro"), 3),
                "rec": [round(x, 3) for x in recall_score(test.classe, p, labels=CN, average=None)]}
print("raccourci", short)


# ---------------------------------------------------------------- vignettes
def thumb(src_path, out_name, size=180, q=72):
    im = Image.open(src_path).convert("L")
    im = ImageOps.fit(im, (size, size))
    im.save(IMG / out_name, "JPEG", quality=q, optimize=True)
    return out_name


def raw_path(key, classe):
    name = next((RAW / classe / "images").glob(f"{key}.png"), None)
    if name is None:  # casse différente dans les noms de fichiers
        name = [p for p in (RAW / classe / "images").iterdir() if p.stem.lower() == key][0]
    return name


# une planche par source (6 images, toutes classes de la source, tirées dans le test)
gallery = {}
r2 = np.random.default_rng(7)
for _, k, *_ in SRC:
    sub = test[test.src == k]
    pick = sub.iloc[r2.choice(len(sub), size=min(6, len(sub)), replace=False)]
    gallery[k] = [{"f": thumb(raw_path(row.key, row.classe), f"src_{k}_{i}.jpg", 150), "c": row.classe}
                  for i, row in enumerate(pick.itertuples())]

# pipeline sur une image par classe : brute -> masque -> image masquée
pipe = []
for c, key in [("COVID", "covid-1002"), ("Normal", "normal-100"), ("Lung_Opacity", "lung_opacity-1004"),
               ("Viral Pneumonia", "viral pneumonia-1")]:
    rp = raw_path(key, c)
    s = rp.stem
    pipe.append({"c": c,
                 "raw": thumb(rp, f"pipe_{c[:3]}_raw.jpg", 240),
                 "mask": thumb(RAW / c / "masks" / f"{s}.png", f"pipe_{c[:3]}_mask.jpg", 240),
                 "masked": thumb(PROC / c / "masked_images" / f"{s}.png", f"pipe_{c[:3]}_masked.jpg", 240)})

# erreurs du DenseNet sur les cas COVID
m = models["densenet"]
fr = m["_frame"].assign(pred=m["_yp"])
miss = fr[(fr.classe == "COVID") & (fr.pred != "COVID")]
errors = [{"f": thumb(raw_path(r.key, r.classe), f"err_{i}.jpg", 150), "p": r.pred, "s": r.src}
          for i, r in enumerate(miss.sample(min(12, len(miss)), random_state=3).itertuples())]

# ---------------------------------------------------------------- export
for m in models.values():
    m.pop("_yp"); m.pop("_frame")
data = {
    "classes": CN,
    "sources": [{"k": k, "n": n, "d": d} for _, k, n, d in SRC],
    "flux_all": [{"s": s, "c": c, "n": int(v)} for (s, c), v in flux_all.items()],
    "flux_test": [{"s": s, "c": c, "n": int(v)} for (s, c), v in test.groupby(["src", "classe"]).size().items()],
    "n_total": int(len(meta)), "split": split_n,
    "models": models, "pairs": pairs, "bench": bench, "shortcut": short,
    "gallery": gallery, "pipe": pipe, "errors": errors, "n_miss": int(len(miss)),
}
js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
(OUT / "data.js").write_text(f"window.DATA={js};\n", encoding="utf-8")
print("data.js", len(js) // 1024, "Ko ;", len(list(IMG.iterdir())), "vignettes")
