"""Comparer une recherche AutoKeras à un réseau dense sur les chiffres MNIST."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import autokeras as ak
import keras
from keras_tuner import HyperParameters
from keras_tuner.engine.hyperparameters import Choice
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import tensorflow as tf

RACINE = Path(__file__).resolve().parent
SOURCE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
EMPREINTE = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
GRAINE = 42


def mnist():
    cache = RACINE / ".cache" / "mnist.npz"
    if cache.is_file():
        contenu = cache.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as flux:
            contenu = flux.read()
    if sha256(contenu).hexdigest() != EMPREINTE:
        raise ValueError("Le fichier MNIST ne correspond pas à l’empreinte attendue.")
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=cache.parent, delete=False) as fichier:
            fichier.write(contenu)
            temporaire = Path(fichier.name)
        try:
            temporaire.replace(cache)
        finally:
            temporaire.unlink(missing_ok=True)
    with np.load(BytesIO(contenu)) as donnees:
        return tuple(donnees[k] for k in ("x_train", "y_train", "x_test", "y_test"))


def flux(x, y=None, *, melanger=False):
    entree = x if y is None else (x, y)
    dataset = tf.data.Dataset.from_tensor_slices(entree)
    if melanger:
        dataset = dataset.shuffle(len(x), seed=GRAINE)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    return dataset.batch(64).with_options(options)


def normaliser(x):
    return x[..., np.newaxis].astype(np.float32) / 255.0


def etablir_reference(train, validation, epochs):
    modele = keras.Sequential([
        keras.Input((28, 28, 1)),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    modele.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = modele.fit(train, validation_data=validation, epochs=epochs, verbose=0)
    return modele, float(max(hist.history["val_accuracy"]))


def chercher(train, validation, epochs, essais, dossier):
    entree = ak.ImageInput()
    x = ak.ConvBlock(
        kernel_size=3, num_blocks=2, num_layers=1, filters=Choice("filters", [16, 24, 32]),
        max_pooling=True, separable=False,
    )(entree)
    sortie = ak.ClassificationHead()(ak.SpatialReduction(reduction_type="flatten")(x))
    parametres = HyperParameters()
    parametres.Fixed("optimizer", "adam")
    parametres.Fixed("learning_rate", 0.001)
    recherche = ak.AutoModel(
        inputs=entree, outputs=sortie, objective="val_accuracy",
        max_trials=essais, tuner="random", seed=GRAINE,
        directory=str(dossier), project_name="mnist", overwrite=True, hyperparameters=parametres,
    )
    recherche.fit(*train, validation_data=validation, epochs=epochs, batch_size=64, verbose=0)
    meilleur = recherche.export_model()
    candidats = []
    for candidat in recherche.tuner.oracle.get_best_trials(num_trials=essais):
        if candidat.score is not None:
            candidats.append({"essai": candidat.trial_id, "exactitude_validation": float(candidat.score),
                              "parametres": candidat.hyperparameters.values})
    return meilleur, candidats


def mesurer(modele, test, labels, score_validation):
    prediction = modele.predict(test, verbose=0).argmax(axis=1)
    return {
        "exactitude_validation": score_validation,
        "exactitude_test": float(accuracy_score(labels, prediction)),
        "f1_macro_test": float(f1_score(labels, prediction, average="macro")),
        "parametres": int(modele.count_params()),
    }, prediction


def tracer(rapports, matrice, chemin):
    fond, vert, bleu = "#f0f5f7", "#167564", "#3c568c"
    fig, (comparaison, confusion) = plt.subplots(
        1, 2, figsize=(10, 4.8), layout="constrained", facecolor=fond,
        gridspec_kw={"width_ratios": [1, 1.22]},
    )
    comparaison.set_facecolor(fond)
    exact = [100 * x["exactitude_test"] for x in rapports.values()]
    barres = comparaison.bar(["Réseau dense", "AutoKeras"], exact, color=[bleu, vert])
    comparaison.bar_label(barres, labels=[f"{x:.2f} %".replace(".", ",") for x in exact], padding=4)
    comparaison.set(ylim=(0, 107), ylabel="Exactitude sur le test (%)", title="Comparaison sur le même test")
    comparaison.spines[["top", "right"]].set_visible(False)
    comparaison.grid(axis="y", color="#aebdc4", alpha=.32)
    comparaison.set_axisbelow(True)
    affichage = ConfusionMatrixDisplay(matrice).plot(ax=confusion, colorbar=False, cmap="Blues", values_format="d")
    for label in affichage.text_.flat:
        label.set_fontsize(7)
    confusion.set(title="Matrice de confusion · AutoKeras", xlabel="Chiffre prédit", ylabel="Chiffre réel")
    fig.suptitle("MNIST · Recherche d’architecture avec AutoKeras", fontsize=16, fontweight="bold")
    try:
        with BytesIO() as tampon:
            fig.savefig(tampon, format="png", dpi=115)
            tampon.seek(0)
            with Image.open(tampon) as png:
                png.convert("RGB").quantize(colors=128).save(chemin, optimize=True)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--echantillon", type=int, default=6000, help="Nombre d’images du train officiel à utiliser")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--essais", type=int, default=3)
    parser.add_argument("--sortie", type=Path, default=RACINE / "executions")
    args = parser.parse_args()
    if not 1000 <= args.echantillon <= 60_000 or min(args.epochs, args.essais) < 1:
        parser.error("Indiquer de 1 000 à 60 000 images et au moins une époque et un essai.")
    keras.utils.set_random_seed(GRAINE)
    tf.config.experimental.enable_op_determinism()
    x, y, x_test, y_test = mnist()
    indices = np.arange(len(y))
    if args.echantillon < len(y):
        indices, _ = train_test_split(indices, train_size=args.echantillon, random_state=GRAINE, stratify=y)
    i_train, i_validation = train_test_split(indices, test_size=.20, random_state=GRAINE, stratify=y[indices])
    train = (normaliser(x[i_train]), y[i_train])
    validation = (normaliser(x[i_validation]), y[i_validation])
    test = flux(normaliser(x_test))
    reference, val_reference = etablir_reference(flux(*train, melanger=True), flux(*validation), args.epochs)
    with TemporaryDirectory(prefix="recherche-mnist-") as dossier:
        auto, candidats = chercher(train, validation, args.epochs, args.essais, dossier)
        if not candidats:
            raise RuntimeError("Aucun essai AutoKeras n’a fourni de score de validation.")
        reports = {}
        reports["reseau_dense"], prediction_reference = mesurer(reference, test, y_test, val_reference)
        reports["autokeras"], prediction_auto = mesurer(auto, test, y_test, candidats[0]["exactitude_validation"])
        matrice = confusion_matrix(y_test, prediction_auto, labels=np.arange(10))
        args.sortie.mkdir(parents=True, exist_ok=True)
        auto.save(args.sortie / "autokeras.keras")

    donnees = {"train": len(i_train), "validation": len(i_validation), "test_officiel": len(y_test)}
    resultat = {
        "graine": GRAINE, "images": donnees, "epochs_par_essai": args.epochs,
        "essais_demandes": args.essais, "essais_termines": len(candidats),
        "modeles": reports, "essais": candidats,
    }
    rapport = json.dumps(resultat, ensure_ascii=False, indent=2, allow_nan=False)
    (args.sortie / "indicateurs.json").write_text(rapport + "\n", encoding="utf-8")
    with (args.sortie / "predictions.csv").open("w", encoding="utf-8", newline="") as fichier:
        export = csv.writer(fichier)
        export.writerow(["index_test_mnist", "chiffre_reel", "reseau_dense", "autokeras"])
        export.writerows(zip(range(len(y_test)), y_test, prediction_reference, prediction_auto, strict=True))
    np.savetxt(args.sortie / "matrice_confusion.csv", matrice, delimiter=",", fmt="%d",
               header=",".join(map(str, range(10))), comments="")
    tracer(reports, matrice, args.sortie / "benchmark.png")
    print(rapport)


if __name__ == "__main__":
    main()
