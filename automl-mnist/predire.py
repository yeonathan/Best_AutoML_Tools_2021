"""Utiliser le modèle exporté sur une image ou un chiffre du test MNIST."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from benchmark import RACINE, keras, mnist, normaliser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", type=Path, default=RACINE / "executions" / "autokeras.keras")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path)
    source.add_argument("--indice", type=int, default=0, help="Indice du test officiel MNIST")
    parser.add_argument("--inverser", action="store_true", help="Pour un chiffre sombre sur fond clair")
    args = parser.parse_args()
    if args.inverser and args.image is None:
        parser.error("--inverser exige --image.")
    if not args.modele.is_file():
        parser.error("Modèle absent. Exécuter benchmark.py pour le créer.")
    if args.image:
        with Image.open(args.image) as entree:
            image = ImageOps.pad(entree.convert("L"), (28, 28), color=255 if args.inverser else 0)
            if args.inverser:
                image = ImageOps.invert(image)
            pixels = np.asarray(image)
        resultat = {"image": args.image.name}
    else:
        _, _, x_test, y_test = mnist()
        if not 0 <= args.indice < len(x_test):
            parser.error("Indice hors du test MNIST.")
        pixels = x_test[args.indice]
        resultat = {"indice_test": args.indice, "chiffre_reel": int(y_test[args.indice])}
    modele = keras.models.load_model(args.modele, compile=False)
    scores = modele(normaliser(pixels[np.newaxis, ...]), training=False).numpy()[0]
    classes = np.argsort(scores)[-3:][::-1]
    resultat["top_3"] = [{"chiffre": int(c), "score": float(scores[c])} for c in classes]
    print(json.dumps(resultat, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
