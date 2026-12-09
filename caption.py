"""Train a ResNet50–LSTM captioner on Flickr8k captions.txt and Images/."""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from tensorflow.keras import layers

LENGTH = 24


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("captions", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("runs/caption"))
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    references = defaultdict(list)
    with args.captions.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["image"].strip()
            if Path(name).name != name:
                parser.error(f"Expected plain image filename: {name}")
            words = tokens(row["caption"])
            if words:
                references[name].append(words)
    names = sorted(references)
    if len(names) < 10 or not all((args.images / name).is_file() for name in names):
        parser.error("Expected at least ten distinct images and all captioned files")
    random.Random(42).shuffle(names)
    end_train, end_val = int(.8 * len(names)), int(.9 * len(names))
    train, val, test = names[:end_train], names[end_train:end_val], names[end_val:]
    words = sorted({word for name in train for sentence in references[name]
                    for word in sentence})
    vocab = ["<pad>", "<unk>", "<start>", "<end>"] + words
    ids = {word: i for i, word in enumerate(vocab)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vocabulary.json").write_text(json.dumps(vocab))
    (args.out / "splits.json").write_text(json.dumps(dict(train=train, val=val, test=test)))
    encoder = tf.keras.applications.ResNet50(weights="imagenet", include_top=False,
                                              pooling="avg", input_shape=(224, 224, 3))

    def load_image(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return tf.keras.applications.resnet50.preprocess_input(tf.image.resize(image, (224, 224)))

    paths = tf.data.Dataset.from_tensor_slices([str(args.images / n) for n in names])
    vectors = encoder.predict(paths.map(load_image).batch(32), verbose=1)
    positions = {name: i for i, name in enumerate(names)}

    def batches(partition, shuffle=False):
        sequences, indices = [], []
        for name in partition:
            for sentence in references[name]:
                content = [ids.get(word, 1) for word in sentence[:LENGTH - 1]]
                sequences.append([2, *content, 3] + [0] * (LENGTH - 1 - len(content)))
                indices.append(positions[name])
        seq = np.asarray(sequences, dtype=np.int32)
        ds = tf.data.Dataset.from_tensor_slices(
            ((vectors[indices], seq[:, :-1]), seq[:, 1:], (seq[:, 1:] != 0).astype("float32")))
        if shuffle:
            ds = ds.shuffle(len(seq), seed=42)
        return ds.batch(32).prefetch(tf.data.AUTOTUNE)

    feature = layers.Input((2048,), name="resnet_features")
    prefix = layers.Input((LENGTH,), dtype="int32", name="prefix")
    embedded = layers.Embedding(len(vocab), 300, mask_zero=True)(prefix)
    state = [layers.Dense(256, activation="tanh")(feature) for _ in range(2)]
    decoded = layers.LSTM(256, return_sequences=True)(embedded, initial_state=state)
    output = layers.Dense(len(vocab))(decoded)
    model = tf.keras.Model([feature, prefix], output)
    model.compile(optimizer="adam",
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="token_accuracy")])
    checkpoint = args.out / "best.keras"
    history = model.fit(batches(train, True), validation_data=batches(val),
                        epochs=args.epochs, callbacks=[
        tf.keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=True),
        tf.keras.callbacks.EarlyStopping(patience=3),
    ]).history
    model = tf.keras.models.load_model(checkpoint)
    candidates, expected, examples = [], [], []
    for name in test:
        seq = np.zeros((1, LENGTH), np.int32)
        seq[0, 0] = 2
        vector = vectors[positions[name]][None]
        words = []
        for i in range(LENGTH):
            scores = model((vector, seq), training=False)[0, i].numpy()
            scores[[0, 2]] = -np.inf
            token = int(scores.argmax())
            if token == 3:
                break
            words.append(vocab[token])
            if i + 1 < LENGTH:
                seq[0, i + 1] = token
        candidates.append(words)
        expected.append(references[name])
        examples.append({"image": name, "prediction": " ".join(words),
                         "references": [" ".join(ref) for ref in references[name]]})
    bleu = corpus_bleu(expected, candidates, smoothing_function=SmoothingFunction().method1)
    (args.out / "metrics.json").write_text(json.dumps({
        "test_token_metrics": model.evaluate(batches(test), verbose=0, return_dict=True),
        "test_corpus_bleu4": bleu, "history": history, "examples": examples,
    }, indent=2))


if __name__ == "__main__":
    main()
