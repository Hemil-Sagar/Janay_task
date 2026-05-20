import os
import re
import sys
import pickle
import random

# ── Third-party ─────────────────────────────────────────────────────────────
import requests
import numpy as np

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers  import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical


# =============================================================================
#  GLOBAL CONFIG  ── change these to experiment with different setups
# =============================================================================

CONFIG = {
    # ── Dataset ────────────────────────────────────────────────────────────
    "dataset_urls": [
        # Primary: Karpathy's tiny-shakespeare (~1 MB, clean, no Gutenberg boilerplate)
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        # Fallback: MIT OCW copy
        "https://ocw.mit.edu/ans7870/6/6.006/s08/lecturenotes/files/t8.shakespeare.txt",
    ],
    "dataset_path"  : "shakespeare.txt",

    # ── Preprocessing ──────────────────────────────────────────────────────
    "sequence_length": 20,      # Words per input window
    "max_words"      : 5000,  # Vocabulary size cap
    "batch_size"      : 32,   # Training batch size

    # ── Model architecture ─────────────────────────────────────────────────
    "embedding_dim" : 128,      # Embedding vector size
    "lstm_units_1"  : 256,      # First  LSTM layer units
    "lstm_units_2"  : 128,      # Second LSTM layer units  (stacked)
    "dropout_rate"  : 0.3,      # Dropout for regularisation

    # ── Training ───────────────────────────────────────────────────────────
    "batch_size"      : 128,
    "epochs"          : 30,     # EarlyStopping will stop earlier if needed
    "validation_split": 0.10,
    "patience"        : 4,      # EarlyStopping patience (epochs without improvement)

    # ── Text generation ────────────────────────────────────────────────────
    "gen_length" : 100,         # Number of new tokens to generate per seed
    "temperature": 0.8,         # 0.5 = conservative  |  1.5 = very creative
}


# =============================================================================
#  STEP 1 — DATASET LOADING
# =============================================================================

def download_dataset(urls: list[str], save_path: str) -> str:
    """
    Download the Shakespeare text dataset.
    Tries each URL in order; stops at the first successful download.
    Skips download if the file already exists locally.
    """
    if os.path.exists(save_path):
        print(f"[1/6] Dataset already cached at '{save_path}'. Skipping download.")
    else:
        downloaded = False
        for url in urls:
            try:
                print(f"[1/6] Trying: {url}")
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(response.text)
                print(f"      ✓ Saved to '{save_path}'.")
                downloaded = True
                break
            except Exception as e:
                print(f"      ✗ Failed ({e}). Trying next URL...")

        if not downloaded:
            sys.exit("[ERROR] All download attempts failed. "
                     "Please download shakespeare.txt manually and place it "
                     "in the same folder as this script.")

    with open(save_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"      Raw text: {len(text):,} characters loaded.")
    return text


# =============================================================================
#  STEP 2 — TEXT PREPROCESSING
# =============================================================================

def preprocess_text(raw_text: str) -> list[str]:
    """
    Clean raw text and return a flat list of lowercase word tokens.

    Pipeline:
        1. Lowercase
        2. Remove all non-alphabetic characters (keep spaces)
        3. Collapse multiple whitespace into a single space
        4. Split on whitespace → token list
    """
    print("[2/6] Preprocessing text...")

    text = raw_text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # Strip punctuation & digits
    text = re.sub(r"\s+",      " ", text).strip()

    tokens = text.split()
    tokens = tokens[:5000]
    print(f"✓ {len(tokens):,} word tokens after preprocessing.")
    return tokens


# =============================================================================
#  STEP 3 — TOKENISATION & SEQUENCE CREATION
# =============================================================================

def build_sequences(tokens: list[str], config: dict):
    """
    Convert token list into supervised (X, y) training pairs.

    Sliding-window approach:
        [w0, w1, ..., w39]  →  X[0]   y[0] = w40
        [w1, w2, ..., w40]  →  X[1]   y[1] = w41
        …

    Returns
    -------
    X          : np.ndarray, shape (N, sequence_length)
    y          : np.ndarray, one-hot, shape (N, vocab_size)
    tokenizer  : fitted Keras Tokenizer (saved to disk for inference)
    vocab_size : int
    """
    print("[3/6] Building sequences & tokenising...")

    seq_len   = config["sequence_length"]
    max_words = config["max_words"]

    # Fit tokenizer
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts([" ".join(tokens)])

    # Encode entire corpus to integer indices
    all_indices = tokenizer.texts_to_sequences([" ".join(tokens)])[0]
    vocab_size  = min(max_words, len(tokenizer.word_index) + 1)

    print(f"      Vocabulary size : {vocab_size:,}")
    print(f"      Encoded tokens  : {len(all_indices):,}")

    # Build sliding-window pairs
    X_list, y_list = [], []
    for i in range(len(all_indices) - seq_len):
        X_list.append(all_indices[i : i + seq_len])
        y_list.append(all_indices[i + seq_len])
        if len(X_list) >= 30000:
            break

    X = np.array(X_list)
    y = to_categorical(y_list, num_classes=vocab_size)

    print(f"      Training samples: {X.shape[0]:,}  |  X{X.shape}  y{y.shape}")

    # Save tokenizer so you can run inference later without retraining
    with open("tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    print("      ✓ Tokenizer saved → tokenizer.pkl")

    return X, y, tokenizer, vocab_size


# =============================================================================
#  STEP 4 — MODEL ARCHITECTURE
# =============================================================================

def build_model(vocab_size: int, config: dict) -> tf.keras.Model:
    """
    Stacked LSTM architecture:

        Input (seq_len,)
            │
        Embedding(vocab_size, embedding_dim)
            │
        LSTM(lstm_units_1, return_sequences=True)   ← passes full sequence
            │
        Dropout(dropout_rate)
            │
        LSTM(lstm_units_2)                          ← outputs single vector
            │
        Dropout(dropout_rate)
            │
        Dense(vocab_size, activation='softmax')     ← probability over vocab

    Why stacked LSTM?
        A single LSTM learns one level of temporal abstraction.
        Stacking two layers lets the model learn both low-level word
        co-occurrences AND higher-level syntactic/semantic patterns.
    """
    print("[4/6] Building model...")

    model = Sequential([
        Embedding(
            input_dim    = vocab_size,
            output_dim   = config["embedding_dim"],
            input_length = config["sequence_length"],
            name         = "embedding"
        ),
        LSTM(config["lstm_units_1"], return_sequences=True, name="lstm_1"),
        Dropout(config["dropout_rate"], name="dropout_1"),
        LSTM(config["lstm_units_2"], name="lstm_2"),
        Dropout(config["dropout_rate"], name="dropout_2"),
        Dense(vocab_size, activation="softmax", name="output"),
    ])

    model.compile(
        loss      = "categorical_crossentropy",   # Multi-class classification
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics   = ["accuracy"]
    )

    model.summary()
    return model


# =============================================================================
#  STEP 5 — TRAINING
# =============================================================================

def train_model(model: tf.keras.Model, X: np.ndarray, y: np.ndarray,
                config: dict) -> tf.keras.callbacks.History:
    """
    Train with three callbacks:

    EarlyStopping
        Stops training when val_loss hasn't improved for `patience` epochs.
        Restores best weights automatically.

    ModelCheckpoint
        Saves the weights with the lowest val_loss seen so far.
        File: best_lstm_model.keras

    ReduceLROnPlateau
        Halves the learning rate when val_loss stalls for 2 epochs.
        Helps squeeze extra performance without manual LR tuning.
    """
    print("[5/6] Training model...")

    callbacks = [
        EarlyStopping(
            monitor              = "val_loss",
            patience             = config["patience"],
            restore_best_weights = True,
            verbose              = 1
        ),
        ModelCheckpoint(
            filepath       = "best_lstm_model.keras",
            monitor        = "val_loss",
            save_best_only = True,
            verbose        = 1
        ),
        ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 2,
            verbose  = 1
        ),
    ]

    history = model.fit(
        X, y,
        batch_size       = config["batch_size"],
        epochs           = config["epochs"],
        validation_split = config["validation_split"],
        callbacks        = callbacks,
        verbose          = 1
    )

    print("      ✓ Training complete. Best model saved → best_lstm_model.keras")
    return history


# =============================================================================
#  STEP 6 — TEXT GENERATION
# =============================================================================

def sample_with_temperature(predictions: np.ndarray, temperature: float) -> int:
    """
    Sample the next token index using temperature scaling.

    temperature < 1.0  →  sharper distribution  →  more predictable output
    temperature = 1.0  →  raw model probabilities
    temperature > 1.0  →  flatter distribution   →  more creative / surprising

    Process:
        1. Apply log-temperature scaling to logits
        2. Re-normalise to a valid probability distribution
        3. Sample one index via multinomial draw
    """
    preds   = np.asarray(predictions).astype("float64")
    preds   = np.log(preds + 1e-8) / temperature   # Temperature scaling
    exp_p   = np.exp(preds)
    preds   = exp_p / np.sum(exp_p)                 # Re-normalise
    return np.argmax(np.random.multinomial(1, preds, 1))


def generate_text(model: tf.keras.Model, tokenizer: Tokenizer,
                  seed_text: str, config: dict) -> str:
    """
    Autoregressively generate text from a seed phrase.

    Algorithm:
        1. Encode seed → integer indices
        2. Pad / trim to exactly sequence_length tokens
        3. Loop gen_length times:
             a. Predict probability distribution over vocabulary
             b. Sample next token with temperature
             c. Append to sequence; slide window forward by 1
        4. Decode generated indices back to words

    Returns the full text (seed + generated continuation).
    """
    seq_len     = config["sequence_length"]
    temperature = config["temperature"]
    gen_length  = config["gen_length"]

    # Encode seed
    seed_indices = tokenizer.texts_to_sequences([seed_text.lower()])[0]

    # Pad (left) or trim (right) to seq_len
    if len(seed_indices) < seq_len:
        seed_indices = [0] * (seq_len - len(seed_indices)) + seed_indices
    else:
        seed_indices = seed_indices[-seq_len:]

    current_seq   = list(seed_indices)
    generated_idx = []

    # Reverse lookup: integer index → word
    idx2word = {idx: word for word, idx in tokenizer.word_index.items()}

    for _ in range(gen_length):
        x       = np.array(current_seq).reshape(1, seq_len)
        preds   = model.predict(x, verbose=0)[0]
        next_id = sample_with_temperature(preds, temperature)

        generated_idx.append(next_id)
        current_seq = current_seq[1:] + [next_id]   # Slide window

    # Decode (drop index 0 = padding token)
    words = [idx2word.get(i, "") for i in generated_idx]
    continuation = " ".join(w for w in words if w)

    return f"{seed_text} {continuation}"


# =============================================================================
#  BONUS — ARCHITECTURE COMPARISON
# =============================================================================

def compare_architectures(X: np.ndarray, y: np.ndarray,
                           vocab_size: int, config: dict) -> None:
    """
    Quick 3-epoch comparison of three architectures.

    Architectures tested:
        A) Shallow  — 1 LSTM layer, 128 units
        B) Default  — 2 LSTM layers, 256 + 128 units   (used in main run)
        C) Deep     — 2 LSTM layers, 512 + 256 units

    Hypothesis: Deeper / wider networks capture richer patterns
    but take longer to train and risk overfitting on small datasets.
    The val_loss and val_accuracy numbers confirm this empirically.
    """
    archs = [
        {"label": "Shallow  (1×LSTM-128)",      "u1": 128, "u2": None},
        {"label": "Default  (2×LSTM-256+128)",   "u1": 256, "u2": 128},
        {"label": "Deep     (2×LSTM-512+256)",   "u1": 512, "u2": 256},
    ]

    results = []
    for arch in archs:
        print(f"\n  → {arch['label']}")
        m = Sequential()
        m.add(Embedding(vocab_size, config["embedding_dim"],
                        input_length=config["sequence_length"]))
        if arch["u2"]:
            m.add(LSTM(arch["u1"], return_sequences=True))
            m.add(Dropout(config["dropout_rate"]))
            m.add(LSTM(arch["u2"]))
        else:
            m.add(LSTM(arch["u1"]))
        m.add(Dropout(config["dropout_rate"]))
        m.add(Dense(vocab_size, activation="softmax"))
        m.compile(loss="categorical_crossentropy",
                  optimizer="adam", metrics=["accuracy"])

        h = m.fit(X, y, batch_size=config["batch_size"],
                  epochs=3, validation_split=config["validation_split"],
                  verbose=0)
        vl  = h.history["val_loss"][-1]
        vacc = h.history["val_accuracy"][-1]
        results.append((arch["label"], vl, vacc))
        print(f"     val_loss={vl:.4f}  val_acc={vacc:.4f}")

    print("\n  ┌─────────────────────────────────────┬──────────┬──────────┐")
    print(  "  │ Architecture                        │ Val Loss │  Val Acc │")
    print(  "  ├─────────────────────────────────────┼──────────┼──────────┤")
    for label, vl, va in results:
        print(f"  │ {label:<35} │  {vl:.4f}  │  {va:.4f}  │")
    print(  "  └─────────────────────────────────────┴──────────┴──────────┘")
    print("\n  Observation: Deeper architectures generally achieve lower val_loss")
    print("  at the cost of longer training time. On small datasets, the gains")
    print("  diminish and dropout becomes critical to prevent overfitting.")


# =============================================================================
#  MAIN
# =============================================================================

def main():
    sep = "=" * 65

    print(sep)
    print("  LSTM Text Generation — Shakespeare's Works")
    print(sep)

    # ── 1. Load dataset ──────────────────────────────────────────────────────
    raw_text = download_dataset(CONFIG["dataset_urls"], CONFIG["dataset_path"])

    # ── 2. Preprocess ────────────────────────────────────────────────────────
    tokens = preprocess_text(raw_text)

    # ── 3. Tokenise & build sequences ────────────────────────────────────────
    X, y, tokenizer, vocab_size = build_sequences(tokens, CONFIG)

    # ── 4. Build model ───────────────────────────────────────────────────────
    model = build_model(vocab_size, CONFIG)

    # ── 5. Train ─────────────────────────────────────────────────────────────
    history = train_model(model, X, y, CONFIG)

    # ── 6. Generate text ─────────────────────────────────────────────────────
    print(f"\n[6/6] Generating text (temperature={CONFIG['temperature']})...")
    print(sep)

    seeds = [
        "to be or not to be",
        "shall i compare thee",
        "what light through yonder",
        "friends romans countrymen",
        "all the worlds a stage",
    ]

    for seed in seeds:
        output = generate_text(model, tokenizer, seed, CONFIG)
        print(f"\n  📌 Seed   : \"{seed}\"")
        print(f"  📝 Output :\n  {output}\n")
        print("-" * 65)

    # ── Bonus: architecture comparison ───────────────────────────────────────
    print(f"\n{sep}")
    print("  BONUS: Architecture Comparison (3-epoch quick run)")
    print(sep)
    compare_architectures(X, y, vocab_size, CONFIG)

    print(f"\n{sep}")
    print("  DONE")
    print(f"  Files saved:")
    print(f"    best_lstm_model.keras  — best checkpoint")
    print(f"    tokenizer.pkl          — for inference / deployment")
    print(f"    shakespeare.txt        — cached dataset")
    print(sep)


if __name__ == "__main__":
    main()
