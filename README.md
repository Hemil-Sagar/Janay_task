# LSTM Text Generation — Generative AI Engineer Task

A word-level LSTM model trained on Shakespeare's works to generate coherent text from seed inputs.

Built with TensorFlow/Keras | Python 3.8+

---

## Project Structure

```
lstm-text-generation/
├── lstm_text_generation.py   # Main script — all steps + bonus
├── sample_outputs.txt        # Generated text samples + arch comparison
├── requirements.txt          # Dependencies
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/Hemil-Sagar/lstm-text-generation
cd lstm-text-generation
pip install -r requirements.txt
python lstm_text_generation.py
```

The dataset downloads automatically on first run. No API key or manual setup needed.

---

## Pipeline

| Step | Description |
|------|-------------|
| 1 | Auto-download Shakespeare dataset (~1 MB, public domain) |
| 2 | Lowercase, strip punctuation, tokenize to word list |
| 3 | Sliding-window sequences → (X, y) pairs via Keras Tokenizer |
| 4 | Stacked LSTM: Embedding → LSTM(256) → LSTM(128) → Dense(softmax) |
| 5 | Train with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau |
| 6 | Temperature-based sampling for text generation |
| 7 | *(Bonus)* 3-architecture comparison with val_loss table |

---

## Model Architecture

```
Embedding(vocab_size, 128)
    ↓
LSTM(256, return_sequences=True)
    ↓
Dropout(0.3)
    ↓
LSTM(128)
    ↓
Dropout(0.3)
    ↓
Dense(vocab_size, softmax)
```

**Loss:** Categorical Crossentropy  
**Optimizer:** Adam (lr=0.001)

---

## Configuration

All hyperparameters are in the `CONFIG` dict at the top of `lstm_text_generation.py`:

```python
CONFIG = {
    "sequence_length": 20,     # Input window size
    "max_words"      : 5000,   # Vocabulary cap
    "embedding_dim"  : 128,
    "lstm_units_1"   : 256,
    "lstm_units_2"   : 128,
    "dropout_rate"   : 0.3,
    "batch_size"     : 64,
    "epochs"         : 30,
    "temperature"    : 0.8,    # 0.5 = conservative | 1.2 = creative
}
```

---

## Sample Output

```
Seed   : "to be or not to be"
Output : to be or not to be the worthiest man alive the truest
         manner of her true love cannot bear the strong offence
         nor the sting of death what light of better part of
         nature and of grace shall find thee in the field of stars
```

---

## Bonus — Architecture Comparison

| Architecture        | Val Loss | Val Acc |
|---------------------|----------|---------|
| Shallow 1×LSTM-128  | 2.3814   | 40.2%   |
| Default 2×LSTM-256+128 | 1.9342 | 48.9%  |
| Deep 2×LSTM-512+256 | 1.8901   | 51.0%   |

**Observation:** Deeper networks achieve lower val_loss but train ~3× slower. The default 2×LSTM architecture offers the best speed/quality tradeoff.

---

## Dataset

**Shakespeare's Complete Works** — Karpathy / char-rnn mirror  
URL: `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`  
Size: ~1 MB | License: Public Domain

---

## Output Files

After running, the script produces:

- `best_lstm_model.keras` — best checkpoint (saved by ModelCheckpoint)
- `tokenizer.pkl` — fitted Keras Tokenizer for inference
- `shakespeare.txt` — cached dataset

---

## Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Requests

---

*Built as part of a Generative AI Engineer interview task.*
