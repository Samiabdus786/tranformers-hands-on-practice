import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Transformer – Text Classifier", page_icon="⚡", layout="wide")

st.title("⚡ Transformer – Built from Scratch for Text Classification")
st.markdown(
    "A **Transformer encoder** (Multi-Head Attention + Feed-Forward + Positional Embedding) "
    "trained on IMDB movie reviews for binary sentiment classification."
)

st.sidebar.header("⚙️ Hyper-parameters")
vocab_size  = st.sidebar.selectbox("Vocab Size", [5000, 10000, 20000], index=1)
max_len     = st.sidebar.slider("Max Sequence Length", 50, 300, 100, step=50)
embed_dim   = st.sidebar.select_slider("Embedding Dim", [32, 64, 128], value=64)
num_heads   = st.sidebar.select_slider("Attention Heads", [2, 4, 8], value=4)
ff_dim      = st.sidebar.slider("Feed-Forward Dim", 32, 256, 64, step=32)
epochs      = st.sidebar.slider("Epochs", 1, 10, 3)

# ── Transformer blocks ───────────────────────────────────────────────────────
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att    = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn    = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.norm1  = layers.LayerNormalization(epsilon=1e-6)
        self.norm2  = layers.LayerNormalization(epsilon=1e-6)
        self.drop1  = layers.Dropout(rate)
        self.drop2  = layers.Dropout(rate)

    def call(self, x, training=False):
        attn = self.att(x, x)
        attn = self.drop1(attn, training=training)
        out1 = self.norm1(x + attn)
        ffn  = self.ffn(out1)
        ffn  = self.drop2(ffn, training=training)
        return self.norm2(out1 + ffn)

class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = layers.Embedding(vocab_size, embed_dim)
        self.pos_emb   = layers.Embedding(maxlen,     embed_dim)

    def call(self, x):
        positions = tf.range(start=0, limit=tf.shape(x)[-1], delta=1)
        return self.token_emb(x) + self.pos_emb(positions)

# ── Architecture diagram ─────────────────────────────────────────────────────
with st.expander("📐 Transformer Architecture", expanded=False):
    st.code("""
Input text
  └─► TokenAndPositionEmbedding
        └─► TransformerBlock
              ├─ MultiHeadAttention (self-attention)
              ├─ Add & LayerNorm
              ├─ FeedForward (Dense → Dense)
              └─ Add & LayerNorm
        └─► GlobalAveragePooling
        └─► Dense(20, relu) → Dropout
        └─► Dense(2, softmax)   ← [Negative, Positive]
    """)

if st.button("🚀 Load Data & Train Transformer"):
    with st.spinner("Loading IMDB …"):
        (X_tr, y_tr), (X_te, y_te) = imdb.load_data(num_words=vocab_size)
        X_tr = pad_sequences(X_tr, maxlen=max_len)
        X_te = pad_sequences(X_te, maxlen=max_len)

    st.success(f"Train: {len(X_tr)} | Test: {len(X_te)}")

    with st.spinner("Building Transformer model …"):
        inputs = layers.Input(shape=(max_len,))
        x      = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)(inputs)
        x      = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
        x      = layers.GlobalAveragePooling1D()(x)
        x      = layers.Dropout(0.1)(x)
        x      = layers.Dense(20, activation="relu")(x)
        x      = layers.Dropout(0.1)(x)
        outputs= layers.Dense(2,  activation="softmax")(x)
        model  = keras.Model(inputs, outputs)

        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    with st.spinner(f"Training for {epochs} epoch(s) …"):
        history = model.fit(X_tr, y_tr, epochs=epochs,
                            batch_size=64, validation_split=0.1, verbose=0)

    loss, acc = model.evaluate(X_te, y_te, verbose=0)
    st.success(f"✅ Test Accuracy: **{acc*100:.2f}%** | Loss: **{loss:.4f}**")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        ax.plot(history.history["accuracy"],     label="Train")
        ax.plot(history.history["val_accuracy"], label="Val")
        ax.set_title("Accuracy"); ax.legend(); st.pyplot(fig)
    with col2:
        fig2, ax2 = plt.subplots()
        ax2.plot(history.history["loss"],     label="Train")
        ax2.plot(history.history["val_loss"], label="Val")
        ax2.set_title("Loss"); ax2.legend(); st.pyplot(fig2)

    st.session_state["trans_model"] = model
    word_idx = imdb.get_word_index()
    st.session_state["trans_word_idx"] = word_idx

st.subheader("🔮 Predict a Review")
review = st.text_area("Enter a movie review:", "The movie was brilliantly crafted and deeply moving.")
if st.button("Classify"):
    if "trans_model" not in st.session_state:
        st.warning("Train the model first.")
    else:
        wi   = st.session_state["trans_word_idx"]
        toks = [min(wi.get(w.lower(), 2) + 3, vocab_size - 1) for w in review.split()]
        pad  = pad_sequences([toks], maxlen=max_len)
        pred = st.session_state["trans_model"].predict(pad, verbose=0)[0]
        label = "😊 Positive" if np.argmax(pred) == 1 else "😞 Negative"
        st.metric("Sentiment", label, f"Confidence: {max(pred)*100:.1f}%")

st.markdown("---")
st.markdown("**Key idea:** Multi-Head Self-Attention lets every token attend to every other token simultaneously — parallelizable unlike RNN/LSTM.")
