from collections import Counter
from pathlib import Path
import math
import random
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim


st.set_page_config(
    page_title="NLP Project 3 - Khmer Word Embeddings",
    page_icon="🏛️",
    layout="wide",
)

EMBEDDING_DIM = 50
WINDOW_SIZE = 4
NEG_SAMPLES = 2
N_GRAM = 5
HIDDEN_SIZE = 512
MIN_FREQ = 10
SEED = 42
DEFAULT_CORPUS = Path(__file__).with_name("temples.txt")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─── LIGHT THEME CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Force light background everywhere */
.stApp { background-color: #F8F9FB !important; }
.stApp > header { background-color: #FFFFFF !important; border-bottom: 1px solid #E2E8F0; }
.block-container { background-color: #F8F9FB !important; padding-top: 1.5rem; }

/* Sidebar light */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] * { color: #1F2937 !important; }
section[data-testid="stSidebar"] code {
    color: #1E3A5F !important;
    background: #EFF6FF !important;
}

/* Metrics */
.stMetric {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-left: 4px solid #2563EB !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
}
.stMetric [data-testid="stMetricLabel"] { color: #6B7280 !important; font-weight: 600 !important; }
.stMetric [data-testid="stMetricValue"] { color: #111827 !important; font-weight: 800 !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #FFFFFF;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] { color: #374151 !important; }
.stTabs [aria-selected="true"] { background: #EFF6FF !important; color: #1E3A5F !important; font-weight: 700 !important; }

/* Hero */
.khmer-hero {
    background: linear-gradient(135deg, #EFF6FF, #F0FDF4);
    border: 1px solid #BFDBFE;
    border-radius: 12px;
    padding: 2rem 2.4rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 2px 8px rgba(37,99,235,0.08);
}
.khmer-hero h1 { color: #1E3A5F; font-size: 2.2rem; margin: 0 0 0.5rem 0; }
.khmer-hero p  { color: #475569; font-size: 1rem; margin: 0; }
.hero-chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem; }
.hero-chip {
    background: #FFFFFF;
    border: 1px solid #BFDBFE;
    color: #1E3A5F;
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.85rem;
    font-weight: 600;
}

/* Arch box */
.arch-box {
    background: #1E293B;
    color: #E2E8F0;
    border-radius: 8px;
    padding: 16px;
    font-family: ui-monospace, monospace;
    font-size: 13px;
    border-left: 4px solid #2563EB;
    margin-top: 12px;
}

/* Section label */
.section-label {
    font-size: 0.75rem;
    font-weight: 700;
    color: #9CA3AF;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_khmer_tokenizer():
    try:
        from khmernltk import word_tokenize
    except Exception:
        return None
    return word_tokenize


class SkipGram(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embeddings_center = nn.Embedding(vocab_size, embedding_dim)
        self.embeddings_context = nn.Embedding(vocab_size, embedding_dim)
        nn.init.uniform_(self.embeddings_center.weight, -0.1, 0.1)
        nn.init.uniform_(self.embeddings_context.weight, -0.1, 0.1)

    def forward(self, center, context, negatives):
        v_center = self.embeddings_center(center)
        v_context = self.embeddings_context(context)
        v_neg = self.embeddings_context(negatives)
        pos = torch.log(torch.sigmoid(torch.sum(v_center * v_context, dim=1)) + 1e-10)
        neg = torch.log(
            torch.sigmoid(-torch.bmm(v_neg, v_center.unsqueeze(2)).squeeze(2)) + 1e-10
        ).sum(dim=1)
        return -(pos + neg).mean()


class NeuralLMFixed(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, n_gram, pretrained):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding.weight = nn.Parameter(
            torch.tensor(pretrained, dtype=torch.float32), requires_grad=False,
        )
        self.hidden = nn.Linear(n_gram * embedding_dim, hidden_size)
        self.sigmoid = nn.Sigmoid()
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x).view(x.size(0), -1)
        return self.output(self.sigmoid(self.hidden(embedded)))


class NeuralLMLearned(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, n_gram):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        self.hidden = nn.Linear(n_gram * embedding_dim, hidden_size)
        self.sigmoid = nn.Sigmoid()
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x).view(x.size(0), -1)
        return self.output(self.sigmoid(self.hidden(embedded)))


def tokenize_corpus(corpus_text, word_tokenize):
    raw_tokens = word_tokenize(corpus_text)
    khmer_tokens = [
        token for token in raw_tokens
        if re.match(r"^[\u1780-\u17FF]+$", token) and token.strip() and token != "។"
    ]
    freq = Counter(khmer_tokens)
    vocab = sorted([word for word, count in freq.items() if count >= MIN_FREQ])
    word2idx = {word: i for i, word in enumerate(vocab)}
    idx2word = {i: word for word, i in word2idx.items()}
    filtered = [token for token in khmer_tokens if token in word2idx]
    return raw_tokens, khmer_tokens, freq, vocab, word2idx, idx2word, filtered


def build_neg_sampling_table(word_freq, vocab, power=0.75):
    weights = np.array([word_freq.get(word, 0) for word in vocab], dtype=np.float32) ** power
    return weights / weights.sum()


def get_negative_samples(center, context, neg_probs, k):
    samples = []
    while len(samples) < k:
        candidate = np.random.choice(len(neg_probs), p=neg_probs)
        if candidate != center and candidate != context:
            samples.append(candidate)
    return samples


def generate_skipgram_pairs(tokens, word2idx, window_size):
    token_ids = [word2idx[token] for token in tokens]
    pairs = []
    for i, center in enumerate(token_ids):
        start = max(0, i - window_size)
        end = min(len(token_ids), i + window_size + 1)
        for j in range(start, end):
            if i != j:
                pairs.append((center, token_ids[j]))
    return pairs


def prepare_skipgram_batches(pairs, neg_probs, k, batch_size):
    random.shuffle(pairs)
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i: i + batch_size]
        centers = torch.tensor([p[0] for p in batch], dtype=torch.long)
        contexts = torch.tensor([p[1] for p in batch], dtype=torch.long)
        negatives = torch.tensor(
            [get_negative_samples(p[0], p[1], neg_probs, k) for p in batch], dtype=torch.long,
        )
        yield centers, contexts, negatives


def build_ngram_dataset(tokens, word2idx, n):
    token_ids = [word2idx[token] for token in tokens if token in word2idx]
    x_data, y_data = [], []
    for i in range(n, len(token_ids)):
        x_data.append(token_ids[i - n: i])
        y_data.append(token_ids[i])
    return np.array(x_data), np.array(y_data)


def most_similar(word, embeddings, word2idx, idx2word, top_n=8):
    if word not in word2idx:
        return []
    idx = word2idx[word]
    vec = embeddings[idx]
    norms = np.linalg.norm(embeddings, axis=1)
    sims = embeddings @ vec / (norms * np.linalg.norm(vec) + 1e-10)
    sims[idx] = -1
    top = np.argsort(sims)[::-1][:top_n]
    return [(idx2word[i], float(sims[i])) for i in top]


def predict_next_word(context_words, model, word2idx, idx2word, top_k=8):
    context_ids = [word2idx.get(word, 0) for word in context_words[-N_GRAM:]]
    while len(context_ids) < N_GRAM:
        context_ids = [0] + context_ids
    x = torch.tensor([context_ids], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top = torch.argsort(probs, descending=True)[:top_k]
    return [(idx2word[i.item()], float(probs[i.item()]) * 100) for i in top]


def plot_loss(losses, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(1, len(losses) + 1)), y=losses, mode="lines", line=dict(color="#2563EB")))
    fig.update_layout(template="plotly_white", height=360, title=title, xaxis_title="Epoch", yaxis_title="Loss")
    return fig


def plot_lm_curves(train_losses, val_losses, title):
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"{title} Loss", "Validation Perplexity"))
    epochs = list(range(1, len(train_losses) + 1))
    perplexity = [math.exp(min(loss, 100)) for loss in val_losses]
    fig.add_trace(go.Scatter(x=epochs, y=train_losses, mode="lines", name="Train", line=dict(color="#2563eb")), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=val_losses, mode="lines", name="Validation", line=dict(color="#dc2626")), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=perplexity, mode="lines", name="Perplexity", line=dict(color="#16a34a")), row=1, col=2)
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Perplexity", row=1, col=2)
    fig.update_layout(template="plotly_white", height=380)
    return fig


def plot_pca_scatter(points, vocab, title, color="#2563EB"):
    fig = go.Figure(go.Scatter(
        x=points[:, 0], y=points[:, 1],
        mode="markers+text",
        text=vocab,
        textposition="top center",
        marker=dict(color=color, size=7, opacity=0.78)
    ))
    fig.update_layout(template="plotly_white", height=560, title=title)
    return fig


# ─── Session state defaults ───────────────────────────────────────────────────
defaults = {
    "trained": False, "corpus_text": None, "vocab": None, "w2i": None,
    "i2w": None, "freq": None, "raw_token_count": 0, "khmer_token_count": 0,
    "filtered_tokens": None, "emb_sg": None, "emb_learned": None,
    "sg_losses": None, "lm1_train": None, "lm1_val": None,
    "lm2_train": None, "lm2_val": None, "model_fixed": None, "model_learned": None,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<section class="khmer-hero">
  <h1>🏛️ Khmer Word Embeddings</h1>
  <p>NLP Mini Project 3 · Skip-gram · PCA · Fixed vs Learned Neural LM</p>
  <div class="hero-chip-row">
    <span class="hero-chip">ខ្មែរ NLP</span>
    <span class="hero-chip">Skip-gram</span>
    <span class="hero-chip">PCA</span>
    <span class="hero-chip">Fixed vs Learned LM</span>
  </div>
</section>
""", unsafe_allow_html=True)

word_tokenize = load_khmer_tokenizer()
if word_tokenize is None:
    st.error("khmer-nltk is not installed. Run `pip install khmernltk`, then restart Streamlit.")
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("---")
    st.write(f"**Embedding dim:** `{EMBEDDING_DIM}`")
    st.write(f"**Window size:** `±{WINDOW_SIZE}`")
    st.write(f"**Negative samples:** `{NEG_SAMPLES}`")
    st.write(f"**N-gram context:** `{N_GRAM}`")
    st.write(f"**Hidden size:** `{HIDDEN_SIZE}`")
    st.write(f"**Min frequency:** `{MIN_FREQ}`")

tab_setup, tab_skipgram, tab_pca, tab_fixed, tab_learned, tab_compare = st.tabs(
    ["Setup & Train", "Skip-gram", "PCA", "Fixed LM", "Learned LM", "Compare & Demo"]
)

# ══════════════════════════════════════════════════════════════════════
# TAB 1: SETUP & TRAIN
# ══════════════════════════════════════════════════════════════════════
with tab_setup:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("📂 Corpus")
        uploaded = st.file_uploader("Upload a Khmer corpus .txt file", type=["txt"])
        if uploaded is not None:
            st.session_state.corpus_text = uploaded.read().decode("utf-8")
        elif st.session_state.corpus_text is None and DEFAULT_CORPUS.exists():
            st.session_state.corpus_text = DEFAULT_CORPUS.read_text(encoding="utf-8")

        if st.session_state.corpus_text:
            st.success(f"✅ Loaded corpus: {len(st.session_state.corpus_text):,} characters")
            st.text_area("Preview", st.session_state.corpus_text[:500], height=150)
        else:
            st.info("Upload a corpus, or keep `temples.txt` beside `app.py`.")

    with right:
        st.subheader("🔧 Hyperparameters")
        sg_epochs  = st.slider("Skip-gram epochs", 20, 300, 100, 20)
        lm_epochs  = st.slider("Language-model epochs", 10, 100, 50, 10)
        batch_sg   = st.select_slider("Skip-gram batch size", [128, 256, 512], value=512)
        batch_lm   = st.select_slider("LM batch size", [64, 128, 256], value=128)
        lr_sg      = st.select_slider("Skip-gram learning rate", [0.001, 0.005, 0.01, 0.05], value=0.01)
        lr_lm      = st.select_slider("LM learning rate", [0.0001, 0.0005, 0.001, 0.005], value=0.001)

    if st.session_state.corpus_text and st.button("🚀 Train All Models", type="primary", use_container_width=True):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        progress = st.progress(0)
        status = st.empty()

        status.info("Tokenizing and building vocabulary...")
        raw_tokens, khmer_tokens, freq, vocab, w2i, i2w, filtered = tokenize_corpus(
            st.session_state.corpus_text, word_tokenize
        )
        if len(vocab) == 0 or len(filtered) <= N_GRAM:
            st.error("Not enough Khmer tokens after filtering.")
            st.stop()

        st.session_state.update({
            "vocab": vocab, "w2i": w2i, "i2w": i2w, "freq": freq,
            "raw_token_count": len(raw_tokens),
            "khmer_token_count": len(khmer_tokens),
            "filtered_tokens": filtered,
        })
        progress.progress(10)

        status.info("Training Skip-gram embeddings...")
        pairs     = generate_skipgram_pairs(filtered, w2i, WINDOW_SIZE)
        neg_probs = build_neg_sampling_table(freq, vocab)
        model_sg  = SkipGram(len(vocab), EMBEDDING_DIM)
        opt_sg    = optim.Adam(model_sg.parameters(), lr=lr_sg)
        sg_losses = []
        for epoch in range(sg_epochs):
            epoch_loss = 0.0
            batches = list(prepare_skipgram_batches(pairs, neg_probs, NEG_SAMPLES, batch_sg))
            for centers, contexts, negatives in batches:
                opt_sg.zero_grad()
                loss = model_sg(centers, contexts, negatives)
                loss.backward()
                opt_sg.step()
                epoch_loss += loss.item()
            sg_losses.append(epoch_loss / max(1, len(batches)))
            progress.progress(10 + int((epoch + 1) / sg_epochs * 30))

        emb_sg = model_sg.embeddings_center.weight.detach().numpy()
        st.session_state.update({"emb_sg": emb_sg, "sg_losses": sg_losses})

        status.info("Building n-gram dataset...")
        x_data, y_data = build_ngram_dataset(filtered, w2i, N_GRAM)
        split   = int(0.8 * len(x_data))
        x_train = torch.tensor(x_data[:split], dtype=torch.long)
        y_train = torch.tensor(y_data[:split], dtype=torch.long)
        x_val   = torch.tensor(x_data[split:], dtype=torch.long)
        y_val   = torch.tensor(y_data[split:], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()
        progress.progress(45)

        status.info("Training Fixed-embedding LM...")
        fixed     = NeuralLMFixed(len(vocab), EMBEDDING_DIM, HIDDEN_SIZE, N_GRAM, emb_sg)
        opt_fixed = optim.Adam([p for p in fixed.parameters() if p.requires_grad], lr=lr_lm)
        fixed_train, fixed_val = [], []
        for epoch in range(lm_epochs):
            fixed.train()
            perm = torch.randperm(len(x_train))
            epoch_loss = 0.0
            for i in range(0, len(x_train), batch_lm):
                xb = x_train[perm[i: i + batch_lm]]
                yb = y_train[perm[i: i + batch_lm]]
                opt_fixed.zero_grad()
                loss = criterion(fixed(xb), yb)
                loss.backward()
                opt_fixed.step()
                epoch_loss += loss.item()
            fixed.eval()
            with torch.no_grad():
                val_loss = criterion(fixed(x_val), y_val).item()
            fixed_train.append(epoch_loss / max(1, math.ceil(len(x_train) / batch_lm)))
            fixed_val.append(val_loss)
            progress.progress(45 + int((epoch + 1) / lm_epochs * 25))

        st.session_state.update({"model_fixed": fixed, "lm1_train": fixed_train, "lm1_val": fixed_val})

        status.info("Training Learned-embedding LM...")
        learned     = NeuralLMLearned(len(vocab), EMBEDDING_DIM, HIDDEN_SIZE, N_GRAM)
        opt_learned = optim.Adam(learned.parameters(), lr=lr_lm)
        learned_train, learned_val = [], []
        for epoch in range(lm_epochs):
            learned.train()
            perm = torch.randperm(len(x_train))
            epoch_loss = 0.0
            for i in range(0, len(x_train), batch_lm):
                xb = x_train[perm[i: i + batch_lm]]
                yb = y_train[perm[i: i + batch_lm]]
                opt_learned.zero_grad()
                loss = criterion(learned(xb), yb)
                loss.backward()
                opt_learned.step()
                epoch_loss += loss.item()
            learned.eval()
            with torch.no_grad():
                val_loss = criterion(learned(x_val), y_val).item()
            learned_train.append(epoch_loss / max(1, math.ceil(len(x_train) / batch_lm)))
            learned_val.append(val_loss)
            progress.progress(70 + int((epoch + 1) / lm_epochs * 29))

        st.session_state.update({
            "trained": True,
            "model_learned": learned,
            "emb_learned": learned.embedding.weight.detach().numpy(),
            "lm2_train": learned_train,
            "lm2_val": learned_val,
        })
        progress.progress(100)
        status.success("✅ Training complete! Explore the tabs above.")

    if st.session_state.trained:
        st.markdown("---")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Raw tokens",    f"{st.session_state.raw_token_count:,}")
        c2.metric("Khmer tokens",  f"{st.session_state.khmer_token_count:,}")
        c3.metric("Vocabulary",    len(st.session_state.vocab))
        c4.metric("Fixed LM PPL (Best)",   f"{math.exp(min(min(st.session_state.lm1_val), 100)):.1f}")
        c5.metric("Learned LM PPL (Best)", f"{math.exp(min(min(st.session_state.lm2_val), 100)):.1f}")


# ══════════════════════════════════════════════════════════════════════
# TAB 2: SKIP-GRAM
# ══════════════════════════════════════════════════════════════════════
with tab_skipgram:
    st.subheader("Part I — Skip-gram Word Embeddings")
    if not st.session_state.trained:
        st.info("Train the models first in Setup & Train.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Vocabulary",      len(st.session_state.vocab))
        c2.metric("Embedding dim",   EMBEDDING_DIM)
        c3.metric("Window",          f"±{WINDOW_SIZE}")
        c4.metric("Neg. samples (k)",NEG_SAMPLES)
        c5.metric("Final loss",      f"{st.session_state.sg_losses[-1]:.4f}")

        left, right = st.columns([1.25, 1])
        with left:
            st.plotly_chart(plot_loss(st.session_state.sg_losses, "Skip-gram Training Loss"), use_container_width=True)
        with right:
            query = st.selectbox("Find similar words", st.session_state.vocab, key="sim_sg")
            sims  = most_similar(query, st.session_state.emb_sg, st.session_state.w2i, st.session_state.i2w)
            fig = go.Figure(go.Bar(
                x=[s for _, s in sims], y=[w for w, _ in sims],
                orientation="h", marker_color="#2563EB"
            ))
            fig.update_layout(template="plotly_white", height=360,
                              yaxis=dict(autorange="reversed"), xaxis_title="Cosine Similarity")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Top word frequencies**")
        df = pd.DataFrame({
            "word": st.session_state.vocab,
            "frequency": [st.session_state.freq[w] for w in st.session_state.vocab]
        }).sort_values("frequency", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
        df.index.name = "rank"
        st.dataframe(df, use_container_width=True, height=320)


# ══════════════════════════════════════════════════════════════════════
# TAB 3: PCA
# ══════════════════════════════════════════════════════════════════════
with tab_pca:
    st.subheader("Part II — PCA Dimensionality Reduction and 2D Visualization")
    if not st.session_state.trained:
        st.info("Train the models first.")
    else:
        pca    = PCA(n_components=2, random_state=SEED)
        points = pca.fit_transform(st.session_state.emb_sg)
        var1   = pca.explained_variance_ratio_[0] * 100
        var2   = pca.explained_variance_ratio_[1] * 100
        df = pd.DataFrame({
            "PC1":  points[:, 0],
            "PC2":  points[:, 1],
            "word": st.session_state.vocab,
            "freq": [st.session_state.freq[w] for w in st.session_state.vocab],
        })
        c1, c2, c3 = st.columns(3)
        c1.metric("PC1 variance",   f"{var1:.4f}%")
        c2.metric("PC2 variance",   f"{var2:.4f}%")
        c3.metric("Total retained", f"{var1 + var2:.4f}%")

        fig = px.scatter(
            df, x="PC1", y="PC2",
            text="word",
            size="freq",
            size_max=30,
            hover_data={"freq": True, "PC1": ":.3f", "PC2": ":.3f"},
            title=(f"<b>Skip-gram Word Embeddings — PCA 2D Visualization</b><br>"
                   f"<sup>Variance explained: PC1={var1:.1f}%, PC2={var2:.1f}%, "
                   f"Total={var1+var2:.1f}%</sup>"),
            labels={"PC1": f"PC1 ({var1:.1f}%)", "PC2": f"PC2 ({var2:.1f}%)"},
            template="plotly_white",
        )
        fig.update_traces(
            mode="markers+text",
            textposition="top center",
            textfont=dict(size=10, color="rgba(0,0,0,0.8)"),
            marker=dict(color="#2563EB", opacity=0.75, line=dict(width=1, color="white")),
        )
        fig.update_layout(
            height=650,
            title_x=0.5,
            title_font_size=15,
            plot_bgcolor="white",
            margin=dict(l=50, r=50, t=80, b=50),
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)", zeroline=True, zerolinecolor="rgba(0,0,0,0.1)")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)", zeroline=True, zerolinecolor="rgba(0,0,0,0.1)")
        st.plotly_chart(fig, use_container_width=True)


        


# ══════════════════════════════════════════════════════════════════════
# TAB 4: FIXED LM
# ══════════════════════════════════════════════════════════════════════
with tab_fixed:
    st.subheader("Part III — Neural LM With Fixed Embeddings")
    if not st.session_state.trained:
        st.info("Train the models first.")
    else:
        best_epoch_fixed = int(np.argmin(st.session_state.lm1_val)) + 1
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final val loss",      f"{st.session_state.lm1_val[-1]:.4f}")
        c2.metric("Best val loss",       f"{min(st.session_state.lm1_val):.4f}")
        c3.metric("Best epoch",          best_epoch_fixed)
        c4.metric("Embedding trainable", "No")

        st.plotly_chart(
            plot_lm_curves(st.session_state.lm1_train, st.session_state.lm1_val, "Fixed LM"),
            use_container_width=True
        )

        st.markdown(f"""
        <div class="arch-box">
        Input {N_GRAM} words &rarr; frozen Skip-gram embeddings ({EMBEDDING_DIM}D each)<br>
        Concatenate &rarr; {N_GRAM * EMBEDDING_DIM} features<br>
        Linear({N_GRAM * EMBEDDING_DIM} &rarr; {HIDDEN_SIZE}) + Sigmoid<br>
        Linear({HIDDEN_SIZE} &rarr; vocab_size) &rarr; next-word probabilities
        </div>
        """, unsafe_allow_html=True)

        # ── PCA of Fixed LM embeddings (= Skip-gram embeddings, frozen) ──
        st.divider()
        st.markdown("#### Fixed LM Embeddings PCA")
        st.caption("Since embeddings are frozen, this is identical to the Skip-gram PCA in Part II.")
        emb_fixed_lm = st.session_state.model_fixed.embedding.weight.detach().numpy()
        pca_fixed    = PCA(n_components=2, random_state=SEED)
        pts_fixed    = pca_fixed.fit_transform(emb_fixed_lm)

        c1, c2, c3 = st.columns(3)
        c1.metric("Shape",          f"{emb_fixed_lm.shape}")
        c2.metric("PC1 + PC2",      f"{pca_fixed.explained_variance_ratio_.sum()*100:.2f}%")
        c3.metric("Embedding type", "Frozen (Skip-gram)")

        st.plotly_chart(
            plot_pca_scatter(pts_fixed, st.session_state.vocab,
                             "Fixed LM Embeddings PCA (= Skip-gram)", color="#2563EB"),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════
# TAB 5: LEARNED LM
# ══════════════════════════════════════════════════════════════════════
with tab_learned:
    st.subheader("Part IV — Neural LM With Learned Embeddings")
    if not st.session_state.trained:
        st.info("Train the models first.")
    else:
        best_epoch_learned = int(np.argmin(st.session_state.lm2_val)) + 1
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final val loss",      f"{st.session_state.lm2_val[-1]:.4f}")
        c2.metric("Best val loss",       f"{min(st.session_state.lm2_val):.4f}")
        c3.metric("Best epoch",          best_epoch_learned)
        c4.metric("Embedding trainable", "Yes")

        st.plotly_chart(
            plot_lm_curves(st.session_state.lm2_train, st.session_state.lm2_val, "Learned LM"),
            use_container_width=True
        )

        st.divider()
        st.markdown("#### Learned LM Embeddings PCA")
        emb_learned = st.session_state.emb_learned
        pca_learned = PCA(n_components=2, random_state=SEED)
        pts_learned = pca_learned.fit_transform(emb_learned)

        c1, c2, c3 = st.columns(3)
        c1.metric("Shape",          f"{emb_learned.shape}")
        c2.metric("PC1 + PC2",      f"{pca_learned.explained_variance_ratio_.sum()*100:.2f}%")
        c3.metric("Embedding type", "Learned from scratch")

        st.plotly_chart(
            plot_pca_scatter(pts_learned, st.session_state.vocab,
                             "Learned LM Embeddings PCA", color="#E11D48"),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════
# TAB 6: COMPARE & DEMO
# ══════════════════════════════════════════════════════════════════════
with tab_compare:
    st.subheader("Compare & Demo")
    if not st.session_state.trained:
        st.info("Train the models first.")
    else:
        # ── PCA side-by-side comparison ──
        st.markdown("#### PCA Comparison: Skip-gram vs Learned LM")
        pca_sg  = PCA(n_components=2, random_state=SEED)
        pts_sg  = pca_sg.fit_transform(st.session_state.emb_sg)
        pca_lm  = PCA(n_components=2, random_state=SEED)
        pts_lm  = pca_lm.fit_transform(st.session_state.emb_learned)

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(
                f"Skip-gram Embeddings (Part I)<br>PCA retains {pca_sg.explained_variance_ratio_.sum()*100:.1f}% variance",
                f"Learned LM Embeddings (Part IV)<br>PCA retains {pca_lm.explained_variance_ratio_.sum()*100:.1f}% variance",
            )
        )
        fig.add_trace(go.Scatter(
            x=pts_sg[:, 0], y=pts_sg[:, 1], mode="markers+text",
            text=st.session_state.vocab, textposition="top center",
            marker=dict(color="#2563EB", size=6, opacity=0.75), name="Skip-gram"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=pts_lm[:, 0], y=pts_lm[:, 1], mode="markers+text",
            text=st.session_state.vocab, textposition="top center",
            marker=dict(color="#E11D48", size=6, opacity=0.75), name="Learned LM"
        ), row=1, col=2)
        fig.update_layout(template="plotly_white", height=560,
                          title="Word Embeddings Comparison: Skip-gram vs Learned from Scratch")
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ── Cosine similarity ──
        query = st.selectbox("Find similar words (Skip-gram)", st.session_state.vocab, key="cmp_word")
        sims  = most_similar(query, st.session_state.emb_sg, st.session_state.w2i, st.session_state.i2w)
        fig2  = go.Figure(go.Bar(
            x=[s for _, s in sims], y=[w for w, _ in sims],
            orientation="h", marker_color="#2563EB"
        ))
        fig2.update_layout(
            template="plotly_white", height=380,
            title=f"Most Similar to '{query}' — Cosine Similarity",
            yaxis=dict(autorange="reversed"), xaxis_title="Cosine Similarity"
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # ── Next-word prediction ──
        st.markdown("#### Next-word Prediction")
        default_words = ["ប្រាសាទ", "អង្គរ", "វត្ត", "ត្រូវ", "បាន"]
        safe_defaults = [w if w in st.session_state.vocab else st.session_state.vocab[0] for w in default_words]
        cols    = st.columns(5)
        context = []
        for i, col in enumerate(cols):
            options     = ["-"] + st.session_state.vocab
            default_idx = options.index(safe_defaults[i]) if safe_defaults[i] in options else 0
            word        = col.selectbox(f"w{i + 1}", options, index=default_idx, key=f"context_{i}")
            if word != "-":
                context.append(word)

        c1, c2 = st.columns(2)
        if c1.button("🔵 Predict — Fixed LM", use_container_width=True):
            preds = predict_next_word(context, st.session_state.model_fixed, st.session_state.w2i, st.session_state.i2w)
            fig_p = go.Figure(go.Bar(
                x=[p for _, p in preds], y=[w for w, _ in preds],
                orientation="h", marker_color="#2563EB",
                text=[f"{p:.2f}%" for _, p in preds], textposition="outside"
            ))
            fig_p.update_layout(template="plotly_white", height=360,
                                 title="Fixed LM — Top Predictions",
                                 yaxis=dict(autorange="reversed"), xaxis_title="Probability (%)")
            c1.plotly_chart(fig_p, use_container_width=True)

        if c2.button("🔴 Predict — Learned LM", use_container_width=True):
            preds = predict_next_word(context, st.session_state.model_learned, st.session_state.w2i, st.session_state.i2w)
            fig_p = go.Figure(go.Bar(
                x=[p for _, p in preds], y=[w for w, _ in preds],
                orientation="h", marker_color="#E11D48",
                text=[f"{p:.2f}%" for _, p in preds], textposition="outside"
            ))
            fig_p.update_layout(template="plotly_white", height=360,
                                 title="Learned LM — Top Predictions",
                                 yaxis=dict(autorange="reversed"), xaxis_title="Probability (%)")
            c2.plotly_chart(fig_p, use_container_width=True)

        st.divider()

        # ── Summary table ──
        best_fixed_epoch   = int(np.argmin(st.session_state.lm1_val)) + 1
        best_learned_epoch = int(np.argmin(st.session_state.lm2_val)) + 1
        summary = pd.DataFrame({
            "Model":               ["Fixed LM (Part III)", "Learned LM (Part IV)"],
            "Final Val Loss":      [f"{st.session_state.lm1_val[-1]:.4f}", f"{st.session_state.lm2_val[-1]:.4f}"],
            "Best Val Loss":       [f"{min(st.session_state.lm1_val):.4f}", f"{min(st.session_state.lm2_val):.4f}"],
            "Best Epoch":          [best_fixed_epoch, best_learned_epoch],
            "PPL at Best":         [
                f"{math.exp(min(min(st.session_state.lm1_val), 100)):.2f}",
                f"{math.exp(min(min(st.session_state.lm2_val), 100)):.2f}",
            ],
            "Embedding Trainable": ["No (Frozen)", "Yes (Learned)"],
            "PCA Variance (2D)":   [
                f"{pca_sg.explained_variance_ratio_.sum()*100:.2f}%",
                f"{pca_lm.explained_variance_ratio_.sum()*100:.2f}%",
            ],
        })
        st.markdown("#### Model Comparison Summary")
        st.caption("ℹ️ Skip-gram uses negative sampling loss — not comparable to LM cross-entropy losses.")
        st.dataframe(summary, use_container_width=True)