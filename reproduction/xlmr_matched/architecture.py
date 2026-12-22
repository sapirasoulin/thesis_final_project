"""Feature extraction and XLM-R architecture from EXP-A v2, pinned at 992be217."""
import re, unicodedata
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from sklearn.feature_extraction.text import HashingVectorizer
from transformers import AutoModel

WS_RE = re.compile(r"\s+")
GREEK_RANGE_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")  # Greek + polytonic
ALNUM_RE = re.compile(r"[A-Za-z0-9\u0370-\u03FF\u1F00-\u1FFF]", re.UNICODE)

def count_diacritics(s: str) -> int:
    # combining marks = Mn
    s = unicodedata.normalize("NFD", s)
    return sum(1 for ch in s if unicodedata.category(ch) == "Mn")

def style_features(lang: str, text: str) -> np.ndarray:
    s = str(text)
    s = WS_RE.sub(" ", s).strip()

    n_chars = len(s)
    toks = s.split() if s else []
    n_tok = len(toks)

    tok_lens = [len(t) for t in toks] if toks else [0]
    avg_tok_len = float(np.mean(tok_lens))
    std_tok_len = float(np.std(tok_lens))
    long_tok_rate = float(np.mean([l >= 8 for l in tok_lens])) if toks else 0.0

    # lexical diversity
    uniq = len(set(toks)) if toks else 0
    ttr = (uniq / n_tok) if n_tok else 0.0

    # digit ratio (works cross-lingual)
    n_digits = sum(ch.isdigit() for ch in s)
    digit_ratio = n_digits / max(1, n_chars)

    # character diversity (distinct chars / length)
    distinct_chars = len(set(s)) if s else 0
    char_div = distinct_chars / max(1, n_chars)

    # greek signal features (still language-agnostic-ish)
    # diacritics density helps for Ancient Greek normalization differences and style
    diac = count_diacritics(s) if lang == "gr" else 0
    diac_ratio = diac / max(1, n_chars)

    # fraction of greek letters among alnum chars (sanity; for EN will be ~0)
    alnum = ALNUM_RE.findall(s)
    n_alnum = len(alnum)
    n_gr = len(GREEK_RANGE_RE.findall(s)) if s else 0
    greek_ratio = (n_gr / max(1, n_alnum)) if n_alnum else 0.0

    # NOTE: punctuation not used as core feature (you removed punctuation in GR)
    return np.array([
        n_chars,
        n_tok,
        avg_tok_len,
        std_tok_len,
        long_tok_rate,
        ttr,
        digit_ratio,
        char_div,
        diac_ratio,
        greek_ratio
    ], dtype=np.float32)

def build_style_matrix(df: pd.DataFrame) -> np.ndarray:
    feats = np.vstack([style_features(l, t) for l, t in zip(df["lang"].tolist(), df["text"].tolist())])
    return feats

CHAR_DIM = 4096  # אפשר 8192 אם יש לך זיכרון
char_vec = HashingVectorizer(
    analyzer="char",
    ngram_range=(3,5),
    n_features=CHAR_DIM,
    alternate_sign=False,   # חשוב ליציבות
    norm="l2",
    lowercase=False
)

def build_char_matrix(df: pd.DataFrame) -> np.ndarray:
    # HashingVectorizer מחזיר sparse; נהפוך ל-dense float16 כדי לחסוך RAM
    X = char_vec.transform(df["text"].astype(str).tolist())
    X = X.astype(np.float32).toarray().astype(np.float16)
    return X

LANG2ID = {"en": 0, "gr": 1}

class MultiBranchDS(Dataset):
    def __init__(self, df, X_style, X_char):
        self.df = df.reset_index(drop=True)
        self.X_style = X_style
        self.X_char = X_char

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        lang = str(r["lang"]).lower()
        return {
            "text": str(r["text"]),
            "y": int(r["y"]),
            "lang_id": LANG2ID[lang],
            "style": self.X_style[idx],      # (style_dim,)
            "char": self.X_char[idx],        # (char_dim,) float16
        }

def mean_pool(hidden, attn_mask):
    mask = attn_mask.unsqueeze(-1).type_as(hidden)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

def grl(x, alpha=1.0):
    return GradReverse.apply(x, alpha)

class XLMR_StyleChar_Adv(nn.Module):
    def __init__(self, model_name, style_dim, char_dim, style_h=32, char_h=128, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size

        # Style branch (small MLP)
        self.style_mlp = nn.Sequential(
            nn.Linear(style_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, style_h),
        )

        # Char branch (projection + nonlinearity)
        self.char_mlp = nn.Sequential(
            nn.Linear(char_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, char_h),
        )

        # Gates start low to avoid hurting early
        self.g_style = nn.Parameter(torch.tensor(-1.0))  # sigmoid ~ 0.27
        self.g_char  = nn.Parameter(torch.tensor(-1.0))

        fused_dim = h + style_h + char_h
        self.ln = nn.LayerNorm(fused_dim)
        self.drop = nn.Dropout(dropout)

        self.rewrite_head = nn.Linear(fused_dim, 2)
        self.lang_head    = nn.Linear(fused_dim, 2)

    def forward(self, tok, style_vec, char_vec, grl_alpha=1.0):
        out = self.encoder(**tok, return_dict=True)
        h_text = mean_pool(out.last_hidden_state, tok["attention_mask"])

        h_style = self.style_mlp(style_vec)
        h_char  = self.char_mlp(char_vec)

        gs = torch.sigmoid(self.g_style)
        gc = torch.sigmoid(self.g_char)

        fused = torch.cat([h_text, gs * h_style, gc * h_char], dim=-1)
        fused = self.drop(self.ln(fused))

        logits_y = self.rewrite_head(fused)
        logits_lang = self.lang_head(grl(fused, grl_alpha))
        return logits_y, logits_lang


