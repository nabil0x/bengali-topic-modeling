"""Stage 1: Preprocessing Ablation (RQ2).

Systematic comparison of 7 preprocessing strategies for Bengali text,
measuring LDA coherence impact.
"""
import json
import re
import time
import numpy as np
from gensim import corpora, models
from gensim.models import CoherenceModel
from config import (
    OUTPUT_DIR, RANDOM_STATE, BENGALI_STOPWORDS_MINIMAL,
    BENGALI_STOPWORDS_EXTENDED, tokenize_regex, tokenize_whitespace,
    remove_stopwords, bengali_stem, minimal_clean,
)


def compute_coherence(texts, dictionary, k):
    """Compute LDA C_v coherence for given texts/dictionary at k topics."""
    corpus = [dictionary.doc2bow(doc) for doc in texts]
    lda = models.LdaModel(
        corpus=corpus, id2word=dictionary, num_topics=k,
        random_state=RANDOM_STATE, passes=10,
    )
    cm = CoherenceModel(model=lda, texts=texts, dictionary=dictionary, coherence='c_v')
    return cm.get_coherence()


def _aggressive_clean(text):
    """Aggressive preprocessing: extended stopword removal."""
    if not isinstance(text, str):
        return ""
    text = minimal_clean(text)
    extra_stops = {
        'একটু', 'অনেক', 'খুবই', 'সব', 'নাকি', 'অথচ', 'তাহলে',
        'যেমন', 'মতন', 'আবার', 'আর', 'তাও', 'এমন',
        'বেশি', 'কম', 'বা', 'থেকেই', 'নাও', 'তো', 'তাতে',
        'এতে', 'যেটা', 'যেটি', 'যারা', 'যাদের', 'তাদের',
    }
    tokens = re.findall(r'[\u0980-\u09FF]+', text)
    tokens = [
        t for t in tokens
        if len(t) > 2
        and t not in BENGALI_STOPWORDS_EXTENDED
        and t not in extra_stops
    ]
    return ' '.join(tokens)


# ── Strategy definitions ──────────────────────────────────────

def strat_minimal(text):
    """S1: Regex tokenization + minimal stopwords."""
    tokens = tokenize_regex(text)
    return remove_stopwords(tokens, BENGALI_STOPWORDS_MINIMAL)


def strat_extended(text):
    """S2: Regex tokenization + extended stopwords."""
    tokens = tokenize_regex(text)
    return remove_stopwords(tokens, BENGALI_STOPWORDS_EXTENDED)


def strat_whitespace(text):
    """S3: Whitespace tokenization + minimal stopwords."""
    tokens = tokenize_whitespace(text)
    return remove_stopwords(tokens, BENGALI_STOPWORDS_MINIMAL)


def strat_stemmed(text):
    """S4: Regex + Bengali stemmer + minimal stopwords."""
    tokens = tokenize_regex(text)
    tokens = [bengali_stem(t) for t in tokens]
    return remove_stopwords(tokens, BENGALI_STOPWORDS_MINIMAL)


def strat_aggressive(text):
    """S5: Aggressive cleaning (previous paper version)."""
    cleaned = _aggressive_clean(text)
    return tokenize_regex(cleaned)


def strat_no_stopwords(text):
    """S6: Regex tokenization, no stopword removal."""
    return tokenize_regex(text)


def strat_raw(text):
    """S7: Raw Bengali (just URL/HTML/number removal)."""
    if not isinstance(text, str):
        return []
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[^\u0980-\u09FF\s]', ' ', text)
    return tokenize_regex(text)


ALL_STRATEGIES = {
    'S1_regex_minimal_stop': strat_minimal,
    'S2_regex_extended_stop': strat_extended,
    'S3_whitespace_minimal_stop': strat_whitespace,
    'S4_regex_stemmed_stop': strat_stemmed,
    'S5_aggressive_clean': strat_aggressive,
    'S6_no_stopwords': strat_no_stopwords,
    'S7_raw_bengali': strat_raw,
}


def run_preprocessing_ablation(df, k=15):
    """
    RQ2: Systematic comparison of preprocessing strategies.
    For each strategy, train LDA at K=k and measure coherence.
    """
    print("\n" + "=" * 70)
    print("STAGE 1: PREPROCESSING ABLATION (RQ2)")
    print("=" * 70)

    results = {}
    for name, strategy in ALL_STRATEGIES.items():
        t0 = time.time()
        tokens_series = df['combined'].apply(strategy)
        valid = tokens_series.apply(len) > 0
        texts = tokens_series[valid].tolist()

        dictionary = corpora.Dictionary(texts)
        dictionary.filter_extremes(no_below=5, no_above=0.5)
        texts_filtered = [
            [w for w in doc if w in dictionary.token2id] for doc in texts
        ]
        texts_filtered = [doc for doc in texts_filtered if len(doc) > 0]

        if len(texts_filtered) < 50:
            print(f"  {name}: SKIP (only {len(texts_filtered)} valid docs)")
            continue

        coherence = compute_coherence(texts_filtered, dictionary, k)
        all_tokens = [t for doc in texts_filtered for t in doc]
        n_unique = len(set(all_tokens))
        avg_len = float(np.mean([len(doc) for doc in texts_filtered]))
        elapsed = time.time() - t0

        results[name] = {
            'coherence_cv': round(coherence, 4),
            'n_docs': len(texts_filtered),
            'n_unique_tokens': n_unique,
            'avg_doc_length': round(avg_len, 1),
            'vocab_size': len(dictionary),
            'time_sec': round(elapsed, 1),
        }
        print(
            f"  {name}: Cv={coherence:.4f}, docs={len(texts_filtered)}, "
            f"vocab={len(dictionary)}, avg_len={avg_len:.1f}, time={elapsed:.1f}s"
        )

    with open(OUTPUT_DIR / "preprocessing_ablation.json", 'w') as f:
        json.dump(results, f, indent=2)

    print("\n  Preprocessing Ablation Summary (sorted by coherence):")
    print(f"  {'Strategy':<35} {'Cv':>10} {'Vocab':>8} {'AvgLen':>8} {'Docs':>6}")
    print("  " + "-" * 70)
    for name, r in sorted(results.items(), key=lambda x: -x[1]['coherence_cv']):
        print(
            f"  {name:<35} {r['coherence_cv']:>10.4f} {r['vocab_size']:>8} "
            f"{r['avg_doc_length']:>8.1f} {r['n_docs']:>6}"
        )

    return results
