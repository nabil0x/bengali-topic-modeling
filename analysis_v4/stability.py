"""Stage 3: Topic Stability Analysis.

Run LDA across 20 random seeds, measure topic overlap via Jaccard similarity.
BERTopic stability measured via embedding-based clustering consistency.
"""
import json
import time
import numpy as np
from gensim import corpora, models
from gensim.models import CoherenceModel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from collections import Counter

from config import OUTPUT_DIR, RANDOM_STATE, N_SEEDS


def _jaccard_similarity(set_a, set_b):
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def _best_matching_topics(topics_a, topics_b):
    """Find best-matching topic pairs between two sets using Jaccard."""
    matches = []
    used_b = set()
    for i, words_a in enumerate(topics_a):
        set_a = set(words_a)
        best_j = 0.0
        best_idx = -1
        for j, words_b in enumerate(topics_b):
            if j in used_b:
                continue
            j_sim = _jaccard_similarity(set_a, set(words_b))
            if j_sim > best_j:
                best_j = j_sim
                best_idx = j
        matches.append({
            'topic_a': i,
            'topic_b': best_idx,
            'jaccard': round(best_j, 4),
        })
        if best_idx >= 0:
            used_b.add(best_idx)
    return matches


def run_lda_stability(df, n_seeds=N_SEEDS, k=15):
    """
    Run LDA with different random seeds and measure topic stability.
    Returns per-seed topic lists and aggregate stability metrics.
    """
    print("\n" + "=" * 70)
    print("STAGE 3: TOPIC STABILITY ANALYSIS")
    print("=" * 70)
    print(f"\n  --- LDA Stability ({n_seeds} seeds, K={k}) ---")

    texts = df['tokens'].tolist()
    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    texts_filtered = [
        [w for w in doc if w in dictionary.token2id] for doc in texts
    ]
    texts_filtered = [doc for doc in texts_filtered if len(doc) > 0]
    gensim_corpus = [dictionary.doc2bow(doc) for doc in texts_filtered]

    seed_topics = {}
    t0 = time.time()

    for seed in range(n_seeds):
        lda = models.LdaModel(
            corpus=gensim_corpus, id2word=dictionary,
            num_topics=k, random_state=seed, passes=15,
        )
        topics = []
        for idx in range(k):
            words = [w for w, _ in lda.show_topic(idx, topn=10)]
            topics.append(words)
        seed_topics[seed] = topics

        topic_words_str = [', '.join(t[:5]) for t in topics[:3]]
        print(f"    Seed {seed:2d}: {topic_words_str[0]} ...")

    elapsed = time.time() - t0
    print(f"    Completed in {elapsed:.1f}s")

    # Compute pairwise Jaccard between all seed pairs
    pairwise_jaccards = []
    seed_keys = sorted(seed_topics.keys())
    for i in range(len(seed_keys)):
        for j in range(i + 1, len(seed_keys)):
            matches = _best_matching_topics(seed_topics[seed_keys[i]], seed_topics[seed_keys[j]])
            avg_jaccard = np.mean([m['jaccard'] for m in matches])
            pairwise_jaccards.append({
                'seed_a': seed_keys[i],
                'seed_b': seed_keys[j],
                'avg_jaccard': round(float(avg_jaccard), 4),
            })

    # Aggregate stability
    all_jaccards = [p['avg_jaccard'] for p in pairwise_jaccards]
    stability = {
        'mean_jaccard': round(float(np.mean(all_jaccards)), 4),
        'std_jaccard': round(float(np.std(all_jaccards)), 4),
        'min_jaccard': round(float(np.min(all_jaccards)), 4),
        'max_jaccard': round(float(np.max(all_jaccards)), 4),
        'median_jaccard': round(float(np.median(all_jaccards)), 4),
        'n_pairs': len(pairwise_jaccards),
    }

    # Per-topic stability: for each topic position, compute avg Jaccard across seeds
    topic_stability = []
    for topic_idx in range(k):
        topic_jaccards = []
        for i in range(len(seed_keys)):
            for j in range(i + 1, len(seed_keys)):
                set_a = set(seed_topics[seed_keys[i]][topic_idx])
                set_b = set(seed_topics[seed_keys[j]][topic_idx])
                topic_jaccards.append(_jaccard_similarity(set_a, set_b))
        topic_stability.append({
            'topic_idx': topic_idx,
            'mean_jaccard': round(float(np.mean(topic_jaccards)), 4),
            'std_jaccard': round(float(np.std(topic_jaccards)), 4),
        })

    # Topic frequency: which words appear most across all seeds
    all_top_words = []
    for seed in seed_keys:
        for topic in seed_topics[seed]:
            all_top_words.extend(topic[:10])
    word_freq = Counter(all_top_words).most_common(30)

    result = {
        'model': 'LDA',
        'k': k,
        'n_seeds': n_seeds,
        'aggregate_stability': stability,
        'topic_stability': topic_stability,
        'top_words_frequency': [{'word': w, 'count': c} for w, c in word_freq],
        'pairwise_jaccards_sample': pairwise_jaccards[:10],
        'time_sec': round(elapsed, 1),
    }

    print(f"\n  LDA Stability Summary:")
    print(f"    Mean Jaccard:   {stability['mean_jaccard']:.4f}")
    print(f"    Std Jaccard:    {stability['std_jaccard']:.4f}")
    print(f"    Range:          [{stability['min_jaccard']:.4f}, {stability['max_jaccard']:.4f}]")
    print(f"    Most stable topics:")
    sorted_topics = sorted(topic_stability, key=lambda x: -x['mean_jaccard'])
    for t in sorted_topics[:5]:
        print(f"      Topic {t['topic_idx']}: Jaccard={t['mean_jaccard']:.4f}")
    print(f"    Least stable topics:")
    for t in sorted_topics[-3:]:
        print(f"      Topic {t['topic_idx']}: Jaccard={t['mean_jaccard']:.4f}")

    with open(OUTPUT_DIR / "lda_stability.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result


def run_bertopic_stability(df, n_seeds=5):
    """
    BERTopic is mostly deterministic given same embeddings,
    but UMAP has randomness. Test with different UMAP random seeds.
    """
    print(f"\n  --- BERTopic Stability ({n_seeds} UMAP seeds) ---")

    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    from hdbscan import HDBSCAN

    text_list = df['text_clean'].tolist()
    print("    Loading embeddings (once)...")
    embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = embedding_model.encode(text_list, show_progress_bar=False)

    seed_topics = {}
    t0 = time.time()

    for seed in range(n_seeds):
        umap_model = UMAP(
            n_neighbors=15, n_components=5, min_dist=0.0,
            metric='cosine', random_state=seed,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=15, min_samples=5,
            metric='euclidean', prediction_data=True,
        )
        vectorizer_model = CountVectorizer(
            token_pattern=r'[\u0980-\u09FF]{2,}',
            ngram_range=(1, 2), min_df=1, max_df=0.95,
        )
        topic_model = BERTopic(
            language="multilingual",
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            top_n_words=15, verbose=False,
        )
        topics, _ = topic_model.fit_transform(text_list, embeddings)

        topic_words = []
        topic_info = topic_model.get_topic_info()
        for tid in topic_info['Topic'].values:
            if tid != -1:
                words = [w for w, _ in topic_model.get_topic(tid)]
                topic_words.append(words)

        seed_topics[seed] = topic_words
        n_t = len(topic_words)
        outliers = (np.array(topics) == -1).sum() / len(text_list) * 100
        print(f"    Seed {seed}: {n_t} topics, {outliers:.1f}% outliers")

    elapsed = time.time() - t0

    # Compute stability
    seed_keys = sorted(seed_topics.keys())
    pairwise_jaccards = []
    for i in range(len(seed_keys)):
        for j in range(i + 1, len(seed_keys)):
            matches = _best_matching_topics(seed_topics[seed_keys[i]], seed_topics[seed_keys[j]])
            avg_j = np.mean([m['jaccard'] for m in matches]) if matches else 0
            pairwise_jaccards.append(round(float(avg_j), 4))

    stability = {
        'mean_jaccard': round(float(np.mean(pairwise_jaccards)), 4),
        'std_jaccard': round(float(np.std(pairwise_jaccards)), 4),
        'min_jaccard': round(float(np.min(pairwise_jaccards)), 4),
        'max_jaccard': round(float(np.max(pairwise_jaccards)), 4),
    }

    print(f"\n  BERTopic Stability Summary:")
    print(f"    Mean Jaccard: {stability['mean_jaccard']:.4f}")
    print(f"    Range: [{stability['min_jaccard']:.4f}, {stability['max_jaccard']:.4f}]")

    result = {
        'model': 'BERTopic',
        'n_seeds': n_seeds,
        'stability': stability,
        'pairwise_jaccards': pairwise_jaccards,
        'time_sec': round(elapsed, 1),
    }

    with open(OUTPUT_DIR / "bertopic_stability.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result
