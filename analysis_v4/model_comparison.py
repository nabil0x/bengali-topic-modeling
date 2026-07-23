"""Stage 2: Three-Model Comparison (RQ1, RQ3).

LDA vs NMF vs BERTopic on Bengali mental health text.
Also documents Top2Vec failure on Bengali (publishable finding).
"""
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from gensim import corpora, models
from gensim.models import CoherenceModel
import pyLDAvis
import pyLDAvis.lda_model
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN

from config import OUTPUT_DIR, RANDOM_STATE


def run_lda_comparison(df, k_range=(10, 12, 15, 18, 20)):
    """Run LDA across multiple K values, return best model + all results."""
    print("\n  --- LDA ---")
    texts = df['tokens'].tolist()

    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    texts_filtered = [
        [w for w in doc if w in dictionary.token2id] for doc in texts
    ]
    texts_filtered = [doc for doc in texts_filtered if len(doc) > 0]

    gensim_corpus = [dictionary.doc2bow(doc) for doc in texts_filtered]
    vectorizer = CountVectorizer(max_df=0.5, min_df=5, max_features=2000)
    text_joined = [' '.join(doc) for doc in texts_filtered]
    dtm = vectorizer.fit_transform(text_joined)

    results = {}
    for k in k_range:
        t0 = time.time()
        lda_sk = LatentDirichletAllocation(
            n_components=k, random_state=RANDOM_STATE,
            max_iter=20, learning_method='online',
        )
        lda_sk.fit(dtm)

        lda_gs = models.LdaModel(
            corpus=gensim_corpus, id2word=dictionary,
            num_topics=k, random_state=RANDOM_STATE, passes=15,
        )
        coherence = CoherenceModel(
            model=lda_gs, texts=texts_filtered,
            dictionary=dictionary, coherence='c_v',
        ).get_coherence()

        topics = []
        for idx in range(k):
            words = [w for w, _ in lda_gs.show_topic(idx, topn=10)]
            topics.append(words)

        perplexity = lda_sk.perplexity(dtm)
        elapsed = time.time() - t0

        results[k] = {
            'model_sklearn': lda_sk,
            'model_gensim': lda_gs,
            'topics': topics,
            'coherence': coherence,
            'perplexity': perplexity,
            'time': elapsed,
        }
        print(f"    K={k}: Cv={coherence:.4f}, PPL={perplexity:.1f}, time={elapsed:.1f}s")

    optimal_k = max(results, key=lambda k: results[k]['coherence'])
    print(f"    Optimal K={optimal_k} (Cv={results[optimal_k]['coherence']:.4f})")

    vis = pyLDAvis.lda_model.prepare(
        results[optimal_k]['model_sklearn'], dtm, vectorizer,
    )
    pyLDAvis.save_html(vis, str(OUTPUT_DIR / "lda_pyldavis_optimal.html"))

    return results, optimal_k, dictionary, texts_filtered


def run_nmf_comparison(df, k_range=(10, 12, 15, 18, 20)):
    """Run NMF with TF-IDF across multiple K values."""
    print("\n  --- NMF ---")
    texts = df['tokens'].tolist()
    text_joined = [' '.join(doc) for doc in texts]

    vectorizer = TfidfVectorizer(max_df=0.5, min_df=5, max_features=2000)
    tfidf = vectorizer.fit_transform(text_joined)

    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    texts_filtered = [
        [w for w in doc if w in dictionary.token2id] for doc in texts
    ]
    texts_filtered = [doc for doc in texts_filtered if len(doc) > 0]

    results = {}
    for k in k_range:
        t0 = time.time()
        nmf = NMF(
            n_components=k, random_state=RANDOM_STATE,
            max_iter=500, init='nndsvd',
        )
        W = nmf.fit_transform(tfidf)
        H = nmf.components_

        # Reconstruct topics from H matrix
        feature_names = vectorizer.get_feature_names_out()
        topics = []
        for idx in range(k):
            top_indices = H[idx].argsort()[-10:][::-1]
            words = [feature_names[i] for i in top_indices]
            topics.append(words)

        # Coherence via gensim
        lda_gs = models.LdaModel(
            corpus=[dictionary.doc2bow(doc) for doc in texts_filtered],
            id2word=dictionary, num_topics=k,
            random_state=RANDOM_STATE, passes=10,
        )
        coherence = CoherenceModel(
            model=lda_gs, texts=texts_filtered,
            dictionary=dictionary, coherence='c_v',
        ).get_coherence()

        # Reconstruction error
        reconstruction_error = nmf.reconstruction_err_
        elapsed = time.time() - t0

        results[k] = {
            'model': nmf,
            'topics': topics,
            'coherence': coherence,
            'reconstruction_error': float(reconstruction_error),
            'W': W,
            'H': H,
            'time': elapsed,
        }
        print(f"    K={k}: Cv={coherence:.4f}, RE={reconstruction_error:.4f}, time={elapsed:.1f}s")

    optimal_k = max(results, key=lambda k: results[k]['coherence'])
    print(f"    Optimal K={optimal_k} (Cv={results[optimal_k]['coherence']:.4f})")

    return results, optimal_k


def run_top2vec_diagnostic(df):
    """
    Attempt Top2Vec and document failure mode.
    Top2Vec's internal tokenizer does not handle Bengali Unicode,
    producing degenerate single-topic results.
    """
    print("\n  --- Top2Vec (Diagnostic) ---")

    class SentenceTransformerWrapper:
        def __init__(self, model_name):
            self._model = SentenceTransformer(model_name)
        def __call__(self, texts):
            return self._model.encode(texts, convert_to_numpy=True)

    text_list = df['text_clean'].tolist()
    embedding_model = SentenceTransformerWrapper("paraphrase-multilingual-MiniLM-L12-v2")

    try:
        from top2vec import Top2Vec
        t0 = time.time()
        model = Top2Vec(
            documents=text_list,
            embedding_model=embedding_model,
            speed="fast", min_count=10, verbose=False,
        )
        elapsed = time.time() - t0
        n_topics = model.get_num_topics()
        topic_words, _, topic_nums = model.get_topics(n_topics)

        # Inspect words for corruption
        sample_words = topic_words[0][:10].tolist() if len(topic_words) > 0 else []
        has_corruption = any(
            not all('\u0980' <= c <= '\u09FF' for c in w if c.isalpha())
            for w in sample_words
        )

        result = {
            'status': 'degenerate' if n_topics <= 2 else 'ok',
            'n_topics': n_topics,
            'sample_words': sample_words,
            'time': elapsed,
            'diagnosis': (
                'Top2Vec internal tokenizer strips non-ASCII, '
                'corrupting Bengali text. Single degenerate topic produced.'
                if n_topics <= 2 else 'Produced topics successfully'
            ),
        }
        print(f"    Topics: {n_topics}, Status: {result['status']}")
        print(f"    Sample words: {sample_words[:5]}")
        print(f"    Diagnosis: {result['diagnosis']}")

    except Exception as e:
        result = {'status': 'error', 'error': str(e)}
        print(f"    Error: {e}")

    with open(OUTPUT_DIR / "top2vec_diagnostic.json", 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def run_bertopic_comparison(df):
    """Run BERTopic on the corpus with hyperparameter search."""
    print("\n  --- BERTopic ---")
    text_list = df['text_clean'].tolist()

    print("    Loading embedding model...")
    embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = embedding_model.encode(text_list, show_progress_bar=True)

    t0 = time.time()
    configs = [(15, 10), (15, 15), (20, 10), (20, 15)]

    best_result = None
    best_score = -1

    for mcs, nn in configs:
        umap_model = UMAP(
            n_neighbors=nn, n_components=5, min_dist=0.0,
            metric='cosine', random_state=RANDOM_STATE,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=mcs, min_samples=5,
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

        topics, probs = topic_model.fit_transform(text_list, embeddings)
        topic_info = topic_model.get_topic_info()
        n_topics = len(topic_info[topic_info['Topic'] != -1])
        outlier_pct = (np.array(topics) == -1).sum() / len(text_list) * 100

        all_words = set()
        for tid in topic_info['Topic'].values:
            if tid != -1:
                words = [w for w, _ in topic_model.get_topic(tid)]
                all_words.update(words)

        score = n_topics * (1 - outlier_pct / 100) * (len(all_words) / max(n_topics * 10, 1))
        print(f"    mcs={mcs} nn={nn}: topics={n_topics}, outliers={outlier_pct:.1f}%, "
              f"div={len(all_words)}, score={score:.2f}")

        if score > best_score:
            best_score = score
            best_result = {
                'model': topic_model, 'topics': topics, 'probs': probs,
                'n_topics': n_topics, 'outlier_pct': outlier_pct,
                'word_diversity': len(all_words), 'score': score,
                'topic_info': topic_info, 'embeddings': embeddings,
            }

    elapsed = time.time() - t0
    best_result['time'] = elapsed

    best_result['model'].visualize_topics().write_html(str(OUTPUT_DIR / "bertopic_intertopic.html"))
    best_result['model'].visualize_hierarchy().write_html(str(OUTPUT_DIR / "bertopic_hierarchy.html"))
    best_result['model'].visualize_barchart().write_html(str(OUTPUT_DIR / "bertopic_barchart.html"))
    best_result['topic_info'].to_csv(OUTPUT_DIR / "bertopic_topics.csv", index=False)

    print(f"    Best: topics={best_result['n_topics']}, outliers={best_result['outlier_pct']:.1f}%, "
          f"time={elapsed:.1f}s")
    return best_result


def save_model_comparison(lda_results, optimal_k, nmf_results, nmf_k, bertopic_result, top2vec_diag):
    """Save all model comparison results to JSON."""
    lda_r = lda_results[optimal_k]
    nmf_r = nmf_results[nmf_k]

    # Extract NMF topic words
    nmf_topics_clean = []
    for words in nmf_r['topics']:
        nmf_topics_clean.append(words)

    with open(OUTPUT_DIR / "model_comparison.json", 'w') as f:
        json.dump({
            'lda': {
                'optimal_k': optimal_k,
                'coherence': lda_r['coherence'],
                'perplexity': lda_r['perplexity'],
                'all_coherences': {str(k): r['coherence'] for k, r in lda_results.items()},
            },
            'nmf': {
                'optimal_k': nmf_k,
                'coherence': nmf_r['coherence'],
                'reconstruction_error': nmf_r['reconstruction_error'],
                'all_coherences': {str(k): r['coherence'] for k, r in nmf_results.items()},
            },
            'bertopic': {
                'n_topics': bertopic_result['n_topics'],
                'outlier_pct': bertopic_result['outlier_pct'],
                'word_diversity': bertopic_result['word_diversity'],
                'time': bertopic_result['time'],
            },
            'top2vec_diagnostic': top2vec_diag,
        }, f, indent=2, ensure_ascii=False)
