"""Review Enhancement Analyses.

Runs the following for paper revision:
1. BERTopic stability with 20 UMAP seeds (was 5)
2. NMF stability with 20 random seeds
3. Wilcoxon signed-rank test (LDA vs NMF paired coherence)
4. Friedman test across models
5. Nemenyi post hoc test
6. Preprocessing pipeline data (incremental stages)
"""
import json
import time
import numpy as np
from pathlib import Path
from scipy import stats
from collections import Counter

from config import OUTPUT_DIR, RANDOM_STATE, N_SEEDS, BENGALI_STOPWORDS_MINIMAL

# ─────────────────────────────────────────────────────────────
# 1. BERTopic 20-seed stability
# ─────────────────────────────────────────────────────────────

def run_bertopic_stability_20seeds(df, n_seeds=20):
    """BERTopic stability with 20 UMAP seeds."""
    print("\n" + "=" * 70)
    print("REVIEW ENHANCEMENT: BERTopic Stability (20 Seeds)")
    print("=" * 70)

    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer

    text_list = df['text_clean'].tolist()
    print("  Loading embeddings (once)...")
    embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = embedding_model.encode(text_list, show_progress_bar=False)

    seed_results = {}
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
        topics, probs = topic_model.fit_transform(text_list, embeddings)

        topic_words = []
        topic_info = topic_model.get_topic_info()
        for tid in topic_info['Topic'].values:
            if tid != -1:
                words = [w for w, _ in topic_model.get_topic(tid)]
                topic_words.append(words)

        n_t = len(topic_words)
        outliers = (np.array(topics) == -1).sum() / len(text_list) * 100

        seed_results[seed] = {
            'n_topics': n_t,
            'outlier_pct': round(float(outliers), 2),
            'topics': topic_words,
        }
        print(f"  Seed {seed:2d}: {n_t} topics, {outliers:.1f}% outliers")

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s")

    # Pairwise Jaccard
    def _jaccard(set_a, set_b):
        if not set_a and not set_b:
            return 1.0
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        return inter / union if union > 0 else 0.0

    def _best_match(topics_a, topics_b):
        matches = []
        used_b = set()
        for wa in topics_a:
            sa = set(wa)
            best_j, best_idx = 0.0, -1
            for j, wb in enumerate(topics_b):
                if j in used_b:
                    continue
                j_sim = _jaccard(sa, set(wb))
                if j_sim > best_j:
                    best_j, best_idx = j_sim, j
            matches.append(best_j)
            if best_idx >= 0:
                used_b.add(best_idx)
        return np.mean(matches) if matches else 0.0

    seed_keys = sorted(seed_results.keys())
    pairwise = []
    for i in range(len(seed_keys)):
        for j in range(i + 1, len(seed_keys)):
            ta = seed_results[seed_keys[i]]['topics']
            tb = seed_results[seed_keys[j]]['topics']
            avg_j = _best_match(ta, tb)
            pairwise.append(round(float(avg_j), 4))

    # Topic count statistics
    topic_counts = [seed_results[s]['n_topics'] for s in seed_keys]
    outlier_pcts = [seed_results[s]['outlier_pct'] for s in seed_keys]

    stability = {
        'mean_jaccard': round(float(np.mean(pairwise)), 4),
        'std_jaccard': round(float(np.std(pairwise)), 4),
        'min_jaccard': round(float(np.min(pairwise)), 4),
        'max_jaccard': round(float(np.max(pairwise)), 4),
        'median_jaccard': round(float(np.median(pairwise)), 4),
        'n_pairs': len(pairwise),
    }

    result = {
        'model': 'BERTopic',
        'n_seeds': n_seeds,
        'stability': stability,
        'pairwise_jaccards': pairwise,
        'topic_count_stats': {
            'mean': round(float(np.mean(topic_counts)), 2),
            'std': round(float(np.std(topic_counts)), 2),
            'min': min(topic_counts),
            'max': max(topic_counts),
            'mode': int(Counter(topic_counts).most_common(1)[0][0]),
        },
        'outlier_pct_stats': {
            'mean': round(float(np.mean(outlier_pcts)), 2),
            'std': round(float(np.std(outlier_pcts)), 2),
        },
        'time_sec': round(elapsed, 1),
    }

    print(f"\n  BERTopic Stability (20 seeds):")
    print(f"    Mean Jaccard: {stability['mean_jaccard']:.4f} ± {stability['std_jaccard']:.4f}")
    print(f"    Range: [{stability['min_jaccard']:.4f}, {stability['max_jaccard']:.4f}]")
    print(f"    Topic count: {result['topic_count_stats']['mean']:.1f} ± {result['topic_count_stats']['std']:.1f}")

    with open(OUTPUT_DIR / "bertopic_stability_20seeds.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ─────────────────────────────────────────────────────────────
# 2. NMF stability with 20 random seeds
# ─────────────────────────────────────────────────────────────

def run_nmf_stability(df, n_seeds=20, k=12):
    """NMF stability: run with different random states, measure topic overlap."""
    print("\n" + "=" * 70)
    print("REVIEW ENHANCEMENT: NMF Stability (20 Seeds)")
    print("=" * 70)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import NMF
    from gensim import corpora, models

    # Build TF-IDF
    text_list = df['text_clean'].tolist()
    tfidf = TfidfVectorizer(
        token_pattern=r'[\u0980-\u09FF]{2,}',
        ngram_range=(1, 2), min_df=3, max_df=0.90,
    )
    tfidf_matrix = tfidf.fit_transform(text_list)
    feature_names = tfidf.get_feature_names_out()

    # For Jaccard comparison, also build gensim corpus
    tokenized = df['tokens'].tolist()
    dictionary = corpora.Dictionary(tokenized)
    dictionary.filter_extremes(no_below=5, no_above=0.5)

    seed_results = {}
    t0 = time.time()

    for seed in range(n_seeds):
        nmf = NMF(
            n_components=k, random_state=seed,
            max_iter=500, init='random',
        )
        W = nmf.fit_transform(tfidf_matrix)

        topics = []
        for idx in range(k):
            top_indices = nmf.components_[idx].argsort()[::-1][:10]
            words = [feature_names[i] for i in top_indices]
            topics.append(words)

        seed_results[seed] = topics
        print(f"  Seed {seed:2d}: {', '.join(topics[0][:3])} ...")

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed:.1f}s")

    # Pairwise Jaccard
    def _jaccard(set_a, set_b):
        if not set_a and not set_b:
            return 1.0
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        return inter / union if union > 0 else 0.0

    def _best_match(topics_a, topics_b):
        matches = []
        used_b = set()
        for wa in topics_a:
            sa = set(wa)
            best_j, best_idx = 0.0, -1
            for j, wb in enumerate(topics_b):
                if j in used_b:
                    continue
                j_sim = _jaccard(sa, set(wb))
                if j_sim > best_j:
                    best_j, best_idx = j_sim, j
            matches.append(best_j)
            if best_idx >= 0:
                used_b.add(best_idx)
        return np.mean(matches) if matches else 0.0

    seed_keys = sorted(seed_results.keys())
    pairwise = []
    for i in range(len(seed_keys)):
        for j in range(i + 1, len(seed_keys)):
            avg_j = _best_match(seed_results[seed_keys[i]], seed_results[seed_keys[j]])
            pairwise.append(round(float(avg_j), 4))

    # Per-topic stability
    topic_stability = []
    for topic_idx in range(k):
        topic_jaccards = []
        for i in range(len(seed_keys)):
            for j in range(i + 1, len(seed_keys)):
                sa = set(seed_results[seed_keys[i]][topic_idx])
                sb = set(seed_results[seed_keys[j]][topic_idx])
                topic_jaccards.append(_jaccard(sa, sb))
        topic_stability.append({
            'topic_idx': topic_idx,
            'mean_jaccard': round(float(np.mean(topic_jaccards)), 4),
            'std_jaccard': round(float(np.std(topic_jaccards)), 4),
        })

    stability = {
        'mean_jaccard': round(float(np.mean(pairwise)), 4),
        'std_jaccard': round(float(np.std(pairwise)), 4),
        'min_jaccard': round(float(np.min(pairwise)), 4),
        'max_jaccard': round(float(np.max(pairwise)), 4),
        'median_jaccard': round(float(np.median(pairwise)), 4),
        'n_pairs': len(pairwise),
    }

    result = {
        'model': 'NMF',
        'k': k,
        'n_seeds': n_seeds,
        'aggregate_stability': stability,
        'topic_stability': topic_stability,
        'pairwise_jaccards_sample': pairwise[:10],
        'time_sec': round(elapsed, 1),
    }

    print(f"\n  NMF Stability Summary:")
    print(f"    Mean Jaccard: {stability['mean_jaccard']:.4f} ± {stability['std_jaccard']:.4f}")
    print(f"    Range: [{stability['min_jaccard']:.4f}, {stability['max_jaccard']:.4f}]")

    with open(OUTPUT_DIR / "nmf_stability.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ─────────────────────────────────────────────────────────────
# 3. Statistical significance tests
# ─────────────────────────────────────────────────────────────

def run_statistical_tests():
    """Wilcoxon, Friedman, Nemenyi tests on model coherence."""
    print("\n" + "=" * 70)
    print("REVIEW ENHANCEMENT: Statistical Significance Tests")
    print("=" * 70)

    # Load existing data
    with open(OUTPUT_DIR / "model_comparison.json") as f:
        model_comp = json.load(f)

    with open(OUTPUT_DIR / "statistical_comparison.json") as f:
        stat_comp = json.load(f)

    results = {}

    # ── A. Wilcoxon signed-rank test: LDA vs NMF ──
    # We have paired coherence values across K values
    lda_coh = np.array(list(model_comp['lda']['all_coherences'].values()))
    nmf_coh = np.array(list(model_comp['nmf']['all_coherences'].values()))

    if len(lda_coh) == len(nmf_coh) and len(lda_coh) >= 5:
        # Wilcoxon signed-rank (paired, non-parametric)
        diff = lda_coh - nmf_coh
        # Remove zeros
        nonzero = diff != 0
        if nonzero.sum() >= 1:
            try:
                wilcoxon_stat, wilcoxon_p = stats.wilcoxon(
                    lda_coh[nonzero], nmf_coh[nonzero],
                    alternative='two-sided',
                )
            except ValueError:
                wilcoxon_stat, wilcoxon_p = float('nan'), float('nan')
        else:
            wilcoxon_stat, wilcoxon_p = float('nan'), float('nan')

        # Effect size: rank-biserial correlation
        n = len(diff[nonzero])
        z_val = (wilcoxon_stat - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24) if n > 0 else 0
        rank_biserial = abs(z_val) / np.sqrt(n) if n > 0 else 0

        results['wilcoxon_lda_nmf'] = {
            'statistic': round(float(wilcoxon_stat), 4),
            'p_value': round(float(wilcoxon_p), 6),
            'effect_size_rank_biserial': round(float(rank_biserial), 4),
            'n_pairs': int(n),
            'significant_005': bool(wilcoxon_p < 0.05),
            'significant_01': bool(wilcoxon_p < 0.01),
            'mean_diff': round(float(np.mean(diff)), 4),
            'interpretation': 'LDA > NMF' if np.mean(diff) > 0 else 'NMF > LDA',
        }
        print(f"\n  Wilcoxon signed-rank (LDA vs NMF):")
        print(f"    W = {wilcoxon_stat:.4f}, p = {wilcoxon_p:.6f}")
        print(f"    Effect size (rank-biserial r) = {rank_biserial:.4f}")
        print(f"    Mean diff = {np.mean(diff):.4f} ({results['wilcoxon_lda_nmf']['interpretation']})")
    else:
        results['wilcoxon_lda_nmf'] = {'error': 'Insufficient paired data'}

    # ── B. Friedman test: LDA vs NMF vs BERTopic ──
    # We need per-topic or per-document scores for all three models
    # Use automated evaluation results (4-dimension scores)
    try:
        with open(OUTPUT_DIR.parent / "analysis_v4" / "human_eval" / "results" / "automated_evaluation.json") as f:
            auto_eval = json.load(f)
    except FileNotFoundError:
        try:
            with open(OUTPUT_DIR / "automated_evaluation.json") as f:
                auto_eval = json.load(f)
        except FileNotFoundError:
            auto_eval = None

    if auto_eval and 'per_topic_scores' in auto_eval:
        # Per-topic coherence scores for all three models
        lda_topic_coh = []
        nmf_topic_coh = []
        bertopic_topic_coh = []

        for topic_id, scores in auto_eval['per_topic_scores'].items():
            if 'lda' in scores and 'coherence' in scores['lda']:
                lda_topic_coh.append(scores['lda']['coherence'])
            if 'nmf' in scores and 'coherence' in scores['nmf']:
                nmf_topic_coh.append(scores['nmf']['coherence'])
            if 'bertopic' in scores and 'coherence' in scores['bertopic']:
                bertopic_topic_coh.append(scores['bertopic']['coherence'])

        min_len = min(len(lda_topic_coh), len(nmf_topic_coh), len(bertopic_topic_coh))
        if min_len >= 3:
            lda_arr = np.array(lda_topic_coh[:min_len])
            nmf_arr = np.array(nmf_topic_coh[:min_len])
            bertopic_arr = np.array(bertopic_topic_coh[:min_len])

            friedman_stat, friedman_p = stats.friedmanchisquare(lda_arr, nmf_arr, bertopic_arr)

            results['friedman_test'] = {
                'statistic': round(float(friedman_stat), 4),
                'p_value': round(float(friedman_p), 6),
                'n_topics': min_len,
                'significant_005': bool(friedman_p < 0.05),
                'significant_01': bool(friedman_p < 0.01),
            }
            print(f"\n  Friedman test (3 models, {min_len} topics):")
            print(f"    χ² = {friedman_stat:.4f}, p = {friedman_p:.6f}")

            # ── C. Nemenyi post hoc (manual implementation) ──
            if friedman_p < 0.05:
                model_names = ['LDA', 'NMF', 'BERTopic']
                all_data = np.column_stack([lda_arr, nmf_arr, bertopic_arr])
                n_models = 3
                n_items = min_len

                # Rank each item (row) across models
                ranks = np.zeros_like(all_data, dtype=float)
                for row_idx in range(n_items):
                    order = all_data[row_idx].argsort().argsort()
                    ranks[row_idx] = order + 1  # 1-indexed ranks

                # Average ranks
                mean_ranks = ranks.mean(axis=0)

                # Nemenyi critical difference
                # q_alpha for alpha=0.05, k=3, N=n_items from studentized range table
                # Using approximation: q = q_alpha / sqrt(2) * sqrt(k*(k+1)/(6*N))
                from scipy.stats import studentized_range
                q_alpha = studentized_range.ppf(0.95, n_models, n_items)
                cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_items))

                # Pairwise p-values using two-tailed normal approximation for rank differences
                nemenyi_results = {}
                for i in range(n_models):
                    for j in range(i + 1, n_models):
                        rank_diff = abs(mean_ranks[i] - mean_ranks[j])
                        # Approximate p-value from the distribution of rank differences
                        se = np.sqrt(n_models * (n_models + 1) / (12 * n_items))
                        z = rank_diff / se if se > 0 else 0
                        p_approx = 2 * (1 - stats.norm.cdf(abs(z)))

                        pair_key = f"{model_names[i]}_vs_{model_names[j]}"
                        nemenyi_results[pair_key] = {
                            'rank_diff': round(float(rank_diff), 4),
                            'mean_rank_l': round(float(mean_ranks[i]), 2),
                            'mean_rank_r': round(float(mean_ranks[j]), 2),
                            'critical_difference': round(float(cd), 4),
                            'significant_by_cd': bool(rank_diff > cd),
                            'p_value_approx': round(float(p_approx), 6),
                            'significant_005': bool(p_approx < 0.05),
                        }

                results['nemenyi_posthoc'] = nemenyi_results
                print(f"\n  Nemenyi post hoc:")
                for pair, vals in nemenyi_results.items():
                    sig = "***" if vals['p_value'] < 0.001 else "**" if vals['p_value'] < 0.01 else "*" if vals['significant_005'] else "ns"
                    print(f"    {pair}: p = {vals['p_value']:.6f} {sig}")
            else:
                results['nemenyi_posthoc'] = {'note': 'Friedman test not significant; Nemenyi not applied'}
                print(f"\n  Nemenyi: Skipped (Friedman p = {friedman_p:.4f} not significant)")
        else:
            results['friedman_test'] = {'error': f'Only {min_len} paired topics; need >= 3'}
    else:
        # Fallback: use K-level coherences (only 2 models, not 3)
        results['friedman_test'] = {
            'note': 'Per-topic data not available. Used K-level paired coherences.',
            'lda_coh_by_k': list(model_comp['lda']['all_coherences'].values()),
            'nmf_coh_by_k': list(model_comp['nmf']['all_coherences'].values()),
        }
        print(f"\n  Friedman: Skipped (no per-topic scores for 3rd model)")

    # ── D. Additional effect sizes ──
    # Cohen's d: LDA vs NMF (paired at same K)
    common_k = sorted(set(model_comp['lda']['all_coherences'].keys()) &
                      set(model_comp['nmf']['all_coherences'].keys()))
    lda_paired = [model_comp['lda']['all_coherences'][k] for k in common_k]
    nmf_paired = [model_comp['nmf']['all_coherences'][k] for k in common_k]

    a, b = np.array(lda_paired), np.array(nmf_paired)
    pooled_std = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    cohens_d_val = (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0

    # Cliff's delta (non-parametric effect size)
    n_xy = len(a) * len(b)
    dominance = sum(1 for ai in a for bi in b if ai > bi) - sum(1 for ai in a for bi in b if ai < bi)
    cliffs_delta = dominance / n_xy if n_xy > 0 else 0

    results['effect_sizes'] = {
        'cohens_d_lda_vs_nmf': {
            'd': round(float(cohens_d_val), 4),
            'interpretation': 'large' if abs(cohens_d_val) > 0.8 else 'medium' if abs(cohens_d_val) > 0.5 else 'small',
        },
        'cliffs_delta_lda_vs_nmf': {
            'delta': round(float(cliffs_delta), 4),
            'interpretation': 'large' if abs(cliffs_delta) > 0.474 else 'medium' if abs(cliffs_delta) > 327 else 'small',
        },
    }
    print(f"\n  Effect sizes:")
    print(f"    Cohen's d (LDA vs NMF): {cohens_d_val:.4f} ({results['effect_sizes']['cohens_d_lda_vs_nmf']['interpretation']})")
    print(f"    Cliff's delta (LDA vs NMF): {cliffs_delta:.4f}")

    with open(OUTPUT_DIR / "statistical_tests_enhanced.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)

    return results


# ─────────────────────────────────────────────────────────────
# 4. Preprocessing pipeline data (incremental stages)
# ─────────────────────────────────────────────────────────────

def run_preprocessing_pipeline(df, k=12):
    """Build incremental preprocessing pipeline data.
    
    Shows coherence at each stage:
    S7 (raw) → S3 (whitespace tok) → S1 (regex tok) → S6 (no stopwords) → S4 (stemmed) → S2 (extended stop) → S5 (aggressive)
    """
    print("\n" + "=" * 70)
    print("REVIEW ENHANCEMENT: Preprocessing Pipeline (Incremental)")
    print("=" * 70)

    import re
    from gensim import corpora, models
    from gensim.models import CoherenceModel
    from config import (
        BENGALI_STOPWORDS_MINIMAL, BENGALI_STOPWORDS_EXTENDED,
        tokenize_regex, tokenize_whitespace, remove_stopwords,
        bengali_stem, minimal_clean,
    )

    def compute_coherence(texts, dictionary, k_val):
        corpus = [dictionary.doc2bow(doc) for doc in texts]
        lda = models.LdaModel(
            corpus=corpus, id2word=dictionary, num_topics=k_val,
            random_state=RANDOM_STATE, passes=10,
        )
        cm = CoherenceModel(model=lda, texts=texts, dictionary=dictionary, coherence='c_v')
        return cm.get_coherence()

    # Define the INCREMENTAL pipeline stages
    # Each stage adds one preprocessing step on top of the previous
    stages = {}

    # Stage 0: Raw Bengali text (only URL/HTML/number removal)
    def stage_0_raw(text):
        if not isinstance(text, str):
            return []
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[^\u0980-\u09FF\s]', ' ', text)
        return tokenize_regex(text)

    # Stage 1: + Regex tokenization (same as raw for Bengali)
    def stage_1_regex_token(text):
        if not isinstance(text, str):
            return []
        text = minimal_clean(text)
        return tokenize_regex(text)

    # Stage 2: + Minimal stopword removal (32 words)
    def stage_2_minimal_stop(text):
        tokens = stage_1_regex_token(text)
        return remove_stopwords(tokens, BENGALI_STOPWORDS_MINIMAL)

    # Stage 3: + Extended stopword removal (70+ words)
    def stage_3_extended_stop(text):
        tokens = stage_1_regex_token(text)
        return remove_stopwords(tokens, BENGALI_STOPWORDS_EXTENDED)

    # Stage 4: + Bengali suffix stripping
    def stage_4_stemmed(text):
        tokens = stage_2_minimal_stop(text)
        return [bengali_stem(t) for t in tokens]

    # Stage 5: + Aggressive length filtering
    def stage_5_aggressive(text):
        tokens = stage_3_extended_stop(text)
        return [t for t in tokens if len(t) > 2]

    incremental_stages = [
        ('0_raw_bengali', stage_0_raw, 'Raw Bengali (URL/HTML/number removal only)'),
        ('1_regex_tokenizer', stage_1_regex_token, '+ Regex tokenization (≥2 char Bengali sequences)'),
        ('2_minimal_stopwords', stage_2_minimal_stop, '+ Minimal stopwords (32 function words)'),
        ('3_extended_stopwords', stage_3_extended_stop, '+ Extended stopwords (70+ function words)'),
        ('4_suffix_stripping', stage_4_stemmed, '+ Bengali suffix stripping (morphological normalization)'),
        ('5_aggressive_filter', stage_5_aggressive, '+ Aggressive length filtering (>2 chars)'),
    ]

    pipeline_results = []
    for name, func, description in incremental_stages:
        t0 = time.time()
        tokens_series = df['combined'].apply(func)
        valid = tokens_series.apply(len) > 0
        texts = tokens_series[valid].tolist()

        dictionary = corpora.Dictionary(texts)
        dictionary.filter_extremes(no_below=5, no_above=0.5)
        texts_filtered = [
            [w for w in doc if w in dictionary.token2id] for doc in texts
        ]
        texts_filtered = [doc for doc in texts_filtered if len(doc) > 0]

        if len(texts_filtered) < 50:
            print(f"  {name}: SKIP (only {len(texts_filtered)} docs)")
            continue

        coherence = compute_coherence(texts_filtered, dictionary, k)
        all_tokens = [t for doc in texts_filtered for t in doc]
        n_unique = len(set(all_tokens))
        avg_len = float(np.mean([len(doc) for doc in texts_filtered]))
        elapsed = time.time() - t0

        entry = {
            'stage': name,
            'description': description,
            'coherence_cv': round(coherence, 4),
            'n_docs': len(texts_filtered),
            'n_unique_tokens': n_unique,
            'vocab_size': len(dictionary),
            'avg_doc_length': round(avg_len, 1),
            'time_sec': round(elapsed, 1),
        }
        pipeline_results.append(entry)
        print(f"  {name}: Cv={coherence:.4f}, vocab={len(dictionary)}, avg_len={avg_len:.1f}")

    # Compute delta from previous stage
    for i in range(1, len(pipeline_results)):
        prev = pipeline_results[i - 1]['coherence_cv']
        curr = pipeline_results[i]['coherence_cv']
        pipeline_results[i]['delta_cv'] = round(curr - prev, 4)
        pipeline_results[i]['delta_pct'] = round((curr - prev) / prev * 100, 2) if prev != 0 else 0

    result = {
        'pipeline_stages': pipeline_results,
        'k': k,
        'n_documents': len(df),
        'optimal_stage': max(pipeline_results, key=lambda x: x['coherence_cv'])['stage'],
        'worst_stage': min(pipeline_results, key=lambda x: x['coherence_cv'])['stage'],
    }

    print(f"\n  Pipeline Summary:")
    print(f"    Best: {result['optimal_stage']} (Cv={max(r['coherence_cv'] for r in pipeline_results):.4f})")
    print(f"    Worst: {result['worst_stage']} (Cv={min(r['coherence_cv'] for r in pipeline_results):.4f})")
    print(f"    Range: {max(r['coherence_cv'] for r in pipeline_results) - min(r['coherence_cv'] for r in pipeline_results):.4f}")

    with open(OUTPUT_DIR / "preprocessing_pipeline.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from data_loader import load_data, prepare_texts

    print("=" * 70)
    print("REVIEW ENHANCEMENT ANALYSES")
    print("=" * 70)

    df = load_data()
    df = prepare_texts(df)
    print(f"Loaded {len(df)} documents")

    # 1. BERTopic 20-seed stability
    print("\n" + "#" * 70)
    print("# 1. BERTopic 20-Seed Stability")
    print("#" * 70)
    bertopic_result = run_bertopic_stability_20seeds(df, n_seeds=20)

    # 2. NMF stability
    print("\n" + "#" * 70)
    print("# 2. NMF 20-Seed Stability")
    print("#" * 70)
    nmf_result = run_nmf_stability(df, n_seeds=20, k=12)

    # 3. Statistical tests (no data dependencies on above)
    print("\n" + "#" * 70)
    print("# 3. Statistical Significance Tests")
    print("#" * 70)
    stat_result = run_statistical_tests()

    # 4. Preprocessing pipeline
    print("\n" + "#" * 70)
    print("# 4. Preprocessing Pipeline (Incremental)")
    print("#" * 70)
    pipeline_result = run_preprocessing_pipeline(df, k=12)

    print("\n" + "=" * 70)
    print("ALL REVIEW ENHANCEMENTS COMPLETE")
    print("=" * 70)
    print(f"Outputs saved to: {OUTPUT_DIR}")
