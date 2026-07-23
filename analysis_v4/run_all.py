"""
Main runner: Comprehensive Topic Modeling Analysis v4
Language-Aware Topic Modeling for Low-Resource Mental Health Corpora

Stages:
  1. Preprocessing Ablation (RQ2)
  2. Three-Model Comparison: LDA vs NMF vs BERTopic (RQ1, RQ3)
  3. Topic Stability Analysis (20 seeds)
  4. Statistical Comparison (bootstrap CIs, effect sizes)
  5. Topic Network (inter-topic cosine similarity)

Usage:
    python run_all.py              # Run all stages
    python run_all.py --stage 1    # Run only stage N
"""
import sys
import time

from data_loader import load_data, prepare_texts
from preprocessing_ablation import run_preprocessing_ablation
from model_comparison import (
    run_lda_comparison, run_nmf_comparison, run_bertopic_comparison,
    run_top2vec_diagnostic, save_model_comparison,
)
from stability import run_lda_stability, run_bertopic_stability
from statistical_comparison import run_statistical_comparison
from topic_network import run_topic_networks


def main():
    stages = [1, 2, 3, 4, 5]
    if len(sys.argv) > 2 and sys.argv[1] == '--stage':
        stages = [int(sys.argv[2])]

    t_start = time.time()
    print("=" * 70)
    print("COMPREHENSIVE TOPIC MODELING ANALYSIS v4")
    print("Language-Aware Topic Modeling for Low-Resource Mental Health Corpora")
    print("=" * 70)

    df = load_data()

    if 1 in stages:
        run_preprocessing_ablation(df)

    # Persistent state across stages
    state = {}

    if 2 in stages:
        df = prepare_texts(df)
        state['df'] = df
        lda_results, optimal_k, dictionary, texts_filtered = run_lda_comparison(df)
        state['lda_results'] = lda_results
        state['optimal_k'] = optimal_k
        state['dictionary'] = dictionary
        state['texts_filtered'] = texts_filtered

        nmf_results, nmf_k = run_nmf_comparison(df)
        state['nmf_results'] = nmf_results
        state['nmf_k'] = nmf_k

        top2vec_diag = run_top2vec_diagnostic(df)

        bertopic_result = run_bertopic_comparison(df)
        state['bertopic_result'] = bertopic_result

        save_model_comparison(lda_results, optimal_k, nmf_results, nmf_k, bertopic_result, top2vec_diag)

    if 3 in stages:
        if 'df' not in state:
            df = prepare_texts(df)
            state['df'] = df
            lda_results, optimal_k, *_ = run_lda_comparison(df)
            state['lda_results'] = lda_results
            state['optimal_k'] = optimal_k
        run_lda_stability(state['df'], n_seeds=20, k=state['optimal_k'])
        run_bertopic_stability(state['df'], n_seeds=5)

    if 4 in stages:
        if 'lda_results' not in state:
            df = prepare_texts(df)
            state['df'] = df
            lda_results, optimal_k, *_ = run_lda_comparison(df)
            state['lda_results'] = lda_results
            state['optimal_k'] = optimal_k
            nmf_results, nmf_k = run_nmf_comparison(df)
            state['nmf_results'] = nmf_results
            state['nmf_k'] = nmf_k
            bertopic_result = run_bertopic_comparison(df)
            state['bertopic_result'] = bertopic_result
        run_statistical_comparison(
            state['lda_results'], state['nmf_results'],
            state.get('nmf_k', 15), state['bertopic_result'],
        )

    if 5 in stages:
        if 'lda_results' not in state:
            df = prepare_texts(df)
            state['df'] = df
            lda_results, optimal_k, *_ = run_lda_comparison(df)
            state['lda_results'] = lda_results
            state['optimal_k'] = optimal_k
            nmf_results, nmf_k = run_nmf_comparison(df)
            state['nmf_results'] = nmf_results
            state['nmf_k'] = nmf_k
            bertopic_result = run_bertopic_comparison(df)
            state['bertopic_result'] = bertopic_result
        run_topic_networks(
            state['lda_results'][state['optimal_k']]['model_gensim'],
            state['optimal_k'],
            state['bertopic_result'],
        )

    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"ALL STAGES COMPLETE. Total time: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
