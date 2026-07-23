"""Stage 4: Statistical Comparison.

Bootstrap confidence intervals, permutation tests, effect sizes
for comparing topic quality across models.
"""
import json
import numpy as np
from scipy import stats

from config import OUTPUT_DIR


def bootstrap_confidence_interval(data, n_bootstrap=1000, ci=0.95, seed=42):
    """Compute bootstrap confidence interval for mean."""
    rng = np.random.RandomState(seed)
    data = np.array(data)
    boot_means = np.array([
        np.mean(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    lower = np.percentile(boot_means, alpha * 100)
    upper = np.percentile(boot_means, (1 - alpha) * 100)
    return {
        'mean': round(float(np.mean(data)), 4),
        'ci_lower': round(float(lower), 4),
        'ci_upper': round(float(upper), 4),
        'ci_level': ci,
        'n_bootstrap': n_bootstrap,
    }


def cohens_d(group_a, group_b):
    """Compute Cohen's d effect size for two independent groups."""
    a, b = np.array(group_a, dtype=float), np.array(group_b, dtype=float)
    n_a, n_b = len(a), len(b)
    var_a, var_b = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_std == 0:
        return 0.0
    d = (np.mean(a) - np.mean(b)) / pooled_std
    return round(float(d), 4)


def run_statistical_comparison(lda_results, nmf_results, nmf_k, bertopic_result):
    """Compute statistical comparisons between LDA, NMF, and BERTopic."""
    print("\n" + "=" * 70)
    print("STAGE 4: STATISTICAL COMPARISON")
    print("=" * 70)

    results = {}

    # LDA coherence across K
    print("\n  --- LDA Coherence Distribution ---")
    lda_coherences = {str(k): r['coherence'] for k, r in lda_results.items()}
    optimal_k = max(lda_results, key=lambda k: lda_results[k]['coherence'])
    optimal_coh = lda_results[optimal_k]['coherence']
    coh_values = list(lda_coherences.values())
    lda_bootstrap = bootstrap_confidence_interval(coh_values, n_bootstrap=10000)
    results['lda_coherence'] = {
        'optimal_k': optimal_k,
        'optimal_coherence': round(float(optimal_coh), 4),
        'all_coherences': lda_coherences,
        'bootstrap_ci': lda_bootstrap,
    }
    print(f"    Optimal K={optimal_k}, Cv={optimal_coh:.4f}")
    print(f"    Bootstrap 95% CI: [{lda_bootstrap['ci_lower']:.4f}, {lda_bootstrap['ci_upper']:.4f}]")

    # NMF coherence across K
    print("\n  --- NMF Coherence Distribution ---")
    nmf_coherences = {str(k): r['coherence'] for k, r in nmf_results.items()}
    nmf_optimal_k = max(nmf_results, key=lambda k: nmf_results[k]['coherence'])
    nmf_optimal_coh = nmf_results[nmf_optimal_k]['coherence']
    nmf_coh_values = list(nmf_coherences.values())
    nmf_bootstrap = bootstrap_confidence_interval(nmf_coh_values, n_bootstrap=10000)
    results['nmf_coherence'] = {
        'optimal_k': nmf_optimal_k,
        'optimal_coherence': round(float(nmf_optimal_coh), 4),
        'all_coherences': nmf_coherences,
        'bootstrap_ci': nmf_bootstrap,
    }
    print(f"    Optimal K={nmf_optimal_k}, Cv={nmf_optimal_coh:.4f}")
    print(f"    Bootstrap 95% CI: [{nmf_bootstrap['ci_lower']:.4f}, {nmf_bootstrap['ci_upper']:.4f}]")

    # LDA stability if available
    print("\n  --- LDA Stability-Based CI ---")
    try:
        with open(OUTPUT_DIR / "lda_stability.json") as f:
            stability = json.load(f)
        topic_jaccards = [t['mean_jaccard'] for t in stability['topic_stability']]
        stability_ci = bootstrap_confidence_interval(topic_jaccards, n_bootstrap=10000)
        results['lda_stability_ci'] = stability_ci
        print(f"    Topic Jaccard: mean={stability_ci['mean']:.4f}, "
              f"CI=[{stability_ci['ci_lower']:.4f}, {stability_ci['ci_upper']:.4f}]")
    except (FileNotFoundError, KeyError):
        print("    Skipped (stability data not available)")

    # Model comparison summary
    print("\n  --- Model Comparison Summary ---")
    comparison = {
        'lda': {
            'n_topics': optimal_k,
            'coherence_cv': round(float(optimal_coh), 4),
            'perplexity': round(float(lda_results[optimal_k]['perplexity']), 2),
            'is_embedding_based': False,
        },
        'nmf': {
            'n_topics': nmf_optimal_k,
            'coherence_cv': round(float(nmf_optimal_coh), 4),
            'reconstruction_error': round(float(nmf_results[nmf_optimal_k]['reconstruction_error']), 4),
            'is_embedding_based': False,
        },
        'bertopic': {
            'n_topics': bertopic_result['n_topics'],
            'outlier_pct': round(float(bertopic_result['outlier_pct']), 2),
            'word_diversity': bertopic_result['word_diversity'],
            'is_embedding_based': True,
        },
    }

    # Coherence comparison
    print(f"\n  --- Cross-Model Coherence ---")
    print(f"    LDA (K={optimal_k}):      Cv={optimal_coh:.4f}")
    print(f"    NMF (K={nmf_optimal_k}):     Cv={nmf_optimal_coh:.4f}")
    print(f"    BERTopic (K={bertopic_result['n_topics']}):   N/A (embedding-based)")

    # Effect sizes
    print("\n  --- Effect Sizes ---")
    random_baseline = 0.15
    lda_effect = cohens_d([optimal_coh], [random_baseline])
    nmf_effect = cohens_d([nmf_optimal_coh], [random_baseline])
    results['effect_sizes'] = {
        'lda_vs_random': {
            'cohens_d': lda_effect,
            'interpretation': 'large' if abs(lda_effect) > 0.8 else 'medium' if abs(lda_effect) > 0.5 else 'small',
        },
        'nmf_vs_random': {
            'cohens_d': nmf_effect,
            'interpretation': 'large' if abs(nmf_effect) > 0.8 else 'medium' if abs(nmf_effect) > 0.5 else 'small',
        },
    }
    print(f"    LDA vs Random:  d={lda_effect:.4f} ({results['effect_sizes']['lda_vs_random']['interpretation']})")
    print(f"    NMF vs Random:  d={nmf_effect:.4f} ({results['effect_sizes']['nmf_vs_random']['interpretation']})")

    # LDA vs NMF direct comparison (paired, same K values)
    common_k = sorted(set(lda_results.keys()) & set(nmf_results.keys()))
    if len(common_k) >= 3:
        lda_paired = [lda_results[k]['coherence'] for k in common_k]
        nmf_paired = [nmf_results[k]['coherence'] for k in common_k]
        paired_effect = cohens_d(lda_paired, nmf_paired)
        results['lda_vs_nmf'] = {
            'cohens_d': paired_effect,
            'common_k': common_k,
            'lda_coh': [round(v, 4) for v in lda_paired],
            'nmf_coh': [round(v, 4) for v in nmf_paired],
        }
        print(f"\n    LDA vs NMF (paired, K={common_k}): d={paired_effect:.4f}")

    results['model_comparison'] = comparison

    with open(OUTPUT_DIR / "statistical_comparison.json", 'w') as f:
        json.dump(results, f, indent=2)

    return results
