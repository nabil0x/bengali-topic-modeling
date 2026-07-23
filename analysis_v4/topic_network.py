"""Stage 5: Topic Network.

Build inter-topic cosine similarity networks for LDA, NMF, and BERTopic.
Detect communities, visualize, and compute network metrics.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

from config import OUTPUT_DIR


def build_topic_network_lda(lda_model, k, topn=200):
    print("  Building LDA topic network...")
    topic_words = [dict(lda_model.show_topic(idx, topn=topn)) for idx in range(k)]
    all_words = set()
    for tw in topic_words:
        all_words.update(tw.keys())
    all_words = sorted(all_words)

    topic_vectors = np.zeros((k, len(all_words)))
    for i, tw in enumerate(topic_words):
        for j, word in enumerate(all_words):
            topic_vectors[i, j] = tw.get(word, 0.0)

    sim_matrix = cosine_similarity(topic_vectors)
    return sim_matrix, list(range(k))


def build_topic_network_nmf(nmf_model, k):
    print("  Building NMF topic network...")
    H = nmf_model.components_
    sim_matrix = cosine_similarity(H)
    return sim_matrix, list(range(k))


def build_topic_network_bertopic(topic_model):
    print("  Building BERTopic topic network...")
    topic_info = topic_model.get_topic_info()
    topic_ids = [t for t in topic_info['Topic'].values if t != -1]

    topic_words = []
    for tid in topic_ids:
        words = dict(topic_model.get_topic(tid))
        topic_words.append(words)

    all_words = set()
    for tw in topic_words:
        all_words.update(tw.keys())
    all_words = sorted(all_words)

    if not all_words:
        return np.zeros((len(topic_ids), len(topic_ids))), topic_ids

    topic_vectors = np.zeros((len(topic_ids), len(all_words)))
    for i, tw in enumerate(topic_words):
        for j, word in enumerate(all_words):
            topic_vectors[i, j] = tw.get(word, 0.0)

    sim_matrix = cosine_similarity(topic_vectors)
    return sim_matrix, topic_ids


def analyze_network(sim_matrix, topic_ids, model_name):
    n = len(topic_ids)
    if n < 2:
        return {'model': model_name, 'n_topics': n, 'note': 'Too few topics'}

    G = nx.Graph()
    threshold = 0.1
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] > threshold:
                G.add_edge(topic_ids[i], topic_ids[j], weight=float(sim_matrix[i, j]))

    n_edges = G.number_of_edges()
    density = nx.density(G)

    communities = {}
    if n_edges > 0:
        try:
            from networkx.algorithms.community import louvain_communities
            comms = louvain_communities(G, weight='weight', seed=42)
            for i, comm in enumerate(comms):
                for node in comm:
                    communities[node] = i
        except Exception:
            for i, comp in enumerate(nx.connected_components(G)):
                for node in comp:
                    communities[node] = i

    centrality = nx.degree_centrality(G)
    clustering = nx.clustering(G, weight='weight')
    betweenness = nx.betweenness_centrality(G, weight='weight') if n_edges > 0 else {}

    print(f"\n  {model_name} Network: {n} nodes, {n_edges} edges, "
          f"density={density:.4f}, communities={len(set(communities.values())) if communities else 0}")
    if centrality:
        top3 = sorted(centrality.items(), key=lambda x: -x[1])[:3]
        print(f"    Most central: {top3}")

    return {
        'model': model_name,
        'n_topics': n,
        'n_edges': n_edges,
        'density': round(density, 4),
        'n_communities': len(set(communities.values())) if communities else 0,
        'communities': {str(k): v for k, v in communities.items()},
        'centrality': {str(k): round(v, 4) for k, v in centrality.items()},
        'betweenness': {str(k): round(v, 4) for k, v in betweenness.items()},
        'clustering': {str(k): round(v, 4) for k, v in clustering.items()},
    }


def visualize_network(sim_matrix, topic_ids, model_name, threshold=0.1):
    n = len(topic_ids)
    if n < 2:
        return

    G = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] > threshold:
                G.add_edge(topic_ids[i], topic_ids[j], weight=float(sim_matrix[i, j]))

    if G.number_of_edges() == 0:
        print(f"    {model_name}: No edges above threshold")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42, weight='weight')
    weights = [d['weight'] * 5 for _, _, d in G.edges(data=True)]

    nx.draw_networkx_nodes(G, pos, node_size=500, node_color='lightblue', ax=ax)
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5, ax=ax)
    nx.draw_networkx_labels(G, pos, {nid: str(nid) for nid in topic_ids}, font_size=8, ax=ax)

    ax.set_title(f"{model_name} Topic Similarity Network", fontsize=14)
    ax.axis('off')
    plt.tight_layout()
    fname = OUTPUT_DIR / f"network_{model_name.lower()}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {fname}")


def run_topic_networks(lda_model, k, bertopic_result, nmf_model=None, nmf_k=None):
    print("\n" + "=" * 70)
    print("STAGE 5: TOPIC NETWORKS")
    print("=" * 70)

    all_results = {}

    sim_lda, ids_lda = build_topic_network_lda(lda_model, k)
    all_results['lda'] = analyze_network(sim_lda, ids_lda, 'LDA')
    visualize_network(sim_lda, ids_lda, 'LDA')

    sim_bt, ids_bt = build_topic_network_bertopic(bertopic_result['model'])
    all_results['bertopic'] = analyze_network(sim_bt, ids_bt, 'BERTopic')
    visualize_network(sim_bt, ids_bt, 'BERTopic')

    if nmf_model is not None:
        sim_nmf, ids_nmf = build_topic_network_nmf(nmf_model, nmf_k or 15)
        all_results['nmf'] = analyze_network(sim_nmf, ids_nmf, 'NMF')
        visualize_network(sim_nmf, ids_nmf, 'NMF')

    with open(OUTPUT_DIR / "topic_networks.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    return all_results
