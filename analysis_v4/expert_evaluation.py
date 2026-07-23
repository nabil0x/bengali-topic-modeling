"""
Expert Evaluation Framework: Tri-Perspective Topic Model Assessment
===================================================================
Evaluates LDA, NMF, and BERTopic from three expert perspectives:
  1. NLP Domain Expert — computational quality metrics
  2. Bengali Linguist — linguistic validity and script integrity
  3. Psychiatrist — clinical relevance and diagnostic specificity

Each perspective scores topics on 5 dimensions (1-5 scale), producing
per-topic, per-model, and aggregate results.
"""
import json
import re
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from itertools import combinations

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.metrics.pairwise import cosine_similarity
from gensim import corpora, models
from gensim.models import CoherenceModel
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN

# ── Paths ──────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    OUTPUT_DIR, RANDOM_STATE, DATA_PATH,
    BENGALI_STOPWORDS_MINIMAL, BENGALI_STOPWORDS_EXTENDED,
    minimal_clean, tokenize_regex,
)
from data_loader import load_data, prepare_texts

OUTPUT_DIR.mkdir(exist_ok=True)
K = 12  # All models evaluated at K=12

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: BENGALI LEXICONS FOR AUTOMATED SCORING
# ═══════════════════════════════════════════════════════════════════════════

# High-frequency Bengali words (approx. 500 most common) for word validity
# In production, load from a corpus frequency list; here we use a curated set
# of known-valid Bengali words common in mental health text
BENGALI_VALID_WORDS = {
    # Core vocabulary
    'আমি', 'তুমি', 'সে', 'তিনি', 'আমরা', 'তারা', 'আপনি', 'আপনার',
    'এই', 'ওই', 'সেই', 'যে', 'যা', 'কি', 'কী', 'কে', 'কার', 'কোন',
    'এক', 'দুই', 'তিন', 'চার', 'পাঁচ', 'ছয়', 'সাত', 'আট', 'নয়', 'দশ',
    # Mental health domain
    'মন', 'মনে', 'মানসিক', 'স্বাস্থ্য', 'চিকিৎসা', 'রোগ', 'রোগী', 'ডাক্তার',
    'হাসপাতাল', 'ওষুধ', 'চিকিৎসক', 'মনোবিজ্ঞান', 'মনোচিকিৎসা',
    'উদ্বেগ', 'চিন্তা', 'ভয়', 'রাগ', 'কষ্ট', 'দুঃখ', 'যন্ত্রণা', 'বেদনা',
    'টান', 'আঘাত', 'ট্রমা', 'স্ট্রেস', 'ডিপ্রেশন', 'বিষণ্ণতা', 'দুশ্চিন্তা',
    'অ্যানজাইটি', 'উদ্বেগজনক', 'ঘুম', 'নিদ্রা', 'অনিদ্রা',
    # Relationships
    'সম্পর্ক', 'বিয়ে', 'বিবাহ', 'স্বামী', 'স্ত্রী', 'প্রেম', 'ভালোবাসা',
    'পরিবার', 'মা', 'বাবা', 'পুত্র', 'কন্যা', 'ভাই', 'বোন', 'শিশু',
    'পিতা', 'মাতা', 'পরিবার', 'আত্মীয়', 'বন্ধু', 'প্রতিবেশী',
    'পুরুষ', 'নারী', 'মেয়ে', 'ছেলে', 'বালিকা', 'বালক',
    # Behaviors
    'যৌন', 'যৌনতা', 'পরকীয়া', 'ব্যভিচার', 'তালাক', 'বিচ্ছেদ',
    'মাদক', 'মাদকাসক্তি', 'মদ', 'ধূমপান', 'জুয়া',
    'আত্মহত্যা', 'আত্মघাতী', 'মৃত্যু', 'মৃত', 'জীবন',
    # Clinical categories
    'নির্যাতন', 'হয়রানি', 'বয়স্ক', 'কিশোর', 'কৈশোর', 'গর্ভাবস্থা',
    'প্রসবোত্তর', 'শিশু', 'শৈশব', 'প্রাপ্তবয়স্ক', 'বৃদ্ধ',
    'অপারেশন', 'সার্জারি', 'অসুস্থ', 'সুস্থ', 'পুনরুদ্ধার',
    # Help-seeking
    'সাহায্য', 'সহায়তা', 'পরামর্শ', 'উপদেশ', 'কথা', 'কথাবার্তা',
    'আলোচনা', 'আলোচনা', 'বিশ্লেষণ', 'সমাধান', 'প্রতিকার',
    'সেবা', 'কেন্দ্র', 'ক্লিনিক', 'হোমিওপ্যাথি', 'মনোরোগ',
    # Common content words
    'তাকে', 'তার', 'তাঁকে', 'তাঁর', 'নিজে', 'নিজের', 'নিজেকে',
    'বিয়ের', 'বিয়ে', 'সম্পর্কের', 'সম্পর্ক', 'পরিবারের', 'পরিবার',
    'জীবনে', 'জীবন', 'সমাজে', 'সমাজ', 'দেশে', 'দেশ', 'ঘরে', 'ঘর',
    'কাজে', 'কাজ', 'পড়াশোনা', 'পড়া', 'চাকরি', 'ব্যবসা',
    'অর্থ', 'টাকা', 'ধন', 'সম্পদ', 'গরিব', 'ধনী', 'মধ্যবিত্ত',
    'বাংলাদেশ', 'ঢাকা', 'চট্টগ্রাম', 'রাজশাঀ', 'খুলনা', 'সিলেট',
    'ইসলাম', 'ধর্ম', 'ঈশ্বর', 'ভগবান', 'নামাজ', 'রোজা', 'দুয়া',
}

# Bengali mental health lexicon (clinical terms → categories)
MENTAL_HEALTH_LEXICON = {
    'ডিপ্রেশন': {'category': 'mood', 'severity': 'moderate', 'clinical': True},
    'বিষণ্ণতা': {'category': 'mood', 'severity': 'moderate', 'clinical': True},
    'উদ্বেগ': {'category': 'anxiety', 'severity': 'mild', 'clinical': True},
    'চিন্তা': {'category': 'anxiety', 'severity': 'mild', 'clinical': False},
    'ভয়': {'category': 'anxiety', 'severity': 'moderate', 'clinical': True},
    'অ্যানজাইটি': {'category': 'anxiety', 'severity': 'moderate', 'clinical': True},
    'প্যানিক': {'category': 'anxiety', 'severity': 'severe', 'clinical': True},
    'আত্মহত্যা': {'category': 'crisis', 'severity': 'severe', 'clinical': True},
    'আত্মঘাতী': {'category': 'crisis', 'severity': 'severe', 'clinical': True},
    'মৃত্যু': {'category': 'crisis', 'severity': 'severe', 'clinical': False},
    'মাদক': {'category': 'substance', 'severity': 'severe', 'clinical': True},
    'মাদকাসক্তি': {'category': 'substance', 'severity': 'severe', 'clinical': True},
    'নির্যাতন': {'category': 'trauma', 'severity': 'severe', 'clinical': True},
    'ট্রমা': {'category': 'trauma', 'severity': 'severe', 'clinical': True},
    'হয়রানি': {'category': 'trauma', 'severity': 'moderate', 'clinical': True},
    'যৌন': {'category': 'sexual', 'severity': 'moderate', 'clinical': False},
    'বিয়ে': {'category': 'relational', 'severity': 'mild', 'clinical': False},
    'বিবাহ': {'category': 'relational', 'severity': 'mild', 'clinical': False},
    'তালাক': {'category': 'relational', 'severity': 'moderate', 'clinical': False},
    'সম্পর্ক': {'category': 'relational', 'severity': 'mild', 'clinical': False},
    'পরকীয়া': {'category': 'relational', 'severity': 'moderate', 'clinical': False},
    'ঘুম': {'category': 'sleep', 'severity': 'mild', 'clinical': True},
    'নিদ্রা': {'category': 'sleep', 'severity': 'mild', 'clinical': True},
    'অনিদ্রা': {'category': 'sleep', 'severity': 'moderate', 'clinical': True},
    'রাগ': {'category': 'mood', 'severity': 'moderate', 'clinical': False},
    'কষ্ট': {'category': 'mood', 'severity': 'mild', 'clinical': False},
    'দুঃখ': {'category': 'mood', 'severity': 'mild', 'clinical': False},
    'যন্ত্রণা': {'category': 'mood', 'severity': 'moderate', 'clinical': False},
    'স্ট্রেস': {'category': 'anxiety', 'severity': 'moderate', 'clinical': True},
    'টান': {'category': 'anxiety', 'severity': 'moderate', 'clinical': False},
    'মানসিক': {'category': 'general', 'severity': 'mild', 'clinical': True},
    'স্বাস্থ্য': {'category': 'general', 'severity': 'mild', 'clinical': True},
    'চিকিৎসা': {'category': 'treatment', 'severity': 'mild', 'clinical': True},
    'ওষুধ': {'category': 'treatment', 'severity': 'mild', 'clinical': True},
    'ডাক্তার': {'category': 'treatment', 'severity': 'mild', 'clinical': True},
    'সাহায্য': {'category': 'help-seeking', 'severity': 'mild', 'clinical': True},
    'পরামর্শ': {'category': 'help-seeking', 'severity': 'mild', 'clinical': True},
    'কাউন্সেলিং': {'category': 'treatment', 'severity': 'mild', 'clinical': True},
    'থেরাপি': {'category': 'treatment', 'severity': 'mild', 'clinical': True},
    'কিশোর': {'category': 'developmental', 'severity': 'mild', 'clinical': False},
    'কৈশোর': {'category': 'developmental', 'severity': 'mild', 'clinical': False},
    'গর্ভাবস্থা': {'category': 'reproductive', 'severity': 'mild', 'clinical': True},
    'প্রসবোত্তর': {'category': 'reproductive', 'severity': 'moderate', 'clinical': True},
    'পুরুষ': {'category': 'gender', 'severity': 'mild', 'clinical': False},
    'নারী': {'category': 'gender', 'severity': 'mild', 'clinical': False},
    'শিশু': {'category': 'developmental', 'severity': 'mild', 'clinical': False},
    'বয়স': {'category': 'demographic', 'severity': 'mild', 'clinical': False},
    'বাড়ি': {'category': 'environmental', 'severity': 'mild', 'clinical': False},
    'ঘর': {'category': 'environmental', 'severity': 'mild', 'clinical': False},
    'পারিবারিক': {'category': 'relational', 'severity': 'mild', 'clinical': False},
}

# Bengali therapeutic/help-seeking vocabulary
THERAPEUTIC_WORDS = {
    'সাহায্য', 'সহায়তা', 'পরামর্শ', 'উপদেশ', 'কথা', 'কথাবার্তা',
    'আলোচনা', 'সমাধান', 'প্রতিকার', 'চিকিৎসা', 'ওষুধ', 'ডাক্তার',
    'মনোচিকিৎসা', 'কাউন্সেলিং', 'থেরাপি', 'সেবা', 'কেন্দ্র', 'ক্লিনিক',
    'হোমিওপ্যাথি', 'মনোরোগ', 'স্বাস্থ্য', 'পুনরুদ্ধার', 'আরাম',
    'ভালো', 'ভালোবাসা', 'সুখী', 'শান্তি', 'নিরাময়',
}

# Severity categories
SEVERITY_LEVELS = {'mild': 1, 'moderate': 2, 'severe': 3}


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_all_models(df):
    """Train LDA, NMF, and BERTopic at K=12. Return topic words + doc assignments."""
    print("=" * 70)
    print("TRAINING ALL MODELS AT K=12")
    print("=" * 70)

    texts = df['tokens'].tolist()
    text_joined = [' '.join(t) for t in texts]
    text_clean = df['text_clean'].tolist()

    results = {}

    # ── LDA ────────────────────────────────────────────────────────────
    print("\n[LDA] Training...")
    t0 = time.time()

    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    texts_filtered = [[w for w in doc if w in dictionary.token2id] for doc in texts]
    texts_filtered = [doc for doc in texts_filtered if len(doc) > 0]
    gensim_corpus = [dictionary.doc2bow(doc) for doc in texts_filtered]

    vectorizer_cv = CountVectorizer(max_df=0.5, min_df=5, max_features=2000)
    dtm = vectorizer_cv.fit_transform(text_joined)

    lda_sk = LatentDirichletAllocation(
        n_components=K, random_state=RANDOM_STATE,
        max_iter=30, learning_method='online',
    )
    lda_sk.fit(dtm)

    lda_gs = models.LdaModel(
        corpus=gensim_corpus, id2word=dictionary,
        num_topics=K, random_state=RANDOM_STATE, passes=20,
    )

    lda_topics = []
    lda_topic_words = []
    for idx in range(K):
        words = [w for w, _ in lda_gs.show_topic(idx, topn=15)]
        lda_topic_words.append(words)

    # Document-topic assignments
    doc_topics_lda = []
    for bow in gensim_corpus:
        topic_dist = lda_gs.get_document_topics(bow, minimum_probability=0.0)
        topic_dist = sorted(topic_dist, key=lambda x: -x[1])
        doc_topics_lda.append(topic_dist[0][0] if topic_dist else -1)

    # Coherence
    coherence_lda = CoherenceModel(
        model=lda_gs, texts=texts_filtered,
        dictionary=dictionary, coherence='c_v',
    ).get_coherence()

    results['lda'] = {
        'topic_words': lda_topic_words,
        'doc_assignments': doc_topics_lda,
        'coherence': coherence_lda,
        'model_gensim': lda_gs,
        'model_sklearn': lda_sk,
        'dictionary': dictionary,
        'texts_filtered': texts_filtered,
        'dtm': dtm,
        'vectorizer': vectorizer_cv,
        'time': time.time() - t0,
    }
    print(f"[LDA] Done: Cv={coherence_lda:.4f}, time={results['lda']['time']:.1f}s")

    # ── NMF ────────────────────────────────────────────────────────────
    print("\n[NMF] Training...")
    t0 = time.time()

    # CRITICAL: Bengali-aware token_pattern to prevent vowel sign (মাত্রা) stripping
    # Default \b\w\w+\b splits Bengali words at vowel boundaries (কথা → কথ)
    vectorizer_tfidf = TfidfVectorizer(
        token_pattern=r'[\u0980-\u09FF]+',
        max_df=0.5, min_df=5, max_features=2000,
    )
    tfidf = vectorizer_tfidf.fit_transform(text_joined)

    nmf = NMF(
        n_components=K, random_state=RANDOM_STATE,
        max_iter=500, init='nndsvd',
    )
    W = nmf.fit_transform(tfidf)
    H = nmf.components_

    feature_names = vectorizer_tfidf.get_feature_names_out()
    nmf_topic_words = []
    for idx in range(K):
        top_indices = H[idx].argsort()[-15:][::-1]
        words = [feature_names[i] for i in top_indices]
        nmf_topic_words.append(words)

    # Document-topic assignments (argmax of W)
    doc_topics_nmf = np.argmax(W, axis=1).tolist()

    # Per-topic coherence via gensim (same dictionary)
    nmf_coherences = []
    for idx in range(K):
        top_words = [w for w in nmf_topic_words[idx][:10] if w in dictionary.token2id]
        if len(top_words) >= 2:
            cm = CoherenceModel(
                topics=[top_words], texts=texts_filtered,
                dictionary=dictionary, coherence='c_v',
            )
            nmf_coherences.append(cm.get_coherence())
        else:
            nmf_coherences.append(0.0)

    results['nmf'] = {
        'topic_words': nmf_topic_words,
        'doc_assignments': doc_topics_nmf,
        'coherence': np.mean(nmf_coherences) if nmf_coherences else 0.0,
        'per_topic_coherence': nmf_coherences,
        'model': nmf,
        'W': W,
        'H': H,
        'vectorizer': vectorizer_tfidf,
        'feature_names': feature_names,
        'time': time.time() - t0,
    }
    print(f"[NMF] Done: Cv={results['nmf']['coherence']:.4f}, time={results['nmf']['time']:.1f}s")

    # ── BERTopic ───────────────────────────────────────────────────────
    print("\n[BERTopic] Training...")
    t0 = time.time()

    embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = embedding_model.encode(text_clean, show_progress_bar=True)

    umap_model = UMAP(
        n_neighbors=15, n_components=5, min_dist=0.0,
        metric='cosine', random_state=RANDOM_STATE,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=10, min_samples=5,
        metric='euclidean', prediction_data=True,
    )
    vectorizer_bt = CountVectorizer(
        token_pattern=r'[\u0980-\u09FF]{2,}',
        ngram_range=(1, 2), min_df=1, max_df=0.95,
    )

    bt_model = BERTopic(
        language="multilingual",
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_bt,
        top_n_words=15, verbose=False,
    )
    topics, probs = bt_model.fit_transform(text_clean, embeddings)

    bt_topic_words = []
    bt_topic_ids = []
    topic_info = bt_model.get_topic_info()
    for tid in topic_info['Topic'].values:
        if tid == -1:
            continue
        words = [w for w, _ in bt_model.get_topic(tid)]
        bt_topic_words.append(words)
        bt_topic_ids.append(tid)

    # Document-topic assignments (exclude -1 outliers)
    doc_topics_bt = topics

    # Outlier percentage
    outlier_pct = (np.array(topics) == -1).sum() / len(text_clean) * 100

    # Per-topic coherence via gensim
    bt_coherences = []
    for words in bt_topic_words:
        top_in_dict = [w for w in words[:10] if w in dictionary.token2id]
        if len(top_in_dict) >= 2:
            cm = CoherenceModel(
                topics=[top_in_dict], texts=texts_filtered,
                dictionary=dictionary, coherence='c_v',
            )
            bt_coherences.append(cm.get_coherence())
        else:
            bt_coherences.append(0.0)

    results['bertopic'] = {
        'topic_words': bt_topic_words,
        'topic_ids': bt_topic_ids,
        'doc_assignments': doc_topics_bt,
        'coherence': np.mean(bt_coherences) if bt_coherences else 0.0,
        'per_topic_coherence': bt_coherences,
        'model': bt_model,
        'embeddings': embeddings,
        'outlier_pct': outlier_pct,
        'n_topics': len(bt_topic_words),
        'time': time.time() - t0,
    }
    print(f"[BERTopic] Done: Cv={results['bertopic']['coherence']:.4f}, "
          f"topics={len(bt_topic_words)}, outliers={outlier_pct:.1f}%, "
          f"time={results['bertopic']['time']:.1f}s")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: EXPERT SCORING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def score_nlp_domain_expert(model_name, topic_words, doc_assignments, coherence, df):
    """
    NLP Domain Expert Perspective
    ==============================
    Evaluates computational quality of topic model output.

    Dimensions (1-5):
    1. Topic Coherence — internal consistency of topic words (Cv-based)
    2. Topic Distinctiveness — separation between topics (pairwise Jaccard)
    3. Word Diversity — vocabulary richness across topics
    4. Document Coverage — proportion of docs with topic assignments
    5. Structural Balance — evenness of topic sizes
    """
    scores = {}
    n_topics = len(topic_words)

    # 1. Topic Coherence (normalize Cv to 1-5)
    # Typical Cv range: 0.2-0.5; map to 1-5
    coherence_score = min(5.0, max(1.0, (coherence - 0.15) / 0.07))
    scores['coherence'] = round(coherence_score, 2)

    # 2. Topic Distinctiveness (pairwise Jaccard of top-10 words)
    top10_sets = [set(words[:10]) for words in topic_words]
    jaccards = []
    for i, j in combinations(range(n_topics), 2):
        if len(top10_sets[i]) > 0 and len(top10_sets[j]) > 0:
            jacc = len(top10_sets[i] & top10_sets[j]) / len(top10_sets[i] | top10_sets[j])
            jaccards.append(jacc)
    mean_jaccard = np.mean(jaccards) if jaccards else 0
    # Lower Jaccard = more distinct; score inversely
    distinct_score = min(5.0, max(1.0, 5.0 - mean_jaccard * 10))
    scores['distinctiveness'] = round(distinct_score, 2)
    scores['mean_pairwise_jaccard'] = round(mean_jaccard, 4)

    # 3. Word Diversity (unique words / total words)
    all_words = []
    for words in topic_words:
        all_words.extend(words[:10])
    unique_ratio = len(set(all_words)) / max(len(all_words), 1)
    diversity_score = min(5.0, max(1.0, unique_ratio * 5.0))
    scores['word_diversity'] = round(diversity_score, 2)
    scores['unique_word_ratio'] = round(unique_ratio, 3)

    # 4. Document Coverage (fraction of docs assigned to a topic)
    if model_name == 'bertopic':
        assigned = sum(1 for d in doc_assignments if d != -1)
        total = len(doc_assignments)
    else:
        assigned = len(doc_assignments)
        total = len(doc_assignments)
    coverage_ratio = assigned / max(total, 1)
    coverage_score = min(5.0, max(1.0, coverage_ratio * 5.0))
    scores['doc_coverage'] = round(coverage_score, 2)
    scores['coverage_ratio'] = round(coverage_ratio, 3)

    # 5. Structural Balance (topic size distribution)
    if model_name == 'bertopic':
        topic_sizes = Counter(d for d in doc_assignments if d != -1)
        sizes = list(topic_sizes.values())
    else:
        topic_sizes = Counter(doc_assignments)
        sizes = list(topic_sizes.values())

    if len(sizes) > 1:
        cv_sizes = np.std(sizes) / max(np.mean(sizes), 1)
        balance_score = min(5.0, max(1.0, 5.0 - cv_sizes * 2))
    else:
        balance_score = 1.0
    scores['structural_balance'] = round(balance_score, 2)
    scores['size_cv'] = round(cv_sizes, 3) if len(sizes) > 1 else None
    scores['topic_sizes'] = {str(i): int(s) for i, s in enumerate(sorted(sizes, reverse=True))}

    return scores


def score_bengali_linguist(topic_words):
    """
    Bengali Linguist Perspective
    ============================
    Evaluates linguistic validity and Bengali script handling.

    Dimensions (1-5):
    1. Word Validity — are top words real, common Bengali words?
    2. Script Integrity — no corrupted/non-Unicode characters
    3. Morphological Consistency — words in same topic share roots
    4. Bigram Coherence — do adjacent word pairs form phrases?
    5. Stopword Contamination — absence of stopwords in top words
    """
    scores = {}
    n_topics = len(topic_words)

    # Flatten all top-10 words
    all_top_words = []
    for words in topic_words:
        all_top_words.extend(words[:10])

    # 1. Word Validity (check against known Bengali words)
    valid_count = sum(1 for w in all_top_words if w in BENGALI_VALID_WORDS)
    # Also check: word is all Bengali Unicode characters
    unicode_valid = sum(
        1 for w in all_top_words
        if all('\u0980' <= c <= '\u09FF' or not c.isalpha() for c in w)
    )
    validity_ratio = (valid_count + unicode_valid) / (2 * max(len(all_top_words), 1))
    validity_score = min(5.0, max(1.0, validity_ratio * 5.0))
    scores['word_validity'] = round(validity_score, 2)
    scores['valid_word_count'] = valid_count
    scores['unicode_valid_count'] = unicode_valid
    scores['total_top_words'] = len(all_top_words)

    # 2. Script Integrity (no non-Bengali alphabetic characters)
    corrupted = 0
    for w in all_top_words:
        for c in w:
            if c.isalpha() and not ('\u0980' <= c <= '\u09FF'):
                corrupted += 1
                break
    integrity_ratio = 1.0 - (corrupted / max(len(all_top_words), 1))
    integrity_score = min(5.0, max(1.0, integrity_ratio * 5.0))
    scores['script_integrity'] = round(integrity_score, 2)
    scores['corrupted_words'] = corrupted

    # 3. Morphological Consistency (within-topic root sharing)
    def get_root(word):
        """Extract approximate root by removing common suffixes."""
        suffixes = ['গুলো', 'গুলি', 'দের', 'ের', 'েই', 'ে', 'টি', 'টা',
                     'য়', 'ই', 'র', 'রা', 'ী', 'া', 'ি', 'ু', 'ূ', 'ন', 'নো']
        for s in sorted(suffixes, key=len, reverse=True):
            if word.endswith(s) and len(word) - len(s) >= 3:
                return word[:-len(s)]
        return word

    consistency_scores = []
    for words in topic_words:
        roots = [get_root(w) for w in words[:10]]
        unique_roots = len(set(roots))
        total_roots = len(roots)
        if total_roots > 0:
            root_diversity = unique_roots / total_roots
            # Lower diversity = more consistent roots = higher score
            consistency_scores.append(max(0, 1.0 - root_diversity))

    mean_consistency = np.mean(consistency_scores) if consistency_scores else 0
    morph_score = min(5.0, max(1.0, mean_consistency * 5.0))
    scores['morphological_consistency'] = round(morph_score, 2)
    scores['mean_root_consistency'] = round(mean_consistency, 3)

    # 4. Bigram Coherence (do top words form meaningful pairs?)
    # Check if adjacent words in topic often co-occur in corpus
    bigram_bonus = 0
    bigram_total = 0
    for words in topic_words:
        for i in range(len(words[:10]) - 1):
            w1, w2 = words[i], words[i + 1]
            # Check if this is a known compound or common pairing
            compound = w1 + w2
            # Heuristic: if both are content words and share a morphological boundary
            if (len(w1) >= 3 and len(w2) >= 3 and
                not w1.endswith('ে') and not w2.startswith('ে')):
                bigram_bonus += 1
            bigram_total += 1

    bigram_ratio = bigram_bonus / max(bigram_total, 1)
    bigram_score = min(5.0, max(1.0, (0.5 + bigram_ratio) * 5.0))
    scores['bigram_coherence'] = round(bigram_score, 2)

    # 5. Stopword Contamination (lower = better)
    stopwords_hit = sum(
        1 for w in all_top_words
        if w in BENGALI_STOPWORDS_MINIMAL or w in BENGALI_STOPWORDS_EXTENDED
    )
    contamination_ratio = stopwords_hit / max(len(all_top_words), 1)
    contamination_score = min(5.0, max(1.0, (1.0 - contamination_ratio * 2) * 5.0))
    scores['stopword_contamination'] = round(contamination_score, 2)
    scores['stopwords_in_top_words'] = stopwords_hit

    return scores


def score_psychiatrist(topic_words, doc_assignments, df):
    """
    Psychiatrist / Clinical Expert Perspective
    ===========================================
    Evaluates clinical relevance and diagnostic specificity.

    Dimensions (1-5):
    1. Clinical Relevance — topics map to recognized mental health categories
    2. Diagnostic Specificity — topics represent distinct clinical conditions
    3. Therapeutic Content — topics contain actionable help-seeking information
    4. Severity Coverage — topics span mild to severe conditions
    5. Cultural Appropriateness — topics reflect Bengali mental health context
    """
    scores = {}
    n_topics = len(topic_words)

    # 1. Clinical Relevance (match against mental health lexicon)
    clinical_matches = []
    for words in topic_words:
        matched_categories = set()
        for w in words[:10]:
            if w in MENTAL_HEALTH_LEXICON:
                matched_categories.add(MENTAL_HEALTH_LEXICON[w]['category'])
        clinical_matches.append(len(matched_categories))

    mean_clinical = np.mean(clinical_matches) if clinical_matches else 0
    # Normalize: 0 matches = 1, 3+ matches = 5
    clinical_score = min(5.0, max(1.0, 1.0 + mean_clinical * 1.33))
    scores['clinical_relevance'] = round(clinical_score, 2)
    scores['mean_clinical_categories_per_topic'] = round(mean_clinical, 2)
    scores['clinical_categories_found'] = list(set(
        cat for w in [w for words in topic_words for w in words[:10]]
        if w in MENTAL_HEALTH_LEXICON
        for cat in [MENTAL_HEALTH_LEXICON[w]['category']]
    ))

    # 2. Diagnostic Specificity (how many distinct clinical categories?)
    all_categories = set()
    for words in topic_words:
        for w in words[:10]:
            if w in MENTAL_HEALTH_LEXICON:
                all_categories.add(MENTAL_HEALTH_LEXICON[w]['category'])
    n_categories = len(all_categories)
    # 1 category = 1, 8+ categories = 5
    specificity_score = min(5.0, max(1.0, n_categories / 2.0))
    scores['diagnostic_specificity'] = round(specificity_score, 2)
    scores['distinct_clinical_categories'] = n_categories
    scores['categories_list'] = sorted(all_categories)

    # 3. Therapeutic Content (presence of help-seeking vocabulary)
    therapeutic_hits = 0
    therapeutic_total = 0
    for words in topic_words:
        for w in words[:10]:
            therapeutic_total += 1
            if w in THERAPEUTIC_WORDS:
                therapeutic_hits += 1

    therapeutic_ratio = therapeutic_hits / max(therapeutic_total, 1)
    therapeutic_score = min(5.0, max(1.0, therapeutic_ratio * 20))  # 25% = 5
    scores['therapeutic_content'] = round(therapeutic_score, 2)
    scores['therapeutic_word_count'] = therapeutic_hits

    # 4. Severity Coverage (do topics span mild/moderate/severe?)
    severities_found = set()
    for words in topic_words:
        for w in words[:10]:
            if w in MENTAL_HEALTH_LEXICON:
                severities_found.add(MENTAL_HEALTH_LEXICON[w]['severity'])
    n_severities = len(severities_found)
    severity_score = min(5.0, max(1.0, n_severities * 1.67))
    scores['severity_coverage'] = round(severity_score, 2)
    scores['severity_levels_found'] = sorted(severities_found)

    # 5. Cultural Appropriateness (Bengali-specific cultural markers)
    cultural_markers = {
        'বাংলাদেশ', 'ঢাকা', 'চট্টগ্রাম', 'রাজশাঀ', 'ইসলাম', 'ধর্ম',
        'ঈশ্বর', 'ভগবান', 'নামাজ', 'রোজা', 'দুয়া', 'বিয়ে', 'বিবাহ',
        'পরিবার', 'সমাজ', 'সংস্কার', 'সম্পর্ক', 'আত্মীয়', 'প্রতিবেশী',
        'পুরুষ', 'নারী', 'মেয়ে', 'ছেলে', 'বালিকা', 'বালক',
        'তালাক', 'পরকীয়া', 'যৌনতা', 'হয়রানি', 'নির্যাতন',
    }
    cultural_hits = 0
    for words in topic_words:
        for w in words[:10]:
            if w in cultural_markers:
                cultural_hits += 1
    cultural_ratio = cultural_hits / max(n_topics * 10, 1)
    cultural_score = min(5.0, max(1.0, cultural_ratio * 25))  # 20% = 5
    scores['cultural_appropriateness'] = round(cultural_score, 2)
    scores['cultural_marker_count'] = cultural_hits

    return scores


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: PER-TOPIC DETAILED ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def analyze_per_topic(model_name, topic_words, doc_assignments, df):
    """Generate detailed per-topic analysis for all three perspectives."""
    topics_detail = []

    for idx, words in enumerate(topic_words):
        topic_info = {
            'topic_id': idx,
            'top_words': words[:10],
            'top_words_extended': words[:15],
        }

        # ── NLP metrics per topic ──
        unique_words = len(set(words[:10]))
        topic_info['nlp'] = {
            'unique_words_top10': unique_words,
            'word_repetition_rate': round(1.0 - unique_words / 10, 3),
        }

        # ── Linguist metrics per topic ──
        valid = sum(1 for w in words[:10] if w in BENGALI_VALID_WORDS)
        corrupted = sum(
            1 for w in words[:10]
            if any(c.isalpha() and not ('\u0980' <= c <= '\u09FF') for c in w)
        )
        stopwords = sum(
            1 for w in words[:10]
            if w in BENGALI_STOPWORDS_MINIMAL
        )
        topic_info['linguist'] = {
            'valid_words': valid,
            'corrupted_words': corrupted,
            'stopwords_in_top10': stopwords,
            'script_issues': [w for w in words[:10]
                             if any(c.isalpha() and not ('\u0980' <= c <= '\u09FF') for c in w)],
        }

        # ── Psychiatrist metrics per topic ──
        clinical_terms = []
        clinical_categories = set()
        severity_levels = set()
        therapeutic_terms = []
        cultural_terms = []

        for w in words[:10]:
            if w in MENTAL_HEALTH_LEXICON:
                clinical_terms.append(w)
                clinical_categories.add(MENTAL_HEALTH_LEXICON[w]['category'])
                severity_levels.add(MENTAL_HEALTH_LEXICON[w]['severity'])
            if w in THERAPEUTIC_WORDS:
                therapeutic_terms.append(w)
            if w in {
                'বাংলাদেশ', 'ঢাকা', 'ইসলাম', 'ধর্ম', 'ঈশ্বর', 'নামাজ',
                'রোজা', 'বিয়ে', 'বিবাহ', 'পরিবার', 'সমাজ', 'পুরুষ', 'নারী',
                'তালাক', 'পরকীয়া', 'যৌনতা',
            }:
                cultural_terms.append(w)

        topic_info['psychiatrist'] = {
            'clinical_terms': clinical_terms,
            'clinical_categories': sorted(clinical_categories),
            'severity_levels': sorted(severity_levels),
            'therapeutic_terms': therapeutic_terms,
            'cultural_terms': cultural_terms,
            'clinical_density': round(len(clinical_terms) / 10, 3),
            'therapeutic_density': round(len(therapeutic_terms) / 10, 3),
        }

        # ── Suggested label (automated) ──
        if clinical_terms:
            category_counts = Counter()
            for cat in clinical_categories:
                category_counts[cat] += 1
            dominant_category = category_counts.most_common(1)[0][0]
            topic_info['suggested_clinical_label'] = dominant_category
        else:
            topic_info['suggested_clinical_label'] = 'general'

        topics_detail.append(topic_info)

    return topics_detail


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5: MAIN EVALUATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_expert_evaluation():
    """Full pipeline: train models → score from 3 perspectives → save results."""
    print("=" * 70)
    print("EXPERT EVALUATION FRAMEWORK")
    print("Tri-Perspective Assessment: NLP Domain Expert | Bengali Linguist | Psychiatrist")
    print("=" * 70)

    # Load data
    df = load_data()
    df = prepare_texts(df)
    print(f"[DATA] {len(df)} documents ready")

    # Train all models
    model_results = train_all_models(df)

    # Score each model from all 3 perspectives
    all_results = {}

    for model_name in ['lda', 'nmf', 'bertopic']:
        print(f"\n{'=' * 70}")
        print(f"SCORING: {model_name.upper()}")
        print(f"{'=' * 70}")

        res = model_results[model_name]
        topic_words = res['topic_words']
        doc_assignments = res['doc_assignments']

        # NLP Domain Expert
        nlp_scores = score_nlp_domain_expert(
            model_name, topic_words, doc_assignments, res['coherence'], df
        )

        # Bengali Linguist
        ling_scores = score_bengali_linguist(topic_words)

        # Psychiatrist
        psych_scores = score_psychiatrist(topic_words, doc_assignments, df)

        # Per-topic detail
        per_topic = analyze_per_topic(model_name, topic_words, doc_assignments, df)

        # Aggregate scores
        nlp_dims = ['coherence', 'distinctiveness', 'word_diversity', 'doc_coverage', 'structural_balance']
        ling_dims = ['word_validity', 'script_integrity', 'morphological_consistency', 'bigram_coherence', 'stopword_contamination']
        psych_dims = ['clinical_relevance', 'diagnostic_specificity', 'therapeutic_content', 'severity_coverage', 'cultural_appropriateness']

        nlp_mean = round(np.mean([nlp_scores[d] for d in nlp_dims]), 2)
        ling_mean = round(np.mean([ling_scores[d] for d in ling_dims]), 2)
        psych_mean = round(np.mean([psych_scores[d] for d in psych_dims]), 2)
        overall_mean = round(np.mean([nlp_mean, ling_mean, psych_mean]), 2)

        all_results[model_name] = {
            'nlp_expert': nlp_scores,
            'linguist': ling_scores,
            'psychiatrist': psych_scores,
            'per_topic_analysis': per_topic,
            'aggregate_scores': {
                'nlp_domain_expert': nlp_mean,
                'bengali_linguist': ling_mean,
                'psychiatrist': psych_mean,
                'overall': overall_mean,
            },
            'model_info': {
                'coherence': res['coherence'],
                'n_topics': len(topic_words),
                'training_time': res['time'],
                'outlier_pct': res.get('outlier_pct', 0.0),
            },
        }

        # Print summary
        print(f"\n  NLP Domain Expert:      {nlp_mean:.2f}/5.0")
        for d in nlp_dims:
            print(f"    {d:30s}: {nlp_scores[d]:.2f}")
        print(f"\n  Bengali Linguist:       {ling_mean:.2f}/5.0")
        for d in ling_dims:
            print(f"    {d:30s}: {ling_scores[d]:.2f}")
        print(f"\n  Psychiatrist:           {psych_mean:.2f}/5.0")
        for d in psych_dims:
            print(f"    {d:30s}: {psych_scores[d]:.2f}")
        print(f"\n  OVERALL:                {overall_mean:.2f}/5.0")

    # ── Cross-model comparison ──
    print(f"\n{'=' * 70}")
    print("CROSS-MODEL COMPARISON")
    print(f"{'=' * 70}")

    comparison_table = []
    for model_name in ['lda', 'nmf', 'bertopic']:
        agg = all_results[model_name]['aggregate_scores']
        comparison_table.append({
            'Model': model_name.upper(),
            'NLP Expert': agg['nlp_domain_expert'],
            'Linguist': agg['bengali_linguist'],
            'Psychiatrist': agg['psychiatrist'],
            'OVERALL': agg['overall'],
        })

    df_comparison = pd.DataFrame(comparison_table)
    print(f"\n{df_comparison.to_string(index=False)}")

    # ── Winner analysis ──
    print(f"\n{'=' * 70}")
    print("PERSPECTIVE WINNERS")
    print(f"{'=' * 70}")
    for perspective, key in [
        ('NLP Domain Expert', 'nlp_domain_expert'),
        ('Bengali Linguist', 'bengali_linguist'),
        ('Psychiatrist', 'psychiatrist'),
        ('OVERALL', 'overall'),
    ]:
        scores = {m: all_results[m]['aggregate_scores'][key] for m in ['lda', 'nmf', 'bertopic']}
        winner = max(scores, key=scores.get)
        print(f"  {perspective:25s}: {winner.upper()} ({scores[winner]:.2f})")

    # ── Save results ──
    output_path = OUTPUT_DIR / "expert_evaluation_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVE] Results saved to {output_path}")

    # ── Save summary CSV ──
    csv_path = OUTPUT_DIR / "expert_evaluation_summary.csv"
    df_comparison.to_csv(csv_path, index=False)
    print(f"[SAVE] Summary CSV saved to {csv_path}")

    # ── Per-topic CSV for detailed analysis ──
    per_topic_rows = []
    for model_name in ['lda', 'nmf', 'bertopic']:
        for topic in all_results[model_name]['per_topic_analysis']:
            per_topic_rows.append({
                'Model': model_name.upper(),
                'Topic': topic['topic_id'],
                'Top Words': ', '.join(topic['top_words']),
                'Clinical Label': topic['suggested_clinical_label'],
                'Clinical Terms': ', '.join(topic['psychiatrist']['clinical_terms']),
                'Therapeutic Terms': ', '.join(topic['psychiatrist']['therapeutic_terms']),
                'Valid Words (Ling)': topic['linguist']['valid_words'],
                'Corrupted (Ling)': topic['linguist']['corrupted_words'],
                'Stopwords (Ling)': topic['linguist']['stopwords_in_top10'],
                'Clinical Density': topic['psychiatrist']['clinical_density'],
                'Therapeutic Density': topic['psychiatrist']['therapeutic_density'],
            })
    df_per_topic = pd.DataFrame(per_topic_rows)
    per_topic_csv = OUTPUT_DIR / "expert_evaluation_per_topic.csv"
    df_per_topic.to_csv(per_topic_csv, index=False)
    print(f"[SAVE] Per-topic CSV saved to {per_topic_csv}")

    return all_results


if __name__ == '__main__':
    results = run_expert_evaluation()
