"""Stage 0: Data loading and preparation."""
import json
import re
import pandas as pd
from config import DATA_PATH, BENGALI_STOPWORDS_MINIMAL, minimal_clean, tokenize_regex


def load_data():
    """Load and prepare the Moner Janala corpus."""
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    df = pd.DataFrame(data).drop_duplicates(subset=['problem'], keep='first')

    bengali_to_english = {
        '০': '0', '১': '1', '২': '2', '৩': '3', '৪': '4',
        '৫': '5', '৬': '6', '৭': '7', '৮': '8', '৯': '9',
    }

    def extract_year(d):
        if not d:
            return None
        for b, e in bengali_to_english.items():
            d = d.replace(b, e)
        m = re.search(r'(\d{4})', d)
        return int(m.group(1)) if m else None

    df['year'] = df['date'].apply(extract_year)
    df['combined'] = df['problem'].fillna('') + ' ' + df['answer'].fillna('')

    print(f"[DATA] Loaded {len(df)} unique articles")
    print(f"[DATA] Year range: {df['year'].min()} -- {df['year'].max()}")
    print(f"[DATA] Avg combined length: {df['combined'].str.len().mean():.0f} chars")

    return df


def prepare_texts(df):
    """Standard preprocessing for model comparison."""
    def clean_and_tokenize(text):
        if not isinstance(text, str):
            return []
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[0-9]+', '', text)
        text = re.sub(r'[^\u0980-\u09FF\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        tokens = re.findall(r'[\u0980-\u09FF]{2,}', text)
        return [t for t in tokens if len(t) > 1 and t not in BENGALI_STOPWORDS_MINIMAL]

    df['tokens'] = df['combined'].apply(clean_and_tokenize)
    df['text_clean'] = df['combined'].apply(minimal_clean)
    df['text_joined'] = df['tokens'].apply(lambda x: ' '.join(x))
    return df
