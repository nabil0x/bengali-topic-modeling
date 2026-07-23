"""Shared configuration and Bengali language resources."""
import re
from pathlib import Path

DATA_PATH = Path("/mnt/work/Research/MentalHealth/shared/data/prothomalo_moner_janala_qa_625.json")
OUTPUT_DIR = Path("/mnt/work/Research/MentalHealth/paper1_topic_modeling/output_v4")
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
N_SEEDS = 20

BENGALI_STOPWORDS_MINIMAL = {
    'এবং', 'ও', 'তবে', 'কিন্তু', 'যে', 'সে', 'তিনি', 'তার', 'আমার',
    'তোমার', 'আমি', 'তুমি', 'না', 'খুব', 'এক', 'মনে', 'হয়',
    'ছিল', 'করে', 'করেন', 'পারে', 'বলে', 'যায়', 'যদি', 'যখন',
    'কারণ', 'একটা', 'একটি', 'কিছু', 'সবাই', 'নিজে', 'আপনি', 'আপনার',
}

BENGALI_STOPWORDS_EXTENDED = BENGALI_STOPWORDS_MINIMAL | {
    'হচ্ছে', 'হয়েছে', 'করছে', 'বলছে', 'যাচ্ছে', 'আছে', 'ছিলো',
    'তাই', 'এটা', 'এটি', 'এর', 'পর', 'থেকে', 'সময়', 'একে', 'নিয়ে',
    'ভাবে', 'মতো', 'সঙ্গে', 'সাথে', 'পাশে', 'উপর', 'নিচে', 'ভেতরে',
    'বাইরে', 'দিয়ে', 'দিয়া', 'নিয়ে', 'হয়ে', 'গিয়ে',
    'যা', 'যার', 'যাকে', 'কি', 'কী', 'কোন', 'কোনো',
    'তা', 'তাও', 'যাওয়া', 'করা', 'হওয়া', 'বলা',
    'করতে', 'করত', 'করব', 'করবে', 'পারি', 'পারব', 'পারেন',
    'যাব', 'থাকে', 'থাকি', 'থাকব', 'আছি', 'ছিলাম',
}

BENGALI_SUFFIXES = [
    'গুলো', 'গুলি', 'দের', 'দেরো', 'ের', 'েই', 'ে',
    'টি', 'টা', 'টে', 'য়', 'ই', 'র', 'রা', 'ী', 'া', 'ি', 'ু', 'ূ',
    'ন', 'নো', 'বার', 'যোগ্য', 'মূলক', 'সংক্রান্ত', 'পূর্ব', 'পর', 'তে', 'ত',
]


def bengali_stem(word):
    """Simple rule-based Bengali stemmer (suffix stripping)."""
    if len(word) <= 3:
        return word
    for suffix in sorted(BENGALI_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def minimal_clean(text):
    """Remove URLs, HTML, numbers -- keep Bengali + whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[0-9]+', '', text)
    text = re.sub(r'[^\u0980-\u09FF\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize_regex(text):
    """Regex tokenization: Bengali Unicode sequences >= 2 chars."""
    return re.findall(r'[\u0980-\u09FF]{2,}', text)


def tokenize_whitespace(text):
    """Whitespace tokenization."""
    return text.split()


def remove_stopwords(tokens, stopwords):
    """Remove stopwords from token list."""
    return [t for t in tokens if t not in stopwords and len(t) > 1]
