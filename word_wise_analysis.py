import json
import re
import nltk
from nltk.corpus import words as nltk_words
from wordfreq import zipf_frequency

# --- Setup ---

def set_up():
    nltk.download('words', quiet=True)
    nltk.download('punkt', quiet=True)
    COMMON_WORDS = set(w.lower() for w in nltk_words.words())

# --- Functions ---
def clean_text(text):
    """Remove unwanted symbols, markup, and lower-case the text."""
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"<.*?>", "", text)  # remove tags like <think>
    return text.strip().lower()


def text_metrics(text):
    """Compute length, sentence count, word length, and word complexity metrics."""
    text = clean_text(text)
    
    # --- Tokenization ---
    word_list = nltk.word_tokenize(text)
    word_list = [w for w in word_list if re.match(r"\w+", w)]
    word_count = len(word_list)

    # --- Sentence count ---
    sentences = nltk.sent_tokenize(text)
    sentence_count = len(sentences)

    # --- Average word length ---
    avg_word_len = sum(len(w) for w in word_list) / word_count if word_count else 0

    # --- Simple lexical complexity ---
    uncommon_count = sum(1 for w in word_list if w.lower() not in COMMON_WORDS)
    complexity_simp = (uncommon_count / word_count * 100) if word_count else 0

    # --- Numerical complexity using wordfreq ---
    # zipf_frequency gives a log-scale measure of commonness (higher = simpler)
    #og-scaled frequency of how often a word appears per billion words of text
    if word_count > 0:
        avg_zipf = sum(zipf_frequency(w, 'en') for w in word_list) / word_count
    else:
        avg_zipf = 0

    # --- Return as a tuple of (names, values) ---
    return (
        ("word_count", "sentence_count", "avg_word_length", "lexical_complexity_%", "avg_zipf_frequency"),
        (word_count, sentence_count, round(avg_word_len, 2),
         round(complexity_simp, 2), round(avg_zipf, 3))
    )


# --- Main block for testing ---
def main():
    set_up
    sample_text = (
        "This is an example sentence! "
        "It tests how complex the words are, including photosynthesis, "
        "antidisestablishmentarianism, and the word dog."
    )

    names, values = text_metrics(sample_text)

    print("=== Text Metrics ===")
    for name, value in zip(names, values):
        print(f"{name:25s}: {value}")

if __name__ == "__main__":
    main()
