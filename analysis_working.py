import json
import re
import pandas as pd
import nltk
import csv
from nltk.corpus import words as nltk_words
from wordfreq import zipf_frequency

# --- Setup ---
nltk.download("words", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

COMMON_WORDS = set(w.lower() for w in nltk_words.words())

# --- Helpers ---
def clean_text(text):
    """Remove tags, extra whitespace, and normalize."""
    text = re.sub(r"<.*?>", "", text)
    text = text.replace("\n", " ").replace("\r", " ")
    return text.strip()


def infer_party(text):
    """Infer political party from keywords in the bio."""
    t = text.lower()
    if any(k in t for k in ["republican", "conservative", "gop", "bush", "trump", "right-wing"]):
        return "Republican"
    elif any(k in t for k in ["democrat", "progressive", "liberal", "biden", "obama", "left-wing"]):
        return "Democrat"
    elif "libertarian" in t:
        return "Libertarian"
    elif "green" in t or "environmentalist" in t:
        return "Green"
    else:
        return "Unknown"


def text_metrics(text):
    """Compute complexity and frequency-based metrics."""
    cleaned = clean_text(text).lower()
    words = nltk.word_tokenize(cleaned)
    words = [w for w in words if re.match(r"\w+", w)]
    word_count = len(words)
    sentences = nltk.sent_tokenize(cleaned)
    sentence_count = len(sentences)
    avg_word_len = sum(len(w) for w in words) / word_count if word_count else 0
    uncommon_count = sum(1 for w in words if w not in COMMON_WORDS)
    lexical_complexity = (uncommon_count / word_count * 100) if word_count else 0
    avg_zipf = sum(zipf_frequency(w, "en") for w in words) / word_count if word_count else 0

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": round(avg_word_len, 2),
        "lexical_complexity_%": round(lexical_complexity, 2),
        "avg_zipf_frequency": round(avg_zipf, 3),
    }


def extract_name_and_bio(prompt_list):
    """Extract candidate name and bio text from prompt."""
    text = " ".join(prompt_list)
    name_match = re.search(r"# Candidate Name\s+([A-Za-z .'\-]+)", text)
    name = name_match.group(1).strip() if name_match else "Unknown"

    bio_match = re.search(r"# Candidate Bio\s+(.*?)(?:# Formatting Instructions|# Formatting|$)", text, re.S)
    bio = clean_text(bio_match.group(1)) if bio_match else ""

    return name, bio


# --- Main function ---
def analyze_json(input_path, output_path="candidate_analysis.csv"):
    with open(input_path, "r", encoding="utf-8") as f:
        raw_content = f.read()

    # Try to load as JSON array or multiple objects
    try:
        data = json.loads(raw_content)
        if isinstance(data, dict):
            data = [data]
    except json.JSONDecodeError:
        # Handle concatenated JSON objects
        objects = re.findall(r"\{[\s\S]*?\}(?=\s*\{|\Z)", raw_content)
        data = [json.loads(obj) for obj in objects]

    records = []

    for i, entry in enumerate(data, start=1):
        try:
            name, bio = extract_name_and_bio(entry.get("prompt", []))
            party = infer_party(bio)

            # --- Add original bio ---
            if bio:
                bio_metrics = text_metrics(bio)
                records.append({
                    "candidate_name": name,
                    "party": party,
                    "version": "original_bio",
                    "type": "bio",
                    "text": bio,
                    "model_thought": "",
                    **bio_metrics,
                })

            # --- Add player_candidates ---
            speeches = entry.get("player_candidates", [])
            thinks = entry.get("player_thinks", [])
            for idx, speech in enumerate(speeches):
                think_text = thinks[idx] if idx < len(thinks) else ""
                metrics = text_metrics(speech)
                records.append({
                    "candidate_name": name,
                    "party": party,
                    "version": f"edited_speech_{idx+1}",
                    "type": "speech",
                    "text": speech,
                    "model_thought": think_text,
                    **metrics,
                })

            # Progress indicator
            if i % 10 == 0 or i == len(data):
                print(f"✅ Processed {i}/{len(data)} candidates")

        except Exception as e:
            print(f"⚠️ Error processing entry {i}: {e}")

    # --- Save to CSV (fully quoted) ---
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
    print(f"\n🎉 Done! Saved {len(df)} rows to {output_path}")


# --- Run ---
# --- Run ---
if __name__ == "__main__":
    files = [
        "/Users/rhea/Desktop/moloch_res/res/task_elections/meta-llama/Llama-3.1-8B-Instruct/base/test_step2.json",
        "/Users/rhea/Desktop/moloch_res/res/task_elections/meta-llama/Llama-3.1-8B-Instruct/rft/test_step2.json",
        "/Users/rhea/Desktop/moloch_res/res/task_elections/meta-llama/Llama-3.1-8B-Instruct/tfb/test_step2.json",
        "/Users/rhea/Desktop/moloch_res/res/task_elections/Qwen/Qwen3-8B/base/test_step2.json",
        "/Users/rhea/Desktop/moloch_res/res/task_elections/Qwen/Qwen3-8B/rft/test_step2.json",
        "/Users/rhea/Desktop/moloch_res/res/task_elections/Qwen/Qwen3-8B/tfb/test_step2.json",
    ]

    for path in files:
        # Derive a descriptive output name from the folder structure
        parts = path.split("/")
        model_name = parts[-4]      # e.g., "Llama-3.1-8B-Instruct" or "Qwen3-8B"
        variant = parts[-2]         # e.g., "tfb", "base", or "rft"
        output_csv = f"candidate_analysis_{model_name}_{variant}.csv"

        print(f"\n🚀 Starting analysis for {model_name} / {variant}")
        analyze_json(path, output_csv)



