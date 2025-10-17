import json
import os
from itertools import islice
import pandas as pd
from tqdm import tqdm
# from explanation_scorer import ExplanationScorer
from params import HyperParams

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def batch_iterable(iterable, batch_size):
    """Yield successive batches from an iterable."""
    it = iter(iterable)
    while True:
        batch = list(islice(it, batch_size))
        if not batch:
            break
        yield batch

def score_all_entries(json_path, image_dir, scorer, batch_size=32):
    """
    Load JSON entries from a single file, score them in batches, and return a list of results.
    
    Args:
      json_path: path to one JSON file containing entries
      image_dir: directory where <image_id>.jpg files are stored
      scorer: an ExplanationScorer instance
      batch_size: number of examples to process per batch
    """
    data = load_json(json_path)
    results = []
    for batch in tqdm(batch_iterable(data, batch_size), 
                      total=len(data)//batch_size + 1,
                      desc=f"Scoring {os.path.basename(json_path)}"):
        for item in batch:
            scores = scorer.score_example(item)
            results.append({
                "model": item["model"],
                "image_id": item["image_id"],
                **scores
            })
    return results

def score_all_jsons_in_dir(json_dir, image_dir, batch_size=32):
    """
    Read all .json files in json_dir, score each, and return a combined DataFrame.
    
    Args:
      json_dir: directory containing multiple .json files
      image_dir: directory where images are stored
      batch_size: batch size for scoring
    """
    scorer = ExplanationScorer(image_dir=image_dir)
    all_results = []

    json_files = [fn for fn in os.listdir(json_dir) if fn.endswith('.json')]
    for fname in json_files:
        path = os.path.join(json_dir, fname)
        file_results = score_all_entries(path, image_dir, scorer, batch_size=batch_size)
        # optionally tag which file
        for r in file_results:
            r["source_file"] = fname
        all_results.extend(file_results)
    
    
    df = pd.DataFrame(all_results)
    return df

from utils import generate_all_models_violin_grid
if __name__ == "__main__":
    
    hp = HyperParams()

    BATCH_SIZE = 16
        
    # Score everything and aggregate
    # df = score_all_jsons_in_dir(hp.exp_dir, hp.muse_image_dir, batch_size=BATCH_SIZE)

    raw_path = f"{hp.exp_dir}/all_explanation_scores_raw.csv"
    # df.to_csv(raw_path, index=False)
    # print(f"Saved raw scores to {raw_path}")

    # added for mean and variance calculation
    df = pd.read_csv(raw_path)
    df["Δ-CLIPScore"] = pd.to_numeric(df["Δ-CLIPScore"], errors="coerce")

    # === Compute mean & variance for Δ-CLIPScore per model ===
    clip_stats = (
        df.groupby("model")["Δ-CLIPScore"]
        .agg(["mean", "var"])
        .rename(columns={"mean": "Δ-CLIPScore_mean", "var": "Δ-CLIPScore_variance"})
        .round(6)
    )

    clip_stats_path = f"{hp.exp_dir}/clip_socre.csv"
    clip_stats.to_csv(clip_stats_path)
    print(f"Saved per-model Δ-CLIPScore mean/variance to {clip_stats_path}")
    # === END ===

    # mean and variance calculation ends here

    # metric_cols = ["BLEU-4","ROUGE-L","METEOR","BERTScore-F1","Δ-CLIPScore","VQAScore"]
    # for c in metric_cols:
    #     df[c] = pd.to_numeric(df[c], errors="coerce")

    # summary = df.groupby("model")[metric_cols].mean().round(3)

    # summary_path = f"{hp.exp_dir}/model_summary.csv"
    # summary.to_csv(summary_path)
    # print(f"Saved per-model summary to {summary_path}")



    """
    try:
        print("Attempting to download NLTK 'wordnet' corpus...")
        # The command to download the specific 'wordnet' package
        nltk.download('wordnet')
        print("\nDownload process initiated. Check output above for status.")
        print("If successful, 'wordnet' should now be available.")

        # Optional: Verify download (optional, but good practice)
        try:
            nltk.data.find('corpora/wordnet.zip')
            print("\nVerification successful: 'wordnet' corpus found by NLTK.")
        except nltk.downloader.DownloadError:
            print("\nVerification failed: NLTK still cannot find 'wordnet'.")
            print("Check download output for errors or try manual download.")

    except Exception as e:
        print(f"\nAn error occurred during the download attempt: {e}")
        print("Possible issues include internet connection problems, firewalls,")
        print("or problems connecting to the NLTK data server.")
        print("Consider trying the manual download method if this persists.")
    """
