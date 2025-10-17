import os
import sys
import logging
import random
import pandas as pd
import math
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
from torch.utils.data import DataLoader, random_split
from sarcnet_dataset import SarcNetDataset
from mmsd_dataset import MMSD2Dataset
from muse_data import MuseDataset
import json
from sklearn.metrics import accuracy_score, fbeta_score, precision_score, recall_score


def generate_test_prompt(text)->str:
    task_def = 'Sarcasm can arise when the Text means something different than the Image. '
    instruction = "Given the text-image pair, please determine whether or not it contains sarcasm. Assign a label from ['No','Yes']. If it does contain sarcasm, provide a non sarcastic caption for the image."
    #prompt = "
    output_format = "Return Label ['No','Yes']"
    prompt = f"{task_def}\n{instruction}\nText: {text}\n{output_format}"
    return prompt

def get_dataset(hp, name= "mmsd2"):
    if name.lower() == "sarcnet": return SarcNetDataset(params=hp)
    elif name.lower() == "muse": return MuseDataset(params=hp)
    else: return MMSD2Dataset(params=hp)


def get_all_dataset(hp):
    mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
    muse_dataset = get_dataset(hp=hp, name="muse")
    sarcnet_dataset = get_dataset(hp=hp, name="sarcnet")
    return mmsd_dataset, muse_dataset, sarcnet_dataset

def build_example_prompts(hp, model_params, num_samples=3):
    example_prompts = []
    example_images = []

    if num_samples == 0: return example_prompts, example_images

    # Retrieve the dataset using your existing helper function.
    mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
    muse_dataset = get_dataset(hp=hp, name="muse")
    
    # Define prompt parts from model_params (or set defaults)
    task_def = model_params.task_def
    instruction = model_params.instruction
    
    # Check if dataset has negative indices.
    if hasattr(mmsd_dataset, "neg_idx") and mmsd_dataset.neg_idx:
        for _ in range(num_samples):
            index = random.choice(mmsd_dataset.neg_idx)
            sample = mmsd_dataset[index]
            text = sample["text"]
            image = sample["image_data"]
            label = sample["label"]
            # Ensure label is 0
            assert int(label) == 0, "Expected a non-sarcastic example (label 0)"
            example_images.append(image)
            example_prompts.append(
                f" {task_def}{instruction}Text: \"{text}\". Question: Does the text-image pair contain sarcasm? Label: No, The provided text is the non-sarcastic version"
            )
    else:
        # If negative samples are not available (e.g., in "muse"), simply skip.
        print("No negative samples available for this dataset; skipping negative examples.")

    # Process positive examples (sarcastic examples or the only class in 'muse')
    for _ in range(num_samples):
        index = random.randint(0, len(muse_dataset) -1)
        sample = muse_dataset[index]
        text = sample["text"]
        image = sample["image_data"]
        label = sample["label"]
        # For positive examples, we check if there's an 'explanation' field.
        explanation = sample.get("explanation", "")
        assert int(label) == 1, "Expected a sarcastic example (label 1)"
        example_images.append(image)
        example_prompts.append(
            f"{task_def}{instruction}Text: \"{text}\". Question: Does the text-image pair contain sarcasm? Label: Yes, Annotated explanation, the ground truth explanation for the sarcasm in a post: \"{explanation}\";"
        )
    
    return example_prompts, example_images


def get_dataloaders(dataset, batch_size = 32, val_size = 0.2, shuffle = True)->tuple:
    total_samples: int = len(dataset)
    val_size: int = int(total_samples * val_size)
    train_size: int = total_samples - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    try:
        train_loader: DataLoader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=dataset.collate_func)
        val_loader: DataLoader = DataLoader(val_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=dataset.collate_func)
        return train_loader, val_loader
    except Exception as e:
        raise RuntimeError(f"Error creating DataLoaders: {e}")
    

def get_example_size(infer_type):
    if infer_type == "few": return 3
    elif infer_type == "one": return 1
    else: return 0


def setup_logger(log_dir='logs', log_filename='logs.txt'):
    """
    Sets up a logger that writes messages to a file in the specified directory.
    Log format:
      datetime | label: <predicted> | GT: <ground truth> | GText: <generated text> | PID: <image id> |
    """
    # Create the log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, log_filename)
    
    # Create a custom logger
    logger = logging.getLogger('SarcasmBenchmark')
    logger.setLevel(logging.INFO)
    
    # Create a file handler that writes to the log file
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    # Define the log format
    formatter = logging.Formatter(
        '%(asctime)s |Model: %(model)s |Type: %(infer_type)s |ID:%(id)s label: %(pred)s | GT: %(gt)s | GText: %(gtext)s ', 
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    
    # If the logger doesn't already have handlers, add the file handler
    if not logger.hasHandlers():
        logger.addHandler(fh)
    
    return logger




class DefaultAdapter(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        # ensure that extra always contains our default keys
        extra = kwargs.get("extra", {})
        defaults = {
            "model":   getattr(self, "model",   "N/A"),
            "infer_type": getattr(self, "infer_type", "N/A"),
            "id":      "N/A",
            "pred":    "N/A",
            "gt":      "N/A",
            "gtext":   "N/A",
        }
        # merge but no overwrite
        for k,v in defaults.items():
            extra.setdefault(k, v)
        kwargs["extra"] = extra
        return msg, kwargs


# generic logger
def setup_generic_logger(log_dir='logs', log_filename='logs.txt'):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, log_filename)

    base = logging.getLogger('SarcasmBenchmark')
    base.setLevel(logging.INFO)
    if base.hasHandlers():
        base.handlers.clear()

    # File handler with all the fields in the fmt
    fh = logging.FileHandler(log_file, mode='a')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s |Model: %(model)s |Type: %(infer_type)s |'
        'ID:%(id)s |PredLabel: %(pred)s |GT: %(gt)s |Gtext: %(gtext)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    base.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    base.addHandler(ch)

    # Wrap in our adapter, you can pass model/infer_type here if you want
    adapter = DefaultAdapter(base, {"model": "N/A", "infer_type": "N/A"})
    return adapter



def write_metrics_to_json(true_labels, predicted_labels, total_samples, 
                          correct_predictions, hp, dataset_name, file_name, 
                          infer_type="few_shots", results_data=[], computed_samples=3000):
    
    if not isinstance(results_data, list):
        print(f"Warning: results_data is not a list for {dataset_name} ({infer_type}). Cannot write detailed logs.")
        results_data = []

    if not true_labels or not predicted_labels or len(true_labels) != len(predicted_labels):
        print(f"Warning: Invalid or mismatched labels received for {dataset_name} ({infer_type}). Skipping metric calculation and file writing.")
        return 
    
    log_dir = hp.logs_dir
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError as e:
        print(f"Error creating log directory {log_dir}: {e}. Cannot write files.")
        return 

    if total_samples is None:
        total_samples = len(true_labels)
    if correct_predictions is None:
         correct_predictions = sum(1 for gt, pred in zip(true_labels, predicted_labels) if gt == pred)

    
    accuracy, precision, recall, f2_metrics = 0.0, 0.0, 0.0, 0.0 
    try:
        if total_samples > 0:
             accuracy = accuracy_score(true_labels, predicted_labels)
             precision = precision_score(true_labels, predicted_labels, zero_division=0)
             recall = recall_score(true_labels, predicted_labels, zero_division=0)
             f2_metrics = fbeta_score(true_labels, predicted_labels, beta=2, zero_division=0)
        else:
             print(f"Warning: No samples to calculate metrics for {dataset_name} ({infer_type}). Metrics will be zero.")

    except Exception as e:
        print(f"Error calculating sklearn metrics for {dataset_name} ({infer_type}): {e}")
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0

    current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metrics_data = {
        "datetime": current_datetime,
        "dataset_name": dataset_name,
        "inference_type": infer_type,
        "accuracy": round(accuracy, 4),
        "f2_score": round(f2_metrics, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "predicted_samples": total_samples,
        "correct_predictions": correct_predictions,
        "total_samples": computed_samples
    }

    json_filepath = os.path.join(log_dir, file_name)
    try:
        data = []
        if os.path.exists(json_filepath):
            try:
                 with open(json_filepath, "r", encoding='utf-8') as file:
                     content = file.read()
                     if content.strip(): 
                         data = json.loads(content)
                         if not isinstance(data, list):
                             print(f"Warning: Existing JSON file {json_filepath} does not contain a list. Overwriting.")
                             data = []
                     # else: File is empty, data remains []
            except json.JSONDecodeError:
                 print(f"Warning: Could not decode existing JSON file {json_filepath}. Starting new list.")
                 data = []
            except Exception as read_e:
                 print(f"Error reading JSON file {json_filepath}: {read_e}. Starting new list.")
                 data = []
        # else: File doesn't exist, data remains []

        data.append(metrics_data)
        
        with open(json_filepath, "w", encoding='utf-8') as file:
            json.dump(data, file, indent=4)
        print(f"Metrics updated in {json_filepath}")

    except Exception as e:
        print(f"Error writing metrics to JSON file {json_filepath}: {e}")


    # Write Detailed Logs to .log File 
    log_filename = os.path.splitext(file_name)[0] + '.log'
    log_filepath = os.path.join(log_dir, log_filename)

    try:
        with open(log_filepath, "a", encoding='utf-8') as log_file:
            # Write a header for this specific run's logs for clarity
            log_file.write(f"\n===== Log Append Start: {current_datetime} | Dataset: {dataset_name} | Type: {infer_type} =====\n")
            
            log_file.write(f"Summary Metrics: {json.dumps(metrics_data)}\n")
            log_file.write("-" * 80 + "\n") 

            if results_data: 
                for entry in results_data:
                    try:
                         log_file.write(json.dumps(entry) + "\n")
                    except Exception as dump_e:
                         print(f"Error converting log entry to JSON: {dump_e}. Entry: {entry}")
                         log_file.write(f"Error dumping entry: {str(entry)}\n")
            else:
                log_file.write("No detailed results data provided for this run.\n")

            log_file.write(f"===== Log Append End: {current_datetime} | Dataset: {dataset_name} | Type: {infer_type} =====\n")
        print(f"Detailed logs written/appended to {log_filepath}")

    except Exception as e:
        print(f"Error writing detailed logs to file {log_filepath}: {e}")



def save_json(hp, explanation_results, file_name):
    try:
        # Ensure the log directory exists
        os.makedirs(hp.exp_dir, exist_ok=True)

        output_filepath = os.path.join(hp.exp_dir, file_name)

        data = []
        if os.path.exists(output_filepath):
            try:
                 with open(output_filepath, "r", encoding='utf-8') as file:
                     content = file.read()
                     if content.strip(): 
                         data = json.loads(content)
                         if not isinstance(data, list):
                             print(f"Warning: Existing JSON file {output_filepath} does not contain a list. Overwriting.")
                             data = []
                     # else: File is empty, data remains []
            except json.JSONDecodeError:
                 print(f"Warning: Could not decode existing JSON file {output_filepath}. Starting new list.")
                 data = []
            except Exception as read_e:
                 print(f"Error reading JSON file {output_filepath}: {read_e}. Starting new list.")
                 data = []
        # else: File doesn't exist, data remains []

        data.extend(explanation_results)


        # Write the list of dictionaries to the JSON file
        with open(output_filepath, "w", encoding="utf-8") as f:
            # Use indent=4 for pretty printing, ensure_ascii=False for wider character support
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"Successfully saved explanations to {output_filepath}")
    except TypeError as e:
            # Error might occur if data in results list isn't JSON serializable
            print(f"Failed to serialize results to JSON: {e}. Check data types in results.")
    except OSError as e:
            print(f"Failed to write JSON file to {output_filepath}: {e}")
    except Exception as e:
            # Catch any other unexpected errors during saving
            print(f"An unexpected error occurred while saving explanations: {e}",)


def generate_all_models_violin_grid(
    csv_path: str,
    output_dir: str,
    output_fname: str = "all_models_violin_grid.png",
    metrics: list = None,
    ncols: int = 3,
    figsize_per_subplot: tuple = (6, 4),
    dpi: int = 500
):
    if metrics is None:
        metrics = ['BLEU-4', 'ROUGE-L', 'METEOR', 'BERTScore-F1', 'Δ-CLIPScore', 'VQAScore']

    
    df = pd.read_csv(csv_path)
    plot_df = df.melt(
        id_vars=['model'],
        value_vars=metrics,
        var_name='Metric',
        value_name='Score'
    )

    # Determine grid size
    models = sorted(plot_df['model'].unique())
    n_models = len(models)
    nrows = math.ceil(n_models / ncols)

    # Prepare figure
    total_width = figsize_per_subplot[0] * ncols
    total_height = figsize_per_subplot[1] * nrows
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(total_width, total_height),
        squeeze=False
    )
    sns.set_style("whitegrid")

    # Plot each model
    for idx, model_name in enumerate(models):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row][col]

        sub_df = plot_df[plot_df['model'] == model_name]
        sns.violinplot(
            x='Metric',
            y='Score',
            data=sub_df,
            inner='quartile',
            cut=0,
            ax=ax,
            palette="Set2"
        )
        ax.set_title(f"{model_name} Evaluation Metrics", fontsize=12, weight='bold')
        ax.set_xlabel("")  
        ax.set_ylabel("Score", fontsize=10)
        ax.tick_params(axis='x', rotation=45, labelsize=9)

    # Turn off any empty subplots
    for empty_idx in range(n_models, nrows * ncols):
        r = empty_idx // ncols
        c = empty_idx % ncols
        axes[r][c].axis('off')

    plt.tight_layout()
    # 6. Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, output_fname)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved combined violin grid {out_path}")



if __name__ == "__main__":
    from params import HyperParams
#     mp = ModelParams()
    hp = HyperParams()
    generate_all_models_violin_grid(os.path.join(hp.exp_dir, "all_explanation_scores_raw.csv"), hp.exp_dir)
#     #Test the function with a dataset having both classes (e.g., mmsd2 or sarcnet)
#     print("Testing dataset with both classes (e.g., mmsd2):")
#     prompts, images = build_example_prompts(hp, mp, num_samples=2)
#     for p in prompts:
#         print(p)
    # print(f"Number of images returned: {len(images)}\n")