import os
import base64
import logging
from tqdm import tqdm

from google import genai
from google.genai import types 

from utils import (
    get_dataset,
    get_example_size,
    setup_generic_logger,
    get_dataloaders,
    write_metrics_to_json
)
from params import HyperParams, ModelParams
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)  # for exponential backoff


hp = HyperParams()
mp = ModelParams()
logger = setup_generic_logger(log_dir=hp.logs_dir)
if not isinstance(logger, logging.Logger):
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)




client = genai.Client(api_key=os.getenv("GENAI_API_KEY", "your_api_key_here"))
model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash") 

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def completion_with_backoff(**kwargs):
    return client.models.generate_content(**kwargs)


def generate_detection_gemini(image_path: str, caption: str):
    try:
        with open(image_path, "rb") as f:
            img_bytes = f.read()

        # build multipart prompt: image first, then instruction+caption :contentReference[oaicite:2]{index=2}
        parts = [
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            mp.global_cot if mp.run_cot else (mp.global_expanded if mp.run_expanded else mp.global_instruction),
            f"Caption: \"{caption}\""
        ]

        resp = completion_with_backoff(model=model, contents=parts)

        out = resp.text.strip()
        
        lines = out.split("\n", 1)
        first, rest = lines[0], (lines[1] if len(lines) > 1 else "")
        if first.lower().startswith("yes"):
            return 1, rest, out
        elif first.lower().startswith("no"):
            return 0, rest, out
        else:
            logger.error(f"Unexpected format from Gemini: {out}")
            return -1, rest, out

    except Exception as e:
        logger.error(f"Error in generate_detection_gemini: {e}", exc_info=True)
        return -1, "", ""


def run_sarcasm_detection_gemini(dataset, infer_type: str):
    dl, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
    prog = tqdm(dl, desc=f"Gemini Infer ({infer_type}) on {dataset.__class__.__name__}")

    total, correct = 0, 0
    true_labels, pred_labels = [], []
    logs = []

    for idx, batch in enumerate(prog):

        text = batch[0][0]
        img_id = batch[3][0]
        label = int(batch[2][0])
        img_path = batch[4][0]


        try:
            pred, expl, raw = generate_detection_gemini(img_path, text)
            logger.info(f"# [{idx}]  Result for image {img_id} with caption '{text}': {pred}", extra={"model": model})
            
            if pred == -1:
                continue

            true_labels.append(label)
            pred_labels.append(pred)
            if pred == label:
                correct += 1
            total += 1

            logs.append({
                "model": "Gemini",
                "infer_type": infer_type,
                "id": img_id,
                "image_path": img_path,
                "pred_class": "Yes" if pred == 1 else "No",
                "pred_label": pred,
                "gt_label": label,
                "explanation": expl,
                "text": text,
                "raw_output": raw
            })

            prog.set_postfix(acc=f"{correct/total:.3f}")
            if idx >= hp.items_to_process:
                break
        except Exception as e:
            logger.warning(f"Error processing image {img_id}: {e}", extra={"model": model})
            continue
    
    logger.info(f"Processed {total} samples with {correct} correct predictions.", extra={"model": model})
    logger.info(f"Writieng metrics to JSON file...", extra={"model": model})

    if total:
        acc = correct/total
        logger.info(f"Processed {total} | Accuracy: {acc:.4f}", extra={"model": model})

        model_file_name = "gemini2_5_flash_metrics_cot.json" if mp.run_cot else ("gemini2_5_flash_expanded_metrices" if mp.run_expanded else"gemini2_5_flash_metrics.json")

        write_metrics_to_json(
            true_labels=true_labels,
            predicted_labels=pred_labels,
            hp=hp,
            dataset_name=dataset.__class__.__name__,
            file_name=model_file_name,
            infer_type=infer_type,
            results_data=logs,
            total_samples=total,
            correct_predictions=correct,
            computed_samples=hp.items_to_process
        )
    else:
        logger.warning("No samples processed; skipping metrics.")


if __name__ == "__main__":
    print("Starting Gemini-based Sarcasm Detection…")
    try:
        m1 = get_dataset(hp=hp, name="MMSD2")
        m2 = get_dataset(hp=hp, name="SarcNet")
        datasets = {"MMSD2": m1, "SarcNet": m2}
    except Exception as e:
        logger.error(f"Failed loading datasets: {e}", exc_info=True)
        exit(1)

    for t in hp.inference_type:
        for name, ds in datasets.items():
            if ds:
                run_sarcasm_detection_gemini(ds, infer_type=t)
                logger.info(f"Done {name} @ {t}")
