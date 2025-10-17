from utils import (
    get_dataset,  
    get_example_size, 
    setup_generic_logger,
    get_dataloaders, 
    write_metrics_to_json
)
from params import HyperParams, ModelParams
import logging
from tqdm import tqdm
import base64
from openai import OpenAI
import os 

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)  # for exponential backoff



key = os.getenv("OPENAI_API_KEY", "your_api_key_here")
model = os.getenv("OPENAI_MODEL", "gpt-4o")


client = OpenAI(api_key=key)

hp = HyperParams()
mp = ModelParams()

logger = setup_generic_logger(log_dir=hp.logs_dir)
if not isinstance(logger, logging.Logger):
     print("Warning: setup_generic_logger did not return Logger. Using basic.")
     logging.basicConfig(level=logging.INFO)
     logger = logging.getLogger(__name__)



@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def completion_with_backoff(**kwargs):
    return client.responses.create(**kwargs)


def generate_detection(image_path:str, caption:str):
    try:
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        
        response = completion_with_backoff(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text",  "text": mp.global_cot if mp.run_cot else mp.global_instruction},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image_data}"},
                        {"type": "input_text",  "text": f"Caption: \"{caption}\""},
                    ],
                }
            ],

        )
        
        answer = response.output_text
        explanation = answer.split("\n", 1)[1] if "\n" in answer else ""
        if answer.startswith("Yes"):
            return 1, explanation, answer
        elif answer.startswith("No"):
            return 0, explanation, answer
        else:
            logger.error(f"Unexpected response format: {answer}", extra={"model": model})
            return -1,explanation, answer
    except Exception as e:
        logger.error(f"Error in generate_detection: {e}", exc_info=True, extra={"model": model})
        return -1, "", ""


def run_sarcasm_detection(dataset, infer_type:str):
    dataloader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
    data_iterator = tqdm(dataloader, desc=f"OpenAI Infer ({infer_type}) on {dataset.__class__.__name__}")
    
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    for batch_idx, batch in enumerate(data_iterator):
        image_caption = batch[0][0]
        image_id = batch[3][0]
        current_label = int(batch[2][0])
        image_path = batch[4][0]

        try:
            result, epxplanation, raw_output = generate_detection(image_path=image_path, caption=image_caption)
            logger.info(f"# [{batch_idx}]  Result for image {image_id} with caption '{image_caption}': {result}", extra={"model": model})
            if result == -1:
                logger.warning(f"Failed to process image {image_id} with caption: {image_caption}", extra={"model": model})
                continue
            
            true_labels.append(current_label)
            predicted_labels.append(result)

            if result == current_label:
                correct_predictions += 1
            total_samples += 1

            log_entry = {
                "model": "OpenAI",
                "infer_type": infer_type,
                "id": image_id,
                "image_path": image_path, 
                "pred_class": "Yes" if result == 1 else "No",
                "pred_label": result,
                "gt_label": current_label,
                "explanation": epxplanation,
                "raw_output": raw_output
            }
            results_log_list.append(log_entry)
            data_iterator.set_postfix({"ACC": f"{correct_predictions/total_samples:.2f}"})

            # Breaking the loop if needed (use hp.items_to_process)
            if batch_idx >= hp.items_to_process: break

        except Exception as e:
            logger.warning(f"Error processing image {image_id}: {e}", extra={"model": model})
            continue
    
    logger.info(f"Processed {total_samples} samples with {correct_predictions} correct predictions.", extra={"model": model})
    logger.info(f"Writieng metrics to JSON file...", extra={"model": model})
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        logger.info(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})", extra={"model": model})

        metrics_json_filename = f"opeaai_metrics_cot.json" if mp.run_cot else f"opeaai_metrics.json" # Sanitize filename
        try:
            # Use your updated metrics function
            write_metrics_to_json(
                true_labels=true_labels,
                predicted_labels=predicted_labels,
                hp=hp,
                dataset_name=dataset.__class__.__name__,
                file_name=metrics_json_filename,
                infer_type=infer_type,
                results_data=results_log_list,
                total_samples=total_samples,
                correct_predictions=correct_predictions,
                computed_samples=hp.items_to_process
            )
        except Exception as e:
            logger.error(f"Failed to write metrics/logs: {e}", exc_info=True, extra={"model": model})
    else:
        logger.warning("No samples processed, cannot calculate metrics.", extra={"model": model})



if __name__ == "__main__":
    logger.info("Starting OpenAI Sarcasm Detection Script", extra={"model": model})
    try:
        mmsd_dataset = get_dataset(hp=hp, name="MMSD2")
        sarcnet_dataset = get_dataset(hp=hp, name="SarcNet")

        
        all_datasets = {"MMSD2": mmsd_dataset, "SarcNet": sarcnet_dataset}
        logger.info("Datasets loaded successfully.", extra={"model": model})

    except Exception as e:
        logger.error(f"Failed during initial setup: {e}", exc_info=True, extra={"model": model})
        exit(1)

    for inf_type in hp.inference_type:
        logger.info(f"\n===== Processing Inference Type: {inf_type} =====", extra={"model": model})
        num_samples = get_example_size(infer_type=inf_type)
    
        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={"model": model})
                 continue
            
            run_sarcasm_detection(dataset=current_dataset, infer_type=inf_type)
            logger.info(f"Completed sarcasm detection for {dataset_name} with inference type {inf_type}.", extra={"model": model})
            

            