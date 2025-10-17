import torch
from PIL import Image
import re
import random
from tqdm import tqdm
import logging 
from typing import List, Dict
import datetime
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BlipImageProcessor, AutoTokenizer

from params import HyperParams, ModelParams
from utils import (
    setup_generic_logger, 
    get_dataset,
    get_all_dataset,
    get_dataloaders,
    write_metrics_to_json,
    save_json, 
    get_example_size
)


hp = HyperParams()
mp = ModelParams()


logger = setup_generic_logger(log_dir=hp.logs_dir)

if not isinstance(logger, logging.Logger):
     print("Warning: setup_generic_logger did not return Logger. Using basic.")
     logging.basicConfig(level=logging.INFO)
     logger = logging.getLogger(__name__)




BLIP2_MODEL_ID = getattr(mp, 'blip2_model', "Salesforce/blip2-opt-2.7b")


def get_blip2_model_processor():
    """Loads the BLIP-2 model and processor."""
    print(f"Loading BLIP-2 model: {BLIP2_MODEL_ID}...")
    try:
        # Load processor first
        processor = Blip2Processor.from_pretrained(BLIP2_MODEL_ID)

        # Load model with optimizations
        model = Blip2ForConditionalGeneration.from_pretrained(
            BLIP2_MODEL_ID,
            device_map="auto",
        )
        model.eval() 
        print(f"BLIP-2 Model loaded. Device map: {model.hf_device_map}")

    except Exception as e:
        logger.error(f"Failed to load BLIP-2 model or processor for {BLIP2_MODEL_ID}: {e}", exc_info=True, extra={})
        raise

    return model, processor


def build_blip2_few_shot_assets(hp, mp, num_samples=3):
    """
    Builds the text prompt prefix containing few-shot examples ONCE.
    Does NOT handle images here, only text examples.

    Returns:
        str: example_prompt_prefix string. Returns "" if num_samples is 0.
    """
    if num_samples == 0:
        return ""

    print(f"Building BLIP-2 text example assets for {num_samples}-shot...")
    try:
        # Load datasets needed for example TEXT
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        muse_dataset = get_dataset(hp=hp, name="muse")
        if not muse_dataset or len(muse_dataset) == 0:
             logger.error("MuseDataset required for positive examples missing/empty.", extra={})
             return ""
        if not mmsd_dataset or not hasattr(mmsd_dataset, 'neg_idx') or len(mmsd_dataset.neg_idx) == 0:
             logger.error("MMSD2Dataset (neg_idx) required for negative examples missing/empty.", extra={})
             return ""
    except Exception as e:
        logger.error(f"Failed to load datasets for few-shot examples: {e}", exc_info=True, extra={})
        return ""

    example_parts = []
    used_muse_indices = set()
    used_mmsd_neg_indices = set()

    # Define the text structure for each example within the prompt
    # Using a Question/Answer format suitable for BLIP-2's LLM part
    example_template = (
        "Exampel:\nCaption: \"{caption}\" \n\nAnswer: {answer}"
    )

    for i in range(num_samples):
        # Get text for a positive (sarcastic) example from Muse
        attempts = 0; idx_pos = -1
        while attempts < 5: 
            idx_pos = random.randint(0, len(muse_dataset) - 1)
            if idx_pos not in used_muse_indices: break; attempts += 1
        if idx_pos == -1: idx_pos = random.randint(0, len(muse_dataset) - 1)
        used_muse_indices.add(idx_pos)

        try:
            sample_pos = muse_dataset[idx_pos]
            text_pos = sample_pos["text"]
            explanation_pos = sample_pos.get("explanation", "Contradiction/irony.")
            if sample_pos.get("label", 1) != 1: logger.warning(f"Muse sample {idx_pos} label is not 1.", extra={})
        except Exception as e: logger.error(f"Error accessing Muse sample {idx_pos}: {e}", exc_info=True, extra={}); continue

        # Format positive example text
        answer_pos = f"Yes\n{explanation_pos}" 
        example_parts.append(example_template.format(caption=text_pos, answer=answer_pos))

        # Get text for a negative (non-sarcastic) example from MMSD2 
        attempts = 0; idx_neg = -1
        if not mmsd_dataset.neg_idx: logger.warning("No MMSD2 neg_idx.", extra={}); continue
        while attempts < 5: 
            idx_neg = random.choice(mmsd_dataset.neg_idx)
            if idx_neg not in used_mmsd_neg_indices: break
            attempts += 1

        if idx_neg == -1: idx_neg = random.choice(mmsd_dataset.neg_idx)
        used_mmsd_neg_indices.add(idx_neg)
        try:
            sample_neg = mmsd_dataset[idx_neg]
            text_neg = sample_neg["text"]
            if sample_neg.get("label", 0) != 0: logger.warning(f"MMSD2 neg sample {idx_neg} label is not 0.", extra={})
        except Exception as e: logger.error(f"Error accessing MMSD2 sample {idx_neg}: {e}", exc_info=True, extra={}); continue

        # Format negative example text
        answer_neg = "No"
        example_parts.append(example_template.format(caption=text_neg, answer=answer_neg))

    # Combine example parts into a prefix string, separated by newlines
    example_prompt_prefix = "\n".join(example_parts)
    # Add a separator before the final query
    if example_prompt_prefix:
        example_prompt_prefix += "\n\n" # Double newline separator

    print(f"Built BLIP-2 text example assets for {num_samples}-shot successfully.")
    return example_prompt_prefix


# --- Output Parsing (Similar to previous models) ---
def parse_blip2_output(generated_text):
    """
    Parses the BLIP-2 output for classification and optional explanation.
    """
    output = {
        "classification": "Error parsing output",
        "explanation": None,
        # "new_caption": None, # Not explicitly prompted for
        "raw_output": generated_text.strip()
    }
    processed_text = generated_text.strip().lower()

    # Check for Yes/No at the start
    if processed_text.startswith("yes"):
        output["classification"] = "Sarcastic"
        exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
        if exp_match:
            output["explanation"] = exp_match.group(1).strip()
        else: # Check if explanation follows 'yes.'
            explanation_part = processed_text[3:].strip().lstrip('., ')
            if explanation_part: output["explanation"] = explanation_part
            else: output["explanation"] = "Explanation not found after 'Yes'."

    elif processed_text.startswith("no"):
        output["classification"] = "Not Sarcastic"
    # Fallback keywords
    elif "sarcastic" in processed_text and "not" not in processed_text:
         output["classification"] = "Sarcastic (Inferred)"
         exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
         if exp_match: output["explanation"] = exp_match.group(1).strip()
    elif "not sarcastic" in processed_text or "non-sarcastic" in processed_text:
         output["classification"] = "Not Sarcastic (Inferred)"

    return output



def parse_sarcasm_output(text: str) -> List[Dict[str, str]]:
    blocks = re.split(r'(?i)caption:\s*"', text)
    results = []
    for block in blocks[1:]:
        try:
            caption = re.match(r'([^"]*)"', block).group(1).strip()
            m = re.search(r'(?i)answer:\s*(yes|no)', block)
            label = m.group(1).capitalize()
            rest = block[m.end():]
            lines = [l.strip() for l in rest.splitlines() if l.strip()]
            rephrase = ''
            if label == 'Yes':
                rephrase = next((l for l in lines if not re.match(r'(?i)^(caption:|answer:)', l)), '')
                if not rephrase:
                    label = 'No'
            results.append({'caption': caption, 'label': label, 'rephrase': rephrase})
        except:
            continue
    return results


# --- Unified Inference Function for BLIP-2 ---
def run_blip2_inference(model, processor, dataset, hp, mp, infer_type, prebuilt_example_prompt_prefix):
    """
    Runs BLIP-2 inference on a dataset using text-based few-shot examples.

    Args:
        model: Loaded BLIP-2 model.
        processor: BLIP-2 processor.
        dataset: Dataset object.
        hp: HyperParams.
        mp: ModelParams.
        infer_type: 'zero-shot', 'one-shot', 'few-shot'.
        prebuilt_example_prompt_prefix (str): Text prefix containing few-shot examples.
    """
    device = hp.device # Or potentially model.device if using device_map
    print(f"Starting BLIP-2 inference: type='{infer_type}', dataset='{dataset.__class__.__name__}'")

    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    try:
        all_data_loader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
        print(f"DataLoader created with {len(all_data_loader)} batches.")
    except Exception as e:
        logger.error(f"Failed to create DataLoader: {e}", exc_info=True, extra={})
        return

    # Define the template for the FINAL query part of the prompt
    final_query_template = (
         "Caption: \"{caption}\"\n\n Answer:" # Prompt for completion
    )

    with torch.no_grad():
        data_iterator = tqdm(all_data_loader, desc=f"BLIP-2 Infer ({infer_type}) on {dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                # Extract data (assuming same batch structure)
                if isinstance(batch, dict):
                    current_image_pil = batch['image_data'][0]
                    current_caption = batch['text'][0]
                    current_label = int(batch['label'][0])
                    image_id = batch.get('image_id', [f'batch{batch_idx}_idx0'])[0]
                elif isinstance(batch, (list, tuple)):
                    current_caption = batch[0][0]; current_image_pil = batch[1][0]; current_label = int(batch[2][0])
                    image_id = batch[3][0] if len(batch) > 3 else f"batch{batch_idx}_idx0"
                else: raise TypeError("Unexpected batch format")

                if not isinstance(current_image_pil, Image.Image) or not isinstance(current_caption, str):
                     raise TypeError("Invalid data types in batch")

            except Exception as e:
                logger.error(f"Skipping batch {batch_idx}: Error extracting data - {e}.", exc_info=True, extra={})
                continue

            # --- Construct the SINGLE final prompt string ---
            final_query_part = final_query_template.format(caption=current_caption)
            full_prompt = f"{mp.global_instruction} \n###\n {prebuilt_example_prompt_prefix} \n{final_query_part}"
            try:
                # --- Process SINGLE image and the combined prompt ---
                # Note: BLIP-2 processor might handle device placement if model uses device_map
                inputs = processor(
                    images=current_image_pil,
                    text=full_prompt,
                    return_tensors="pt",
                    padding="longest", # Pad prompt text
                    truncation=True,
                    max_length=1024
                ).to(dtype=torch.float16, device=model.device) # Ensure dtype and device match model

                # --- Generate Output (Unified) ---
                generate_ids = model.generate(
                    **inputs,
                    max_new_tokens=50, # Adjust for Yes/No + Explanation
                    do_sample=False,   # Use greedy decoding
                    # num_beams=3, # Optional beam search
                )

                # --- Decode and Parse Output ---
                # BLIP-2 processor might decode slightly differently, test this
                # Often need skip_special_tokens=True
                generated_text = processor.batch_decode(generate_ids, skip_special_tokens=True)[0].strip()

                parsed_output = parse_sarcasm_output(generated_text)
                if len(parsed_output) > 0:
                    parsed_output = parsed_output[-1]
                else: raise Exception(f"Could not classify, GEN: {generated_text}")


            except Exception as e:
                logger.error(f"Error during BLIP-2 inference for image_id {image_id}: {e}", exc_info=True, extra={})
                parsed_output = {'caption': current_caption, 'label': "No", 'rephrase': str(e)}

            # Update Metrics
            if parsed_output["label"] in ("Yes", "No"):
                # Process Prediction
                prediction = 0 # Default non-sarcastic
                if parsed_output["label"] == "Yes":
                    prediction = 1
                    
                true_labels.append(current_label)
                predicted_labels.append(prediction)
                total_samples += 1
                
                if current_label == prediction:
                    correct_predictions += 1

            # --- Log Detailed Results ---
            log_entry = {
                "model": BLIP2_MODEL_ID.split('/')[-1], # Use BLIP-2 model name
                "infer_type": infer_type,
                "id": image_id,
                "pred_class": parsed_output["label"],
                "pred_label": prediction,
                "gt_label": current_label,
                "explanation": parsed_output.get("rephrase", None),
                "raw_output": str(parsed_output)
            }
            results_log_list.append(log_entry)
            # Log structured data to file handler if logger is configured for it
            # logger.info("", extra=log_entry) # Example if using two-handler setup
            data_iterator.set_postfix({"acc": f"{correct_predictions/total_samples:.3f}"})

            # Breaking the loop with desired sample from params
            if batch_idx >= hp.items_to_process -1 : break


    # --- Final Metrics Calculation and Reporting ---
    print(f"BLIP-2 inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        metrics_json_filename = f"{BLIP2_MODEL_ID.split('/')[-1]}_metrics.json"
        try:
            # Use the function that also writes .log file
            write_metrics_to_json( # Use the updated function name if you renamed it
                true_labels=true_labels,
                predicted_labels=predicted_labels,
                hp=hp,
                dataset_name=dataset.__class__.__name__,
                file_name=metrics_json_filename,
                infer_type=infer_type,
                results_data=results_log_list, # Pass detailed logs
                total_samples=total_samples,
                correct_predictions=correct_predictions,
                computed_samples=hp.items_to_process
            )
        except Exception as e:
            logger.error(f"Failed to write metrics/logs: {e}", exc_info=True, extra={})
    else:
        logger.warning("No samples processed, cannot calculate metrics.", extra={})


def generate_blip2_sarcasm_explanation():
    base_prompt_template = """Context: The following image and caption pair is sarcastic.
                        Original Caption: "{}"
                        Provided Explanation for Sarcasm: "{}"

                        Question: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic. Focus on the contradiction between what the image shows and what the caption says.
                        Answer:"""
    
    results = []
    try:
        model, processor = get_blip2_model_processor()
        
        _, muse_dataset, _ = get_all_dataset(hp=hp)
        if not muse_dataset: 
            logger.error("Failed to load MuseDataset.")
            return []
        muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)
        print("BLIP-2 Model and MuseDataset loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup (Model/Dataset Loading): {e}", exc_info=True, extra={})
        return []

    with torch.no_grad():
        data_iterator = tqdm(muse_dataloader, desc=f"BLIP-2 Explaining {muse_dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                if isinstance(batch, dict):
                    text = batch['text'][0]
                    image_pil = batch['image_data'][0] 
                    label = int(batch['label'][0])
                    explanation = batch['explanation'][0] 
                    image_id = batch.get('image_id', [image_id])[0]
                elif isinstance(batch, (list, tuple)): 
                    if len(batch) < 6: raise IndexError("Batch tuple/list too short, missing explanation?")
                    text = batch[0][0]
                    image_pil = batch[1][0]
                    label = int(batch[2][0])
                    image_id = batch[3][0]
                    explanation = batch[5][0]
                else:
                    raise TypeError("Unexpected batch format")
                
                prompt = base_prompt_template.format(text, explanation)

                inputs = processor(
                    images=image_pil,
                    text=prompt,
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=512
                ).to(model.device, dtype=torch.float16)

                
                generation_params = {
                    "max_new_tokens": 50,
                    "num_beams": 3,
                    "do_sample": False,
                    "repetition_penalty": 1.2
                }
                generation_output = model.generate(**inputs, **generation_params)

                generated_explanation = processor.batch_decode(generation_output, skip_special_tokens=True)[0].strip()

                marker_index = generated_explanation.rfind("Answer:")
                if marker_index != -1: 
                    explanation = generated_explanation[marker_index + len("Answer"):]
                    generated_explanation = explanation.strip().strip('[]"')
                else:
                    generated_explanation = f"Unknown Format: {generated_explanation}"

                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.blip2_model,
                    "label": label,
                    "prompt": prompt, 
                    "generated_explanation": generated_explanation,
                }
                results.append(item_result)
                # if batch_idx == 100: break

            except FileNotFoundError as e:
                 logger.error(f"Skipping item {image_id}: Image related error - {e}", extra={})
                 continue
            except ValueError as e:
                 logger.error(f"Skipping item {image_id}: Data validation error - {e}", extra={})
                 continue
            except Exception as e:
                logger.error(f"Error during explanation generation for item {image_id}: {e}", exc_info=True, extra={})
                continue
    return results





if __name__ == "__main__":
    print("Starting BLIP-2 Sarcasm Detection Pipeline...")

    try:
        model, processor = get_blip2_model_processor()
        # Model device placement is handled by device_map="auto"

        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {
            # "MuseDataset": muse_dataset,
            "MMSD2": mmsd_dataset,
            "SarcNet": sarcnet_dataset,
        }
        print("BLIP-2 Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup: {e}", exc_info=True, extra={})
        exit(1)

    for inf_type in hp.inference_type:
        print(f"\n===== Processing Inference Type: {inf_type} =====")

        num_samples = get_example_size(infer_type=inf_type)
        try:
            # Build text-only example assets ONCE for this inference type
            prebuilt_example_prompt_prefix = build_blip2_few_shot_assets(
                hp=hp, mp=mp, num_samples=num_samples
            )
        except Exception as e:
             logger.error(f"Failed to build BLIP-2 few-shot assets for {inf_type}: {e}", exc_info=True, extra={})
             continue # Skip type if assets fail

        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={})
                 continue

            run_blip2_inference(
                model=model,
                processor=processor,
                # device=device, # Device may not be needed explicitly due to device_map
                dataset=current_dataset,
                hp=hp,
                mp=mp,
                infer_type=inf_type,
                prebuilt_example_prompt_prefix=prebuilt_example_prompt_prefix
            )

    print("\n==================== BLIP-2 Pipeline Finished ====================")
    # # Explanation generations
    # print("\n==================== Starting BLIP-2 Explanation ====================")
    # results = generate_blip2_sarcasm_explanation()
    # save_json(hp=hp, explanation_results=results, file_name="blip2_explanation.json")
    # print(f"\n==================== Completed Generating BLIP-2 Explanation with {len(results)} Image-pairs  ====================")