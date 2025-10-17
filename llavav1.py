import torch
from torch.utils.data import DataLoader
from PIL import Image
import requests
import re
import os
import traceback
import random

from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from accelerate import Accelerator
from tqdm import tqdm

from params import HyperParams, ModelParams
from utils import *

# --- Initialization ---
hp = HyperParams()
mp = ModelParams()
logger = setup_generic_logger(log_dir=hp.logs_dir)


# --- Configuration ---
USE_QUANTIZATION = False
QUANTIZATION_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
) if USE_QUANTIZATION else None

# --- Model Loading ---
def get_llava_model_processor():
    """Loads the LLaVA model and processor."""
    model_id = mp.llava_model 
    print(f"Loading model: {model_id}...")
    accelerator = Accelerator() 

    try:
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=QUANTIZATION_CONFIG,
            torch_dtype=torch.float16 if QUANTIZATION_CONFIG else torch.float32,
            low_cpu_mem_usage=True,
        )
        processor = AutoProcessor.from_pretrained(model_id)
    except Exception as e:
        logger.error(f"Failed to load model or processor for {model_id}: {e}", exc_info=True)
        raise

    model = accelerator.prepare(model) 
    model.eval() 
    print(f"Model loaded on device: {accelerator.device}")
    return model, processor, accelerator.device

# --- Enhanced Few-Shot Example Building (Run ONCE per shot type) ---
def build_llava_few_shot_assets(hp, mp, num_samples=3):
    if num_samples == 0:
        return "", []

    print(f"Building assets for {num_samples}-shot...")
    # Load datasets needed for examples *once*
    try:
        # Using get_dataset assuming it efficiently loads or retrieves loaded datasets
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        muse_dataset = get_dataset(hp=hp, name="muse")
        
        if not muse_dataset or len(muse_dataset) == 0:
             logger.error("MuseDataset is required for positive examples but is missing or empty.", extra={})
             return "", []
        if not mmsd_dataset or not hasattr(mmsd_dataset, 'neg_idx') or len(mmsd_dataset.neg_idx) == 0:
             logger.error("MMSD2Dataset (with neg_idx) is required for negative examples but is missing or empty.", extra={})
             
             return "", []
    except Exception as e:
        logger.error(f"Failed to load datasets for few-shot examples: {e}", extra={})
        return "", []

    example_parts = []
    example_images = []
    used_muse_indices = set()
    used_mmsd_neg_indices = set()

    for i in range(num_samples):
        # --- Process a positive (sarcastic) example from Muse ---
        attempts = 0
        idx_pos = -1
        while attempts < 5: # Prevent infinite loops if dataset is small
            idx_pos = random.randint(0, len(muse_dataset) - 1)
            if idx_pos not in used_muse_indices:
                used_muse_indices.add(idx_pos)
                break
            attempts += 1
        # If loop finished without finding unused, just use the last random one
        if idx_pos == -1: idx_pos = random.randint(0, len(muse_dataset) - 1) # Should not happen if len > 0

        try:
            sample_pos = muse_dataset[idx_pos]
            text_pos = sample_pos["text"]
            image_pos = sample_pos["image_data"]
            # Safely get explanation - expected ONLY from MuseDataset
            # Provide a default if somehow missing, though user confirmed it exists for Muse.
            explanation_pos = sample_pos.get("explanation", "This image/text pairing creates a sarcastic tone through contradiction/irony.")
            # Label should be 1 for Muse
            label_pos = sample_pos.get("label", 1)
            if label_pos != 1:
                logger.warning(f"Sample from MuseDataset at index {idx_pos} has label {label_pos}, expected 1. Using anyway.", extra={})

        except Exception as e:
            logger.error(f"Error accessing MuseDataset sample at index {idx_pos}: {e}", exc_info=True, extra={})
            continue # Skip this example pair if error occurs

        if not isinstance(image_pos, Image.Image):
            logger.warning(f"Skipping invalid positive example image at Muse index {idx_pos}. Type: {type(image_pos)},", extra={})
            continue

        example_images.append(image_pos)
        example_parts.append(f"Example:\n USER: <image>\nCaption: \"{text_pos}\"")
        # Generate a plausible non-sarcastic caption if needed, or use a placeholder. For real examples, this should be accurate.
        example_parts.append(f"ASSISTANT: Yes.")

        # --- Process a negative (non-sarcastic) example from MMSD2 ---
        attempts = 0
        idx_neg = -1
        # Check again if neg_idx is valid before choosing
        if not mmsd_dataset.neg_idx:
             logger.warning("Cannot select negative example, MMSD2 neg_idx list is empty.", extra={})
             continue # Skip adding negative pair if none available

        while attempts < 5:
             idx_neg = random.choice(mmsd_dataset.neg_idx)
             if idx_neg not in used_mmsd_neg_indices:
                 used_mmsd_neg_indices.add(idx_neg)
                 break
             attempts += 1
        # If loop finished, use the last random choice
        if idx_neg == -1: idx_neg = random.choice(mmsd_dataset.neg_idx)

        try:
            sample_neg = mmsd_dataset[idx_neg]
            text_neg = sample_neg["text"]
            image_neg = sample_neg["image_data"]
            # Explanation is NOT expected from MMSD2, so we don't access it.
            # Label should be 0 for neg_idx
            label_neg = sample_neg.get("label", 0)
            if label_neg != 0:
                 logger.warning(f"Sample from MMSD2 neg_idx at index {idx_neg} has label {label_neg}, expected 0. Using anyway.", extra={})

        except Exception as e:
             logger.error(f"Error accessing MMSD2 sample at index {idx_neg}: {e}", exc_info=True, extra={})
             continue # Skip this example pair if error occurs


        if not isinstance(image_neg, Image.Image):
            logger.warning(f"Skipping invalid negative example image at MMSD index {idx_neg}. Type: {type(image_neg)}", extra={})
            continue

        example_images.append(image_neg)
        example_parts.append(f"USER: <image>\nCaption: \"{text_neg}\"\n")
        example_parts.append("ASSISTANT: No.")


    # Combine example parts into a prefix string
    example_prompt_prefix = "\n".join(example_parts)
    # Add a separator before the final query
    if example_prompt_prefix:
        example_prompt_prefix += "\n\n" # Separator ensures space before the actual query

    print(f"Built assets for {num_samples}-shot successfully ({len(example_images)} images).")
    return example_prompt_prefix, example_images


# --- Output Parsing ---
def parse_llava_output(generated_text):
    """
    Parses the model's unified output text for classification, explanation, and new caption.
    """
    output = {
        "classification": "Error parsing output",
        "explanation": None,
        "new_caption": None,
        "raw_output": generated_text.strip() # Store raw output
    }
    processed_text = generated_text.strip()

    # Primary check: Does it start clearly with Sarcastic or Not Sarcastic?
    if processed_text.lower().startswith("sarcastic"):
        output["classification"] = "Sarcastic"
        # Use regex to find Explanation and Non-sarcastic caption robustly
        # Explanation: group(1), Non-sarcastic caption: group(2)
        match = re.search(
            r"Explanation:(.*?)(?:Non-sarcastic caption:(.*)|$)",
            processed_text, re.IGNORECASE | re.DOTALL
        )
        if match:
            output["explanation"] = match.group(1).strip() if match.group(1) else "Explanation requested but not found."
            # Check if group 2 (non-sarcastic caption) exists
            output["new_caption"] = match.group(2).strip() if match.group(2) else "Non-sarcastic caption requested but not found."
        else:
            # Fallback if regex fails
             output["explanation"] = "Explanation format unclear."
             output["new_caption"] = "Non-sarcastic caption format unclear."

    elif processed_text.lower().startswith("not sarcastic"):
        output["classification"] = "Not Sarcastic"
    else:
        # Secondary check: Infer based on keywords if the start doesn't match
        if "sarcastic" in processed_text.lower():
             output["classification"] = "Sarcastic (Inferred)"
             match = re.search(
                r"Explanation:(.*?)(?:Non-sarcastic caption:(.*)|$)",
                 processed_text, re.IGNORECASE | re.DOTALL
             )
             if match:
                output["explanation"] = match.group(1).strip() if match.group(1) else "Explanation format unclear (Inferred)."
                output["new_caption"] = match.group(2).strip() if match.group(2) else "Non-sarcastic caption format unclear (Inferred)."
             else:
                 output["explanation"] = "Explanation format unclear (Inferred)."
                 output["new_caption"] = "Non-sarcastic caption format unclear (Inferred)."

        elif "not sarcastic" in processed_text.lower() or "non-sarcastic" in processed_text.lower():
              output["classification"] = "Not Sarcastic (Inferred)"
        # else: Keep default "Error parsing output"

    return output




def parse_sarcasm_output(text: str):
    text = str.lower(text)
    if text.startswith("yes"):
        return {'label': "Yes", 'rephrase': text}
    else:
        return {'label': "No", 'rephrase': text}
    

def run_llava_inference(model, processor, device, dataset, hp, mp, infer_type, prebuilt_examples):
    print(f"Starting inference for type '{infer_type}' on dataset '{dataset.__class__.__name__}'")

    example_prompt_prefix, example_images = prebuilt_examples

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

    # --- Define the base instruction for the final query ---
    # Ensure this matches the instruction used in build_llava_few_shot_assets
    
    # ---system prompt ---
    system_prompt = f"[INST] {mp.global_instruction} [/INST]\n"

    with torch.no_grad():
        data_iterator = tqdm(all_data_loader, desc=f"Inferring ({infer_type}) on {dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                if isinstance(batch, dict):
                    current_image = batch['image_data'][0]
                    current_caption = batch['text'][0]
                    current_label = int(batch['label'][0])
                    image_id = batch.get('image_id', [f'batch{batch_idx}_idx0'])[0]
                elif isinstance(batch, (list, tuple)) and len(batch) >= 3:
                    current_caption = batch[0][0]
                    current_image = batch[1][0]
                    current_label = int(batch[2][0])
                    image_id = batch[3][0] if len(batch) > 3 else f"batch{batch_idx}_idx0"
                else:
                    logger.warning(f"Skipping batch {batch_idx}: Unexpected batch format {type(batch)}.", extra={})
                    continue

                if not isinstance(current_image, Image.Image) or not isinstance(current_caption, str):
                     logger.warning(f"Skipping batch {batch_idx}: Invalid data types (Image: {type(current_image)}, Caption: {type(current_caption)}).", extra={})
                     continue

            except (IndexError, KeyError, TypeError) as e:
                logger.error(f"Skipping batch {batch_idx}: Error extracting data - {e}. Batch content: {batch}", exc_info=True, extra={})
                continue

            # --- Construct the final prompt for this item ---
            final_query = f"USER: <image>\nCaption: \"{current_caption}\" \nIs this image-caption pair is Sarcastic? ASSISTANT:"
            full_prompt = system_prompt + example_prompt_prefix + final_query

            # Combine example images with the current image
            all_images = example_images + [current_image]

            try:
                # --- Process Inputs ---
                inputs = processor(text=full_prompt, images=all_images, return_tensors="pt", padding=True).to(device)

                # --- Generate Output (Unified) ---
                generate_ids = model.generate(
                    **inputs,
                    max_new_tokens=150, # Increased for unified output (classification + explanation + caption)
                    do_sample=False,   # Greedy decoding for consistency
                    # temperature=0.6, # Optional: for slight variation if needed
                    # top_p=0.9,
                )

                # --- Decode and Parse Output ---
                generated_text = processor.batch_decode(
                    generate_ids[:, inputs['input_ids'].shape[1]:], # Decode only generated part
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0]

                parsed_output = parse_sarcasm_output(generated_text)

            except Exception as e:
                logger.error(f"Error during inference for image_id {image_id}: {e}", exc_info=True, extra={})
                parsed_output = {'label': "No", 'rephrase': str(e)}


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
                "model": mp.llava_model.split('/')[-1],
                "infer_type": infer_type,
                "id": image_id,
                "pred_class": parsed_output["label"],
                "pred_label": prediction,
                "gt_label": current_label,
                "explanation": parsed_output.get("rephrase", None),
                "raw_output": str(parsed_output)
            }
            results_log_list.append(log_entry)
            data_iterator.set_postfix({"acc": f"{correct_predictions/total_samples:.3f}"})

            if batch_idx == hp.items_to_process: break

    # --- Final Metrics Calculation and Reporting ---
    print(f"Inference completed for '{infer_type}' on '{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        # compute and write detailed metrics
        metrics_file_name = f"{mp.llava_model.split('/')[-1]}.json" 
        try:
            write_metrics_to_json(
                true_labels=true_labels,
                predicted_labels=predicted_labels,
                total_samples=total_samples,
                correct_predictions=correct_predictions,
                hp=hp,
                dataset_name=dataset.__class__.__name__,
                file_name=metrics_file_name,
                infer_type=infer_type,
                results_data=results_log_list,
                computed_samples=hp.items_to_process
            )
            print(f"Metrics written to JSON file associated with {metrics_file_name}")
        except Exception as e:
            logger.error(f"Failed to write metrics to JSON: {e}", exc_info=True, extra={})
    else:
        logger.warning("No samples processed, cannot calculate metrics.", extra={})



def generate_llava_sarcasm_explanation():
    print("Starting LLaVA sarcasm explanation generation...")
    results = []

    # Define the prompt template structure for LLaVA chat format
    # Note: The exact separators (newline vs space) might matter. Check examples.
    prompt_template = """USER: <image>
        Context: The following image and caption pair is sarcastic.
        Original Caption: "{}"
        Provided Explanation for Sarcasm: "{}"
        Task: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic. Focus on the contradiction between what the image shows and what the caption says.
        ASSISTANT:""" # End with ASSISTANT: to signal start of generation

    try:
        model, processor, _ = get_llava_model_processor()
        muse_dataset = get_dataset(hp=hp, name="muse")
        if not muse_dataset: print("Failed to load MuseDataset."); return []
        print("LLaVA Model and MuseDataset loaded successfully.")

    except Exception as e:
        print(f"Failed during initial setup (Model/Dataset Loading): {e}"); return []

    try:
        muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)
    except Exception as e:
         print(f"Failed to create DataLoader: {e}"); return []

    with torch.no_grad():
        print(f"Processing first {len(muse_dataloader)} items from Muse dataset...")
        data_iterator = tqdm(muse_dataloader, desc=f"LLaVA Explaining {muse_dataset.__class__.__name__}", total=len(muse_dataloader))

        for batch_idx, batch in enumerate(data_iterator):
            # if batch_idx >= 5: break

            image_pil = None # Initialize
            image_id = f'batch{batch_idx}_idx0_unknown' # Default
            try:
                # Adapt based on your actual collate_fn structure
                if isinstance(batch, dict):
                     text = batch['text'][0]
                     image_pil = batch['image_data'][0] # Get PIL Image
                     label = int(batch['label'][0])
                     explanation = batch['explanation'][0] # Ground truth
                     image_id = batch.get('image_id', [image_id])[0]
                elif isinstance(batch, (list, tuple)): # Check indices
                     if len(batch) < 6: raise IndexError("Batch tuple/list too short, missing explanation?")
                     text = batch[0][0]; image_pil = batch[1][0]; label = int(batch[2][0])
                     image_id = batch[3][0]; explanation = batch[5][0] # Ground truth
                else: raise TypeError("Unexpected batch format")

                if label != 1: print(f"Item {image_id} from Muse has label {label}, expected 1."); continue

                
                # Format using the chat template structure
                prompt = prompt_template.format(text, explanation)

                # Process Inputs (Single Image + Single Chat Prompt)
                # Note: LlavaProcessor usually expects prompt text in 'text' kwarg
                inputs = processor(
                    text=prompt,
                    images=image_pil,
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=1024 # Allow space for prompt
                ).to(model.device, dtype=torch.float16) 

                # Generate Explanation
                generation_params = {
                    "max_new_tokens": 50,
                    "num_beams": 3,
                    "do_sample": False
                }
                # The generate function expects keyword arguments based on the model input names
                # Usually 'input_ids', 'attention_mask', 'pixel_values'
                generation_output = model.generate(**inputs, **generation_params)

                # Decode Output
                # Decode only the generated part (after the prompt including ASSISTANT:)
                # Determine input length to slice correctly
                input_token_length = inputs["input_ids"].shape[1]
                generated_ids = generation_output[:, input_token_length:] # Slice batch dimension too
                generated_explanation_raw = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

                # --- Parse Output 
                generated_explanation_parsed = generated_explanation_raw

                # --- Store Result ---
                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.llava_model,
                    "label": label,
                    "prompt": prompt,
                    "generated_explanation": generated_explanation_parsed,
                    "raw_generated_output": generated_explanation_raw
                }
                results.append(item_result)

            except Exception as e:
                print(f"Error during explanation generation for item {image_id}: {e}")
                continue # Continue processing next item

    # --- Return results AFTER the loop finishes ---
    print(f"Finished LLaVA explanation generation. Generated explanations for {len(results)} items.")
    return results





if __name__ == "__main__":
    print("Starting LLaVA Sarcasm Detection Pipeline...")

    try:
        model, processor, device = get_llava_model_processor()
        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {
            "MMSD2": mmsd_dataset,
            # "MuseDataset": muse_dataset,
            "SarcNet": sarcnet_dataset,
        }
        print("Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup (Model/Dataset Loading): {e}", exc_info=True, extra={})
        exit(1)

    for inf_type in hp.inference_type:
        print(f"\n===== Processing Inference Type: {inf_type} =====")

        num_samples = get_example_size(infer_type=inf_type) # 0, 1, or N
        try:
            prebuilt_examples = build_llava_few_shot_assets(hp=hp, mp=mp, num_samples=num_samples)
        except Exception as e:
             logger.error(f"Failed to build few-shot assets for {inf_type}: {e}", exc_info=True, extra={})
             continue 

        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={})
                 continue

            run_llava_inference(
                model=model,
                processor=processor,
                device=device,
                dataset=current_dataset,
                hp=hp,
                mp=mp,
                infer_type=inf_type,
                prebuilt_examples=prebuilt_examples 
            )

    print("\n==================== Pipeline Finished ====================")
    """results = generate_llava_sarcasm_explanation()
    save_json(hp=hp, explanation_results=results, file_name="llava_explanation.json")"""