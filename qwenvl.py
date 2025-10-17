import torch
import re
import os
import datetime
import random
from tqdm import tqdm
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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



QWEN_VL_MODEL_ID = getattr(mp, 'qwen_vl_model', "Qwen/Qwen-VL")

QWEN_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

LOAD_QWEN_8BIT = getattr(hp, 'load_qwen_8bit', False)


def get_qwen_vl_model_tokenizer():
    """Loads the Qwen-VL model and tokenizer."""
    print(f"Loading Qwen-VL model: {QWEN_VL_MODEL_ID}...")
    try:
        # Load tokenizer first
        tokenizer = AutoTokenizer.from_pretrained(
            QWEN_VL_MODEL_ID,
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
             tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        # Load model
        quantization_config = BitsAndBytesConfig(load_in_8bit=True) if LOAD_QWEN_8BIT else None

        model = AutoModelForCausalLM.from_pretrained(
            QWEN_VL_MODEL_ID,
            torch_dtype=QWEN_DTYPE,
            device_map="auto",      # Distribute across available devices
            trust_remote_code=True, 
            quantization_config=quantization_config 
            # load_in_8bit=LOAD_QWEN_8BIT #if quantization_config fails
        )
        model.eval() 
        print(f"Qwen-VL Model loaded. Device map: {model.hf_device_map}")

    except Exception as e:
        logger.error(f"Failed to load Qwen-VL model or tokenizer for {QWEN_VL_MODEL_ID}: {e}", exc_info=True, extra={})
        raise

    return model, tokenizer


def build_qwen_vl_few_shot_assets(hp, mp, num_samples=3):
    """
    Args:
        hp: HyperParams instance (needs dataset paths like hp.muse_image_dir).
        mp: ModelParams instance.
        num_samples: Number of example pairs (positive + negative).

    Returns:
        str: example_prompt_prefix string. Returns "" if num_samples is 0.
    """
    if num_samples == 0:
        return ""

    print(f"Building Qwen-VL text example assets for {num_samples}-shot...")
    try:
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        muse_dataset = get_dataset(hp=hp, name="muse")
        # Basic validation
        if not muse_dataset or len(muse_dataset) == 0: 
            logger.error("MuseDataset required but missing/empty.", extra={})
            return ""
        if not mmsd_dataset or not hasattr(mmsd_dataset, 'neg_idx') or len(mmsd_dataset.neg_idx) == 0: 
            logger.error("MMSD2Dataset (neg_idx) required but missing/empty.", extra={})
            return ""
    except Exception as e:
        logger.error(f"Failed to load datasets for few-shot examples: {e}", exc_info=True, extra={})
        return ""

    example_parts = []
    used_muse_indices = set()
    used_mmsd_neg_indices = set()


    example_template = (
        "Example:\nCaption: \"{caption}\"\n"
        "Is this sarcastic?"
    )

    for i in range(num_samples):
        #Get positive example from Muse
        #Select unique index
        attempts = 0; idx_pos = -1
        while attempts < 5: 
            idx_pos = random.randint(0, len(muse_dataset) - 1)
            if idx_pos not in used_muse_indices: break; attempts += 1

        if idx_pos == -1: 
            idx_pos = random.randint(0, len(muse_dataset) - 1)

        used_muse_indices.add(idx_pos)

        try:
            sample_pos = muse_dataset[idx_pos]
            text_pos = sample_pos["text"]
            
            img_id_pos = sample_pos.get("image_id")
            image_path_pos = sample_pos.get("image_path")
            if not image_path_pos and img_id_pos and hasattr(hp, 'muse_image_dir'):
                image_path_pos = os.path.join(hp.muse_image_dir, f"{img_id_pos}.jpg")
            elif not image_path_pos: raise ValueError("Missing image path/ID for Muse example")
            if not os.path.exists(image_path_pos): 
                logger.warning(f"Muse image path not found: {image_path_pos}", extra={})
                continue

            explanation_pos = sample_pos.get("explanation", "Contradiction/irony.")
            if sample_pos.get("label", 1) != 1: logger.warning(f"Muse sample {idx_pos} label not 1.", extra={})
            # Define a placeholder non-sarcastic version for the example
            non_sarc_pos = f"A literal description: {text_pos}"
        except Exception as e: 
            logger.error(f"Error processing Muse sample {idx_pos}: {e}", exc_info=True, extra={})
            continue

        answer_pos = f" Yes."
        example_parts.append(f"<img>{image_path_pos}</img>\n" + example_template.format(caption=text_pos) + answer_pos)

        # Get negative example from MMSD2
        # Select unique index l
        attempts = 0; idx_neg = -1
        if not mmsd_dataset.neg_idx: 
            logger.warning("No MMSD2 neg_idx.", extra={})
            continue
        while attempts < 5: 
            idx_neg = random.choice(mmsd_dataset.neg_idx)
            if idx_neg not in used_mmsd_neg_indices:
                break
            attempts += 1

        if idx_neg == -1: 
            idx_neg = random.choice(mmsd_dataset.neg_idx)

        used_mmsd_neg_indices.add(idx_neg)
        try:
            sample_neg = mmsd_dataset[idx_neg]
            text_neg = sample_neg["text"]
            
            img_id_neg = sample_neg.get("image_id")
            image_path_neg = sample_neg.get("image_path") 
            if not image_path_neg and img_id_neg and hasattr(hp, 'mmsd2_image_dir'):
                image_path_neg = os.path.join(hp.mmsd2_image_dir, f"{img_id_neg}.jpg")
            elif not image_path_neg: raise ValueError("Missing image path/ID for MMSD2 example")
            if not os.path.exists(image_path_neg): 
                logger.warning(f"MMSD2 image path not found: {image_path_neg}", extra={})
                continue

            if sample_neg.get("label", 0) != 0: 
                logger.warning(f"MMSD2 neg sample {idx_neg} label not 0.", extra={})
        except Exception as e: 
            logger.error(f"Error processing MMSD2 sample {idx_neg}: {e}", exc_info=True, extra={})
            continue

        answer_neg = " No."
        example_parts.append(f"<img>{image_path_neg}</img>\n" + example_template.format(caption=text_neg) + answer_neg)

    # Combine example parts into a prefix string
    example_prompt_prefix = "\n\n".join(example_parts) # Separate examples clearly
    if example_prompt_prefix:
        example_prompt_prefix += "\n\n" # Separator before final query

    print(f"Built Qwen-VL text example assets for {len(example_parts)//2}-shot successfully.")
    return example_prompt_prefix



def parse_qwen_vl_output(generated_text):
    """
    Parses the Qwen-VL output for classification, explanation, and non-sarcastic caption.
    """
    output = {
        "classification": "Error parsing output",
        "explanation": None,
        "new_caption": None,
        "raw_output": generated_text.strip()
    }
    processed_text = generated_text.strip().lower()
    processed_text = re.sub(r"^\s*(assistant|bot|model)[:\s]*", "", processed_text).strip() # Strip role indicator

    if processed_text.startswith("yes"):
        output["classification"] = "Sarcastic"
        # Try to extract explanation and non-sarcastic caption robustly
        exp_match = re.search(r"explanation:(.*?)(?:non-sarcastic caption:(.*)|$)", processed_text, re.IGNORECASE | re.DOTALL)
        if exp_match:
             output["explanation"] = exp_match.group(1).strip() if exp_match.group(1) else "Explanation not found after 'Yes'."
             output["new_caption"] = exp_match.group(2).strip() if exp_match.group(2) else "Non-sarcastic caption not found."
        else: # Simpler fallback if explanation follows 'yes.'
             explanation_part = processed_text[3:].strip().lstrip('., ')
             output["explanation"] = explanation_part if explanation_part else "Explanation format unclear."
             output["new_caption"] = "Non-sarcastic caption format unclear."

    elif processed_text.startswith("no"):
        output["classification"] = "Not Sarcastic"
    # Fallback keywords
    elif "sarcastic" in processed_text and "not" not in processed_text:
         output["classification"] = "Sarcastic (Inferred)"
         exp_match = re.search(r"explanation:(.*?)(?:non-sarcastic caption:(.*)|$)", processed_text, re.IGNORECASE | re.DOTALL)
         if exp_match: 
            output["explanation"] = exp_match.group(1).strip()
            output["new_caption"] = exp_match.group(2).strip() if exp_match.group(2) else None

    elif "not sarcastic" in processed_text or "non-sarcastic" in processed_text:
         output["classification"] = "Not Sarcastic (Inferred)"

    return output


def parse_sarcasm_output(text: str):
    text = str.lower(text)
    if text.startswith("yes"):
        return {'label': "Yes", 'rephrase': text}
    else:
        return {'label': "No", 'rephrase': text}


def run_qwen_vl_inference(model, tokenizer, dataset, hp, mp, infer_type, prebuilt_example_prompt_prefix):
    """
    Args:
        model: Loaded Qwen-VL model.
        tokenizer: Qwen-VL tokenizer.
        dataset: Dataset object (must provide image paths).
        hp: HyperParams.
        mp: ModelParams.
        infer_type: 'zero-shot', 'one-shot', 'few-shot'.
        prebuilt_example_prompt_prefix (str): Text prefix containing few-shot examples.
    """
    device = hp.device 
    print(f"Starting Qwen-VL inference: type='{infer_type}', dataset='{dataset.__class__.__name__}'")

    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    try:
        all_data_loader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
        print(f"DataLoader created with {len(all_data_loader)} batches.")
    except Exception as e:
        logger.error(f"Failed to create DataLoader: {e}", exc_info=True, extra={}); return


    final_query_template = (
         "Classify\n Caption:\"{caption}\"\n"
         "Is this sarcastic?"
    )

    with torch.no_grad():
        data_iterator = tqdm(all_data_loader, desc=f"Qwen-VL Infer ({infer_type}) on {dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            # Extract data - NEED IMAGE PATH 
            try:
                # Use the collated batch structure (batch_size=1)
                # collate returns: texts, images(PIL), labels, image_ids, image_paths
                current_caption = batch[0][0]
                current_label = int(batch[2][0])
                image_id = batch[3][0]
                current_image_path = batch[4][0] 

                if not isinstance(current_image_path, str) or not os.path.exists(current_image_path):
                     raise FileNotFoundError(f"Image path missing or invalid: {current_image_path}")
                if not isinstance(current_caption, str):
                     raise TypeError("Invalid caption data type")

            except (IndexError, TypeError, FileNotFoundError) as e:
                logger.error(f"Skipping batch {batch_idx}: Error extracting/validating data - {e}.", exc_info=True, extra={})
                continue
            except Exception as e: # Catch other unexpected errors
                logger.error(f"Skipping batch {batch_idx}: Unexpected error processing batch - {e}.", exc_info=True, extra={})
                continue

            #Construct the SINGLE final prompt string with embedded image path 
            final_query_part = final_query_template.format(caption=current_caption)
            # Prepend the final image tag and query part
            full_prompt = mp.global_instruction + prebuilt_example_prompt_prefix + f"<img>{current_image_path}</img>\n" + final_query_part

            try:
                #Tokenize the full prompt (tokenizer handles <img> tags)
                # The tokenizer should handle image paths and create appropriate inputs
                inputs = tokenizer([full_prompt], return_tensors='pt')
                inputs = inputs.to(model.device)

                #Generate Output
                generate_ids = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=True,
                    eos_token_id=tokenizer.eos_token_id, # Important for stopping
                    pad_token_id=tokenizer.pad_token_id,
                    # num_beams=3 
                )

                # Decode only generated tokens
                generated_text = tokenizer.decode(
                    generate_ids[0, inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True # Skips EOS, PAD etc.
                ).strip()

                #Parse Output
                parsed_output = parse_sarcasm_output(generated_text)

            except Exception as e:
                logger.error(f"Error during Qwen-VL inference for image_id {image_id}: {e}", exc_info=True, extra={})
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

            log_entry = {
                "model": QWEN_VL_MODEL_ID.split('/')[-1],
                "infer_type": infer_type,
                "id": image_id,
                "image_path": current_image_path, 
                "pred_class": parsed_output["label"],
                "pred_label": prediction,
                "gt_label": current_label,
                "explanation": parsed_output.get("explanation", None),
                "raw_output": parsed_output["rephrase"]
            }
            results_log_list.append(log_entry)
            data_iterator.set_postfix({"acc": f"{correct_predictions/total_samples:.3f}"})

            # Breaking the loop if needed (use hp.items_to_process)
            if total_samples >= hp.items_to_process: break


    print(f"Qwen-VL inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        metrics_json_filename = f"{QWEN_VL_MODEL_ID.replace('/', '_')}_metrics.json" # Sanitize filename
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
            logger.error(f"Failed to write metrics/logs: {e}", exc_info=True, extra={})
    else:
        logger.warning("No samples processed, cannot calculate metrics.", extra={})


def generate_qwen_sarcasm_explanation():
    try:
        results = []
        base_prompt_template = """Context: The following image and caption pair is sarcastic.
                                Original Caption: "{}"
                                Sarcasm can arise when the Text means something different than the Image.
                                Provided Explanation for Sarcasm: "{}"
                                Task: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic. 
                                Focus on the contradiction between what the image shows and what the caption says."""


        model, tokenizer = get_qwen_vl_model_tokenizer()
        _, muse_dataset, _ = get_all_dataset(hp=hp)
        print("Qwen Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup (Model/Dataset Loading): {e}", exc_info=True, extra={})
        
    
    muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)

    with torch.no_grad():
        data_iterator = tqdm(muse_dataloader, desc=f"Qwen Infer on {muse_dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                if isinstance(batch, dict):
                    text = batch['text'][0]
                    label = int(batch['label'][0])
                    explanation = batch["explanation"][0]
                    image_id = batch.get('image_id', [image_id])[0]
                    image_path = batch.get("image_path", [None])[0]
                    if not image_path and image_id and hasattr(hp, 'muse_image_dir'):
                         image_path = os.path.join(hp.muse_image_dir, f"{image_id}.jpg")

                elif isinstance(batch, (list, tuple)):
                     if len(batch) < 6: raise IndexError("Batch tuple/list too short, missing required data.")
                     text = batch[0][0]
                     # image_pil = batch[1][0] # PIL image is not be needed if path is used
                     label = int(batch[2][0])
                     image_id = batch[3][0]
                     image_path = batch[4][0] # Get path from batch
                     explanation = batch[5][0] # Get explanation from batch
                else:
                     raise TypeError("Unexpected batch format")

                
                if not image_path or not isinstance(image_path, str):
                     raise ValueError(f"Invalid or missing image path for item {image_id}.")
                if not os.path.exists(image_path):
                     raise FileNotFoundError(f"Image path does not exist: {image_path}")

                base_prompt_text = base_prompt_template.format(text, explanation)
                # Qwen format: <img>path</img>\n{prompt}
                prompt = f"<img>{image_path}</img>\n{base_prompt_text}"

                inputs = tokenizer([prompt], return_tensors='pt')
                inputs = inputs.to(model.device)

                generation_params = {
                    "max_new_tokens": 50,
                    "do_sample": False,
                    "eos_token_id": tokenizer.eos_token_id,
                    "pad_token_id": tokenizer.pad_token_id
                }
                generation_output = model.generate(**inputs, **generation_params)

                input_token_length = inputs["input_ids"].shape[1]
                generated_ids = generation_output[0, input_token_length:]
                generated_explanation = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.qwen_vl_model,
                    "label": label,
                    "prompt": prompt,
                    "generated_explanation": generated_explanation
                }
                results.append(item_result)
                # if batch_idx == 5: break

            except FileNotFoundError as e:
                 logger.error(f"Skipping item {image_id}: Image file not found - {e}", extra={})
                 continue
            except ValueError as e:
                 logger.error(f"Skipping item {image_id}: Data validation error - {e}", extra={})
                 continue
            except Exception as e:
                # Log error and continue to the next item
                logger.error(f"Error during explanation generation for item {image_id}: {e}", exc_info=True, extra={})
                # Optionally append an error record
                # results.append({"image_id": image_id, "error": str(e)})
                continue # Continue processing next item
        
        return results


if __name__ == "__main__":
    print("Starting Qwen-VL Sarcasm Detection Pipeline...")

    try:
        model, tokenizer = get_qwen_vl_model_tokenizer()
        
        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {
            "MMSD2": mmsd_dataset,
            # "MuseDataset": muse_dataset,
            "SarcNet": sarcnet_dataset,
            
        }
        print("Qwen-VL Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup: {e}", exc_info=True, extra={})
        exit(1)

    for inf_type in hp.inference_type:
        print(f"\n===== Processing Inference Type: {inf_type} =====")

        num_samples = get_example_size(infer_type=inf_type)
        try:
            prebuilt_example_prompt_prefix = build_qwen_vl_few_shot_assets(
                hp=hp, mp=mp, num_samples=num_samples
            )
        except Exception as e:
             logger.error(f"Failed to build Qwen-VL few-shot assets for {inf_type}: {e}", exc_info=True, extra={})
             continue # Skip type if assets fail

        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={})
                 continue

            # Ensure the current_dataset items contain image paths needed by Qwen-VL
            run_qwen_vl_inference(
                model=model,
                tokenizer=tokenizer,
                dataset=current_dataset,
                hp=hp,
                mp=mp,
                infer_type=inf_type,
                prebuilt_example_prompt_prefix=prebuilt_example_prompt_prefix
            )

    print("\n==================== Qwen-VL Pipeline Finished ====================")
    """print("Generating Explanation with Qwen")
    result = generate_qwen_sarcasm_explanation()
    save_json(hp=hp, explanation_results=result, file_name="qwen_explanation.json")
    print(f"Completed Generating explanation for {len(result)} Image-text pair.")"""
