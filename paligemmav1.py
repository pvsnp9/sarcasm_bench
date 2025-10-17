import torch
from PIL import Image
import requests
import re
import os
import datetime
import random
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
from accelerate import Accelerator
from tqdm import tqdm
from params import HyperParams, ModelParams
from utils import (
    setup_generic_logger,
    get_dataset,
    get_all_dataset,
    get_dataloaders,
    write_metrics_to_json,
    get_example_size,
    save_json
)



# Initialization
hp = HyperParams()
mp = ModelParams()
# Use your generic logger setup function
logger = setup_generic_logger(log_dir=hp.logs_dir)



MODEL_ID = mp.paligemma_model
AUTH_TOKEN = "hf_your_auth_token_here"  # Replace with your actual Hugging Face token

#  Model Loading 
def get_paligemma_model_processor():
    """Loads the PaliGemma model and processor."""
    print(f"Loading PaliGemma model: {MODEL_ID}...")
    accelerator = Accelerator()

    try:
        # PaliGemma might use bfloat16 by default if available
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16, # Or torch.float16
            revision="bfloat16", # Or "float16" if using that dtype
            use_auth_token=AUTH_TOKEN, 
            device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            use_auth_token=AUTH_TOKEN 
        )
    except Exception as e:
        logger.error(f"Failed to load model or processor for {MODEL_ID}: {e}", exc_info=True, extra={})
        raise

    
    model.eval()
    
    print(f"PaliGemma Model loaded. Device map: {model.hf_device_map}")
    return model, processor, hp.device 




def build_paligemma_few_shot_assets(hp, mp, num_samples=3):
    if num_samples == 0:
        return [], []

    print(f"Building PaliGemma assets for {num_samples}-shot...")
    # Load datasets needed for examples *once*
    try:
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        muse_dataset = get_dataset(hp=hp, name="muse")
        if not muse_dataset or len(muse_dataset) == 0:
             logger.error("MuseDataset is required for positive examples but is missing or empty.", extra={})
             return [], []
        if not mmsd_dataset or not hasattr(mmsd_dataset, 'neg_idx') or len(mmsd_dataset.neg_idx) == 0:
             logger.error("MMSD2Dataset (with neg_idx) is required for negative examples but is missing or empty.", extra={})
             return [], []
    except Exception as e:
        logger.error(f"Failed to load datasets for few-shot examples: {e}", exc_info=True, extra={})
        return [], []

    example_prompt_segments = []
    example_images = []
    used_muse_indices = set()
    used_mmsd_neg_indices = set()

    
    example_instruction = (
        "Example: \nCaption: \"{caption}\"\n"
        "Is this sarcastic?"
    )
    # This format attempts to mimic common VQA/Captioning formats PaliGemma is good at

    for i in range(num_samples):
        # Process a positive (sarcastic) example from Muse
        attempts = 0
        idx_pos = -1
        while attempts < 5:
            idx_pos = random.randint(0, len(muse_dataset) - 1)
            if idx_pos not in used_muse_indices: break
            attempts += 1
        if idx_pos == -1: idx_pos = random.randint(0, len(muse_dataset) - 1)
        used_muse_indices.add(idx_pos)

        try:
            sample_pos = muse_dataset[idx_pos]
            text_pos = sample_pos["text"]
            image_pos = sample_pos["image_data"]
            explanation_pos = sample_pos.get("explanation", "Contradiction/irony present.")
            label_pos = sample_pos.get("label", 1)
            if label_pos != 1: logger.warning(f"Muse sample {idx_pos} has label {label_pos}, expected 1.", extra={})
        except Exception as e:
            logger.error(f"Error accessing Muse sample {idx_pos}: {e}", exc_info=True, extra={})
            continue

        if not isinstance(image_pos, Image.Image):
            logger.warning(f"Skipping invalid positive example image (Muse idx {idx_pos}).", extra={})
            continue

        example_images.append(image_pos)
        # Format the text segment for this positive example
        prompt_segment_pos = example_instruction.format(caption=text_pos)
        prompt_segment_pos += " Yes." # Add the label
    
        example_prompt_segments.append(prompt_segment_pos)


        #Process a negative (non-sarcastic) example from MMSD2
        attempts = 0
        idx_neg = -1
        if not mmsd_dataset.neg_idx:
             logger.warning("Cannot select negative example, MMSD2 neg_idx list is empty.", extra={})
             continue
        while attempts < 5:
             idx_neg = random.choice(mmsd_dataset.neg_idx)
             if idx_neg not in used_mmsd_neg_indices: break
             attempts += 1
        if idx_neg == -1: idx_neg = random.choice(mmsd_dataset.neg_idx)
        used_mmsd_neg_indices.add(idx_neg)

        try:
            sample_neg = mmsd_dataset[idx_neg]
            text_neg = sample_neg["text"]
            image_neg = sample_neg["image_data"]
            label_neg = sample_neg.get("label", 0)
            if label_neg != 0: logger.warning(f"MMSD2 neg sample {idx_neg} has label {label_neg}, expected 0.", extra={})
        except Exception as e:
             logger.error(f"Error accessing MMSD2 sample {idx_neg}: {e}", exc_info=True, extra={})
             continue

        if not isinstance(image_neg, Image.Image):
            logger.warning(f"Skipping invalid negative example image (MMSD idx {idx_neg}).", extra={})
            continue

        example_images.append(image_neg)
        # Format the text segment for this negative example
        prompt_segment_neg = example_instruction.format(caption=text_neg)
        prompt_segment_neg += " No." # Add the label (no explanation needed)
        example_prompt_segments.append(prompt_segment_neg)

    print(f"Built PaliGemma assets for {num_samples}-shot successfully ({len(example_images)} images, {len(example_prompt_segments)} segments).")
    
    return example_prompt_segments, example_images


# Output Parsing (Simplified for Yes/No first)
def parse_paligemma_output(generated_text):
    """
    Parses the PaliGemma output, focusing primarily on Yes/No classification first.
    Adapts based on the potentially shorter/direct answers PaliGemma might give.
    """
    output = {
        "classification": "Error parsing output",
        "explanation": None,
        "new_caption": None,
        "raw_output": generated_text.strip()
    }
    processed_text = generated_text.strip().lower() 

    # Check for clear Yes/No at the beginning or standalone
    if processed_text.startswith("yes"):
        output["classification"] = "Sarcastic"
        # Attempt to extract explanation if present (might follow "yes")
        exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
        if exp_match:
            output["explanation"] = exp_match.group(1).strip()
        else:
            # If 'yes' is standalone or followed by something else.
            output["explanation"] = "Explanation not explicitly provided after 'Yes'."
        # Non-sarcastic caption extraction could be added similarly if prompted for

    elif processed_text.startswith("no"):
        output["classification"] = "Not Sarcastic"

    # Add simple keyword check as fallback (less reliable)
    elif "sarcastic" in processed_text and "not" not in processed_text:
         output["classification"] = "Sarcastic (Inferred)"
         # Attempt extraction anyway
         exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
         if exp_match: output["explanation"] = exp_match.group(1).strip()

    elif "not sarcastic" in processed_text or "non-sarcastic" in processed_text:
         output["classification"] = "Not Sarcastic (Inferred)"

    return output



def parse_sarcasm_output(text: str):
    text = str.lower(text)
    if text.startswith("yes"):
        return {'label': "Yes", 'rephrase': text}
    else:
        return {'label': "No", 'rephrase': text}
    
# Unified Inference Function for PaliGemma
def run_paligemma_inference(model, processor, device, dataset, hp, mp, infer_type, prebuilt_examples):
    """
    Runs PaliGemma inference on a dataset using a unified prompt strategy.

    Args:
        model: Loaded PaliGemma model.
        processor: PaliGemma processor.
        device: Device ('cuda' or 'cpu') - may not be needed if device_map is used.
        dataset: Dataset object.
        hp: HyperParams.
        mp: ModelParams.
        infer_type: 'zero-shot', 'one-shot', 'few-shot'.
        prebuilt_examples (tuple): (example_prompt_segments: list[str], example_images: list[PIL.Image])
    """
    print(f"Starting PaliGemma inference: type='{infer_type}', dataset='{dataset.__class__.__name__}'")

    example_prompt_segments, example_images = prebuilt_examples
    num_example_pairs = len(example_prompt_segments)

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

    final_query_instruction = (
        "Classify:\n"
        "Caption: \"{caption}\"\n"
        "Is this sarcastic?"
    )

    with torch.no_grad():
        data_iterator = tqdm(all_data_loader, desc=f"PaliGemma Infer ({infer_type}) on {dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                # Extract data from batch
                if isinstance(batch, dict):
                    current_image = batch['image_data'][0]
                    current_caption = batch['text'][0]
                    current_label = int(batch['label'][0])
                    image_id = batch.get('image_id', [f'batch{batch_idx}_idx0'])[0]
                elif isinstance(batch, (list, tuple)): 
                    current_caption = batch[0][0]; current_image = batch[1][0]; current_label = int(batch[2][0])
                    image_id = batch[3][0] if len(batch) > 3 else f"batch{batch_idx}_idx0"
                else: raise TypeError("Unexpected batch format")

                if not isinstance(current_image, Image.Image) or not isinstance(current_caption, str):
                     raise TypeError("Invalid data types in batch")

            except Exception as e:
                logger.error(f"Skipping batch {batch_idx}: Error extracting data - {e}.", exc_info=True, extra={})
                continue

            # Construct the SINGLE prompt string
            prompt_parts = []
            # Interleave <image> token and corresponding text segment for examples
            for i in range(num_example_pairs):
                prompt_parts.append("<image>\n" + example_prompt_segments[i])
            # Add the final image token and query for the current item
            final_query_segment = final_query_instruction.format(caption=current_caption)
            prompt_parts.append("<image>\n" + final_query_segment) 

            full_prompt = "\n".join(prompt_parts) 
            full_prompt = f"{mp.global_instruction}\n {full_prompt}"
            # Combine example images with the current image
            all_images = example_images + [current_image]


            try:
                #  Process Inputs
                # Pass SINGLE prompt string, LIST of images
                inputs = processor(text=full_prompt, images=all_images, return_tensors="pt", padding=True).to(model.device) 

                # Generate Output 
                # Adjust max_new_tokens: start small for Yes/No, maybe increase later if adding explanation
                generate_ids = model.generate(
                    **inputs,
                    max_new_tokens=5, 
                    do_sample=False,
                )

                # Decode and Parse Output
                # Decode only the newly generated part
                generated_text = processor.decode(
                    generate_ids[0, inputs['input_ids'].shape[1]:], 
                    skip_special_tokens=True
                ).strip()

                parsed_output = parse_sarcasm_output(generated_text)

            except Exception as e:
                logger.error(f"Error during PaliGemma inference for image_id {image_id}: {e}", exc_info=True, extra={})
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
                "model": mp.paligemma_model.split('/')[-1], # Use PaliGemma model name
                "infer_type": infer_type,
                "id": image_id,
                "pred_class": parsed_output["label"],
                "pred_label": prediction,
                "gt_label": current_label,
                "explanation": parsed_output.get("explanation", None), 
                "raw_output": parsed_output["rephrase"]
            }
            results_log_list.append(log_entry)
            # Log to console via configured StreamHandler (if using two-handler setup)
            # logger.debug(f"ID: {image_id}, Pred: {prediction}, GT: {current_label}, Raw: {parsed_output['raw_output']}")
            data_iterator.set_postfix({"acc": f"{correct_predictions/total_samples:.3f}"})

            # Breaking the loop with desired sample from params 
            if batch_idx == hp.items_to_process: break


    # --- Final Metrics Calculation and Reporting ---
    print(f"PaliGemma inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        metrics_json_filename = f"{mp.paligemma_model.split('/')[-1]}_metrics.json"
        try:
            # Use the function that also writes .log file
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


# generating explanation 
def generate_sarcasm_explanation():
    try:
        results = []
        base_prompt_template = base_prompt_text = """Context: The following image and caption pair is sarcastic. 
        Original Caption: {} Provided Explanation for Sarcasm: {}. 
        Task: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic. 
        Focus on the contradiction between what the image shows and what the caption says."""


        model, processor, device = get_paligemma_model_processor()
        muse_dataset = get_dataset(hp=hp, name="muse")
        muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)
        print("PaliGemma Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup (Model/Dataset Loading): {e}", exc_info=True, extra={})
        
    
    

    with torch.no_grad():
        data_iterator = tqdm(muse_dataloader, desc=f"PaliGemma Infer on {muse_dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            if isinstance(batch, dict):
                image = batch['image_data'][0]
                text = batch['text'][0]
                label = int(batch['label'][0])
                explanation = batch["explanation"][0]
                image_id = batch.get('image_id', [f'batch{batch_idx}_idx0'])[0]
            elif isinstance(batch, (list, tuple)): 
                text = batch[0][0]; image = batch[1][0]; label = int(batch[2][0])
                explanation = batch[5][0]
                image_id = batch[3][0] if len(batch) > 3 else f"batch{batch_idx}_idx0"
            else: raise TypeError("Unexpected batch format")

            
            try:
                base_prompt_text = base_prompt_template.format(text, explanation) 
                prompt = f"<image>\n{base_prompt_text}"
                
                inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)

                generation_params = {
                    "max_new_tokens": 150,
                }

                # Generate the explanation
                with torch.inference_mode(): # Ensure no gradients are calculated
                    generation_output = model.generate(**inputs, **generation_params)

                # Decode the output
                # Determine the length of the input prompt tokens to exclude them from the output
                input_token_length = inputs["input_ids"].shape[1]
                # Slice the generated tokens to get only the new explanation part
                generated_ids = generation_output[0, input_token_length:]
                # Decode the generated token IDs into a string
                generated_explanation = processor.decode(generated_ids, skip_special_tokens=True).strip()

                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.paligemma_model,
                    "label": label,
                    "prompt": prompt,
                    "generated_explanation": generated_explanation
                }

                results.append(item_result)

            except Exception as e:
                print(f"Error during sarcasm explanation generation: {e}")
                # Return a user-friendly error message
                return f"Error generating explanation: {str(e)}"

        return results





# --- Main Execution Block ---
if __name__ == "__main__":
    print("Starting PaliGemma Sarcasm Detection Pipeline...")
    try:
        model, processor, device = get_paligemma_model_processor()
        # Load datasets needed for inference and examples
        # Ensure get_all_dataset provides datasets accessible later by get_dataset if needed
        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {
            "MMSD2": mmsd_dataset,
            # "MuseDataset": muse_dataset,
            "SarcNet": sarcnet_dataset,
            
        }
        print("PaliGemma Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup (Model/Dataset Loading): {e}", exc_info=True, extra={})
        exit(1)


    for inf_type in hp.inference_type: # e.g., ['zero-shot', 'one-shot', 'few-shot']
        print(f"\n===== Processing Inference Type: {inf_type} =====")

        num_samples = get_example_size(infer_type=inf_type)
        try:
            # Build assets ONCE for this inference type
            prebuilt_examples = build_paligemma_few_shot_assets(hp=hp, mp=mp, num_samples=num_samples)
        except Exception as e:
             logger.error(f"Failed to build PaliGemma few-shot assets for {inf_type}: {e}", exc_info=True, extra={})
             continue # Skip this type if assets fail


        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={})
                 continue

            run_paligemma_inference(
                model=model,
                processor=processor,
                device=device, # Pass device, processor might place tensors correctly
                dataset=current_dataset,
                hp=hp,
                mp=mp,
                infer_type=inf_type,
                prebuilt_examples=prebuilt_examples
            )

    print("\n==================== PaliGemma Pipeline Finished ====================")




    """print("Running Explanation Generation in MuseDataset")
    result = generate_sarcasm_explanation()
    save_json(hp, result, "paligemma_explanation.json")"""

