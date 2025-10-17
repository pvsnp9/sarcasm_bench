import torch
from PIL import Image
import re
import random
from tqdm import tqdm
import logging
import datetime
from open_flamingo import create_model_and_transforms
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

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



# Model Loading
def get_openflamingo_model_processor_tokenizer():
    """Loads the OpenFlamingo model, image processor, and tokenizer."""
    # Use model IDs from ModelParams if available, otherwise default
    # lang_encoder_path = mp.lang_encoder_path if hasattr(mp, 'lang_encoder_path') else "anas-awadalla/mpt-1b-redpajama-200b"
    # tokenizer_path = mp.tokenizer_path if hasattr(mp, 'tokenizer_path') else "anas-awadalla/mpt-1b-redpajama-200b"
    # vision_encoder_path = mp.vision_encoder_path if hasattr(mp, 'vision_encoder_path') else "ViT-L-14"
    # vision_encoder_pretrained = mp.vision_encoder_pretrained if hasattr(mp, 'vision_encoder_pretrained') else "openai"
    # cross_attn_every_n_layers = mp.cross_attn_every_n_layers if hasattr(mp, 'cross_attn_every_n_layers') else 1
    # openflamingo_checkpoint = mp.openflamingo_checkpoint if hasattr(mp, 'openflamingo_checkpoint') else "openflamingo/OpenFlamingo-3B-vitl-mpt1b"
    # checkpoint_filename = mp.checkpoint_filename if hasattr(mp, 'checkpoint_filename') else "checkpoint.pt"

    # Using hardcoded values for now
    lang_encoder_path = "anas-awadalla/mpt-1b-redpajama-200b"
    tokenizer_path = "anas-awadalla/mpt-1b-redpajama-200b"
    vision_encoder_path="ViT-L-14"
    vision_encoder_pretrained="openai"
    cross_attn_every_n_layers=1
    openflamingo_checkpoint = "openflamingo/OpenFlamingo-3B-vitl-mpt1b"
    checkpoint_filename = "checkpoint.pt"


    print(f"Loading OpenFlamingo model components...")
    print(f" Lang Encoder: {lang_encoder_path}")
    print(f" Vision Encoder: {vision_encoder_path} ({vision_encoder_pretrained})")

    try:
        model, image_processor, tokenizer = create_model_and_transforms(
            clip_vision_encoder_path=vision_encoder_path,
            clip_vision_encoder_pretrained=vision_encoder_pretrained,
            lang_encoder_path=lang_encoder_path,
            tokenizer_path=tokenizer_path,
            cross_attn_every_n_layers=cross_attn_every_n_layers,
            # cache_dir="/projects/mzampier/HF_CACHE"
        )

        # Set padding side for generation
        tokenizer.padding_side = "left"
        

        print(f"Downloading checkpoint: {openflamingo_checkpoint}/{checkpoint_filename}")
        checkpoint_path = hf_hub_download(openflamingo_checkpoint, checkpoint_filename)
        print("Loading checkpoint state dict...")
        # Map location ensures model loads to CPU first if CUDA is not immediately available
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=False)
        print("Checkpoint loaded.")

    except Exception as e:
        logger.error(f"Failed to load OpenFlamingo model or components: {e}", exc_info=True)
        raise

    model.eval() # Set to evaluation mode
    print(f"OpenFlamingo model ready.")

    return model, image_processor, tokenizer

# --- Enhanced Few-Shot Asset Building (OpenFlamingo specific) ---
def build_openflamingo_few_shot_assets(hp, mp, image_processor, num_samples=3):
    """
    Returns:
        tuple: (example_prompt_prefix: str, example_image_tensors: list[torch.Tensor])
               Returns ("", []) if num_samples is 0 or if datasets are unavailable.
               Each tensor in the list is the output of image_processor(img).unsqueeze(0).
    """
    if num_samples == 0:
        return "", []

    print(f"Building OpenFlamingo assets for {num_samples}-shot...")
    try:
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        muse_dataset = get_dataset(hp=hp, name="muse")
        if not muse_dataset or len(muse_dataset) == 0:
             logger.error("MuseDataset required for positive examples missing/empty.", extra={}) 
             return "", []
        if not mmsd_dataset or not hasattr(mmsd_dataset, 'neg_idx') or len(mmsd_dataset.neg_idx) == 0:
             logger.error("MMSD2Dataset (neg_idx) required for negative examples missing/empty.", extra={})
             return "", []
    except Exception as e:
        logger.error(f"Failed to load datasets for few-shot examples: {e}", exc_info=True, extra={})
        return "", []

    example_prompt_parts = []
    example_image_tensors = []
    used_muse_indices = set()
    used_mmsd_neg_indices = set()

    example_instruction_template = (
        "Example:\nCaption: \"{caption}\"\n"
        "Is this image-caption pair sarcastic?"
        "Answer {answer}"
    )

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
            explanation_pos = sample_pos.get("explanation", "Contradiction/irony.")
            label_pos = sample_pos.get("label", 1)
            if label_pos != 1: logger.warning(f"Muse sample {idx_pos} label {label_pos}, expected 1.", extra={})
        except Exception as e:
            logger.error(f"Error accessing Muse sample {idx_pos}: {e}", exc_info=True, extra={})
            continue

        if not isinstance(image_pos, Image.Image):
            logger.warning(f"Skipping invalid positive example image (Muse idx {idx_pos}).", extra={})
            continue

        try:
            # Pre-process the image
            processed_image_pos = image_processor(image_pos).unsqueeze(0)
            example_image_tensors.append(processed_image_pos)
        except Exception as e:
             logger.error(f"Error processing positive example image (Muse idx {idx_pos}): {e}", exc_info=True, extra={})
             continue

        # Format the text segment for this positive example
        answer_pos = f"Yes."
        prompt_segment_pos = example_instruction_template.format(caption=text_pos, answer=answer_pos)
        example_prompt_parts.append(prompt_segment_pos)


        # Process a negative (non-sarcastic) example from MMSD2
        attempts = 0
        idx_neg = -1
        if not mmsd_dataset.neg_idx: logger.warning("No MMSD2 neg_idx.", extra={}); continue
        while attempts < 5:
             idx_neg = random.choice(mmsd_dataset.neg_idx);
             if idx_neg not in used_mmsd_neg_indices: break
             attempts += 1
        if idx_neg == -1: idx_neg = random.choice(mmsd_dataset.neg_idx)
        used_mmsd_neg_indices.add(idx_neg)

        try:
            sample_neg = mmsd_dataset[idx_neg]
            text_neg = sample_neg["text"]
            image_neg = sample_neg["image_data"]
            label_neg = sample_neg.get("label", 0)
            if label_neg != 0: logger.warning(f"MMSD2 neg sample {idx_neg} label {label_neg}, expected 0.", extra={})
        except Exception as e:
             logger.error(f"Error accessing MMSD2 sample {idx_neg}: {e}", exc_info=True, extra={})
             continue

        if not isinstance(image_neg, Image.Image):
             logger.warning(f"Skipping invalid negative example image (MMSD idx {idx_neg}).", extra={})
             continue

        try:
            # Pre-process the image
            processed_image_neg = image_processor(image_neg).unsqueeze(0)
            example_image_tensors.append(processed_image_neg)
        except Exception as e:
             logger.error(f"Error processing negative example image (MMSD idx {idx_neg}): {e}", exc_info=True, extra={})
             continue

        # Format the text segment for this negative example
        answer_neg = f"No." # Simple answer for non-sarcastic
        prompt_segment_neg = example_instruction_template.format(caption=text_neg, answer=answer_neg)
        example_prompt_parts.append(prompt_segment_neg)

    # Combine segments into the final prompt prefix
    # Interleave <image> and text, add <|endofchunk|>
    example_prompt_prefix = ""
    for segment in example_prompt_parts:
         example_prompt_prefix += "<image>" + segment + "<|endofchunk|>"

    print(f"Built OpenFlamingo assets for {num_samples}-shot successfully ({len(example_image_tensors)} images).")
    # Returns the single prefix string and the list of processed image TENSORS
    return example_prompt_prefix, example_image_tensors



def parse_openflamingo_output(generated_text):
    """
    Parses the OpenFlamingo output for classification and optional explanation.
    """
    output = {
        "classification": "Error parsing output",
        "explanation": None,
        "raw_output": generated_text.strip()
    }
    processed_text = generated_text.strip().lower()

    # Check for Yes/No at the start, case insensitive
    if processed_text.startswith("yes"):
        output["classification"] = "Sarcastic"
        # Attempt to extract explanation if present (e.g., following "Explanation:")
        exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
        if exp_match:
            output["explanation"] = exp_match.group(1).strip()
        else:
            # Check if explanation follows 'yes.' directly
            explanation_part = processed_text[3:].strip() # Get text after 'yes'
            if explanation_part.startswith('.') or explanation_part.startswith(','):
                 explanation_part = explanation_part[1:].strip()
            if explanation_part: # If there's something after 'yes'
                 output["explanation"] = explanation_part
            else:
                 output["explanation"] = "Explanation not found after 'Yes'."

    elif processed_text.startswith("no"):
        output["classification"] = "Not Sarcastic"

    # Fallback keywords (less reliable)
    elif "sarcastic" in processed_text and "not" not in processed_text:
         output["classification"] = "Sarcastic (Inferred)"
         exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
         if exp_match: output["explanation"] = exp_match.group(1).strip()

    elif "not sarcastic" in processed_text or "non-sarcastic" in processed_text:
         output["classification"] = "Not Sarcastic (Inferred)"

    return output




def parse_sarcasm_output(text: str):
    text = re.sub(r'^[^A-Za-z]+', '', text)
    text = str.lower(text)
    if text.startswith("yes"):
        return {'label': "Yes", 'rephrase': text}
    else:
        return {'label': "No", 'rephrase': text}

def run_openflamingo_inference(model, tokenizer, image_processor, dataset, hp, mp, infer_type, prebuilt_examples):
    """
    Args:
        model: Loaded OpenFlamingo model.
        tokenizer: OpenFlamingo tokenizer.
        image_processor: OpenFlamingo image processor.
        dataset: Dataset object.
        hp: HyperParams.
        mp: ModelParams.
        infer_type: 'zero-shot', 'one-shot', 'few-shot'.
        prebuilt_examples (tuple): (example_prompt_prefix: str, example_image_tensors: list[torch.Tensor])
    """
    device = hp.device 
    print(f"Starting OpenFlamingo inference: type='{infer_type}', dataset='{dataset.__class__.__name__}'")

    example_prompt_prefix, example_image_tensors = prebuilt_examples

    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    try:
        # Use val_size=0 to get all data in one loader if that's the intent
        all_data_loader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
        print(f"DataLoader created with {len(all_data_loader)} batches.")
    except Exception as e:
        logger.error(f"Failed to create DataLoader: {e}", exc_info=True, extra={})
        return

    #Define the instruction/query for the FINAL item
    final_query_template = (
        "Caption: \"{caption}\"\n"
        "Is this sarcastic? Answer"
    )

    with torch.no_grad():
        data_iterator = tqdm(all_data_loader, desc=f"OF Infer ({infer_type}) on {dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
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

                current_image_tensor = image_processor(current_image_pil).unsqueeze(0) # Shape [1, C, H, W]

            except Exception as e:
                logger.error(f"Skipping batch {batch_idx}: Error extracting/processing data - {e}.", exc_info=True, extra={})
                continue

            # Construct the SINGLE prompt string 
            final_query_segment = final_query_template.format(caption=current_caption)
            # Combine example prefix with the final query segment
            # The prefix already ends with <|endofchunk|> if examples exist
            full_prompt = f"{mp.global_instruction}\n{example_prompt_prefix} <image> {final_query_segment}"

            # Prepare `vision_x` tensor 
            # Combine example image tensors with the current image tensor
            all_image_tensors = example_image_tensors + [current_image_tensor]
            # Concatenate along a new dimension (num_media or T_img)
            vision_x = torch.cat(all_image_tensors, dim=0) # Shape [T_img, C, H, W]
            # Add Batch and Frame dimensions: [B, T_img, F, C, H, W]
            vision_x = vision_x.unsqueeze(0).unsqueeze(2) # Shape [1, T_img, 1, C, H, W]
            vision_x = vision_x.to(device) # Move to target device

            #Tokenize Text Prompt 
            # Tokenizer expects batch, so pass prompt in a list if tokenizer requires 
            lang_x = tokenizer(
                [full_prompt], 
                return_tensors="pt",
                padding="longest", 
                truncation=True,
                max_length=2048 
            ).to(device) 

            try:
                # Generate Output (Unified)
                generate_ids = model.generate(
                    vision_x=vision_x,
                    lang_x=lang_x["input_ids"],
                    attention_mask=lang_x["attention_mask"],
                    max_new_tokens=10,
                    num_beams=3, # As per your original code
                    # eos_token_id=tokenizer.eos_token_id,
                )

                # Decode Only Generated Tokens
                # Remove input tokens from the generated sequence
                generated_ids = generate_ids[:, lang_x["input_ids"].shape[1]:]
                generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

                # Parse Output
                parsed_output = parse_sarcasm_output(generated_text)

            except Exception as e:
                logger.error(f"Error during OpenFlamingo inference for image_id {image_id}: {e}", exc_info=True, extra={})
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

            # Log Detailed Results
            log_entry = {
                "model": mp.openflamingo_model.split('/')[-1],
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

            # Breaking the loop with desired sample from params 
            if batch_idx == hp.items_to_process: break


    #Final Metrics Calculation and Reporting
    print(f"OpenFlamingo inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        # Use consistent filename derivation if mp.openflamingo_model exists
        model_name_part = "OpenFlamingo-3B-vitl-mpt1b" 
        metrics_json_filename = f"{model_name_part}.json"
        
        try:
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


def generate_openflamingo_sarcasm_explanation():
    base_prompt_template = """Context: The following image and caption pair is sarcastic.
            Original Caption: "{}"
            Provided Explanation for Sarcasm: "{}"
            Sarcasm can arise when the Text means something different than the Image.
            Task: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic. Focus on the contradiction between what the image shows and what the caption says.
            Explanation:"""
    
    results = []
    try:
        model, image_processor, tokenizer = get_openflamingo_model_processor_tokenizer()
        model.to(hp.device)
        _, muse_dataset, _ = get_all_dataset(hp=hp)
        muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)
    except Exception as e:
        print(f"Failed during initial setup (Model/Dataset Loading): {e}") 
        return []
    
    with torch.no_grad():
        data_iterator = tqdm(muse_dataloader, desc=f"OpenFlamingo Explaining {muse_dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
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

                base_prompt_template = base_prompt_template.format(text, explanation)
                prompt = f"<image>{base_prompt_template}"


                # Process the single image into the required tensor format
                vision_x = image_processor(image).unsqueeze(0) # Shape [1, C, H, W]
                # Add Batch, T_img=1, Frames=1 dimensions: [B, T_img, F, C, H, W]
                vision_x = vision_x.unsqueeze(0).unsqueeze(2) # Shape [1, 1, 1, C, H, W]
                vision_x = vision_x.to(hp.device) # Move to target device


                lang_x = tokenizer(
                    [prompt], 
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=1024 
                ).to(hp.device) 

                
                generate_ids = model.generate(
                    vision_x=vision_x,
                    lang_x=lang_x["input_ids"],
                    attention_mask=lang_x["attention_mask"],
                    max_new_tokens=150, 
                    num_beams=3,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id
                )

                
                input_token_length = lang_x["input_ids"].shape[1]
                generated_ids = generate_ids[:, input_token_length:]
                generated_explanation = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

                
                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.openflamingo_model,
                    "label": label,
                    "prompt": prompt,
                    "generated_explanation": generated_explanation
                }
                results.append(item_result)

            except Exception as e:
                print(f"Error during explanation generation for item {image_id}: {e}")
                continue

        return results


if __name__ == "__main__":
    print("Starting OpenFlamingo Sarcasm Detection Pipeline...")

    try:
        model, image_processor, tokenizer = get_openflamingo_model_processor_tokenizer()
        # Move model to device specified in hp
        model.to(hp.device)
        print(f"Moved OpenFlamingo model to device: {hp.device}")

        # Load all datasets needed
        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {
            # "MuseDataset": muse_dataset,
            "MMSD2": mmsd_dataset,
            "SarcNet": sarcnet_dataset
        }

        print("OpenFlamingo Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup: {e}", exc_info=True, extra={})
        exit(1)


    for inf_type in hp.inference_type:
        print(f"\n===== Processing Inference Type: {inf_type} =====")

        num_samples = get_example_size(infer_type=inf_type)
        try:
            prebuilt_examples = build_openflamingo_few_shot_assets(
                hp=hp, mp=mp, image_processor=image_processor, num_samples=num_samples
            )
        except Exception as e:
             logger.error(f"Failed to build OpenFlamingo few-shot assets for {inf_type}: {e}", exc_info=True, extra={})
             continue 


        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={})
                 continue

            run_openflamingo_inference(
                model=model,
                tokenizer=tokenizer,
                image_processor=image_processor,
                dataset=current_dataset,
                hp=hp,
                mp=mp,
                infer_type=inf_type,
                prebuilt_examples=prebuilt_examples
            )

    print("\n==================== OpenFlamingo Pipeline Finished ====================")
    """print("\n==================== OpenFlamingo Explanation Generation ====================")
    results = generate_openflamingo_sarcasm_explanation()
    save_json(hp=hp, explanation_results=results, file_name="OpenFlamingo_explanation.json")
    print(f"\n==================== OpenFlamingo Explanation Generated for {len(results)} Imgae-text pairs ====================") """
