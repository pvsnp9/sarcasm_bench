import torch
from PIL import Image
import re
import os
import datetime
import random
from tqdm import tqdm
import logging 
from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration, BitsAndBytesConfig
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



INSTRUCTBLIP_MODEL_ID = getattr(mp, 'instructblip_model', "Salesforce/instructblip-flan-t5-xl")

LOAD_IN_8BIT = getattr(hp, 'load_in_8bit', False) # Default to False unless specified
USE_FLASH_ATTN = getattr(hp, 'use_flash_attn', False) # Default to False



def get_instructblip_model_processor():
    """Loads the InstructBLIP model and processor."""
    print(f"Loading InstructBLIP model: {INSTRUCTBLIP_MODEL_ID}...")
    try:
        processor = InstructBlipProcessor.from_pretrained(INSTRUCTBLIP_MODEL_ID)

        # Determine quantization config
        quantization_config = BitsAndBytesConfig(load_in_8bit=True) if LOAD_IN_8BIT else None

        model = InstructBlipForConditionalGeneration.from_pretrained(
            INSTRUCTBLIP_MODEL_ID,
            quantization_config=quantization_config, # None if not loading in 8bit
            torch_dtype=torch.float16, # Use float16 for efficiency
            device_map="auto",      # Distribute across available devices
            use_flash_attention_2=USE_FLASH_ATTN # Optional Flash Attention 2
        )
        model.eval() 
        print(f"InstructBLIP Model loaded. Device map: {model.hf_device_map}")

    except ImportError as e:
         if "flash_attn" in str(e) and USE_FLASH_ATTN:
              logger.error("Flash Attention 2 requested but not installed. Install with `pip install flash-attn --no-build-isolation`. Loading without Flash Attention.")
              # Retry loading without flash attention
              model = InstructBlipForConditionalGeneration.from_pretrained(
                 INSTRUCTBLIP_MODEL_ID,
                 quantization_config=quantization_config,
                 torch_dtype=torch.float16,
                 device_map="auto")
              model.eval()
              logger.info(f"InstructBLIP Model loaded (without Flash Attn). Device map: {model.hf_device_map}")

         else:
              logger.error(f"Failed to load InstructBLIP model or processor for {INSTRUCTBLIP_MODEL_ID}: {e}", exc_info=True, extra={})
              raise
    except Exception as e:
        logger.error(f"Failed to load InstructBLIP model or processor for {INSTRUCTBLIP_MODEL_ID}: {e}", exc_info=True, extra={})
        raise

    return model, processor


def build_instructblip_few_shot_assets(hp, mp, num_samples=3):
    """
    Builds the text prompt prefix containing few-shot examples ONCE for InstructBLIP.
    Does NOT handle images here, only text examples.

    Returns:
        str: example_prompt_prefix string. Returns "" if num_samples is 0.
    """
    if num_samples == 0:
        return ""

    print(f"Building InstructBLIP text example assets for {num_samples}-shot...")
    try:
        
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        muse_dataset = get_dataset(hp=hp, name="muse")
        # Validate datasets
        if not muse_dataset or len(muse_dataset) == 0: logger.error("MuseDataset required but missing/empty.", extra={}); return ""
        if not mmsd_dataset or not hasattr(mmsd_dataset, 'neg_idx') or len(mmsd_dataset.neg_idx) == 0: logger.error("MMSD2Dataset (neg_idx) required but missing/empty.", extra={}); return ""
    except Exception as e:
        logger.error(f"Failed to load datasets for few-shot examples: {e}", exc_info=True, extra={})
        return ""

    example_parts = []
    used_muse_indices = set()
    used_mmsd_neg_indices = set()

    # Define the text structure for each example within the prompt 
    # Use a clear instruction-following format.
    # Combine task_def and instruction into a consistent lead-in for each example.
    example_template = (
        "Example: \nCaption:\"{caption}\"\n\n Answer: {answer}"
    )

    for i in range(num_samples):
        # Get text for a positive (sarcastic) example from Muse
        attempts = 0; idx_pos = -1
        while attempts < 5: 
            idx_pos = random.randint(0, len(muse_dataset) - 1)
            if idx_pos not in used_muse_indices: break
            attempts += 1
        if idx_pos == -1: idx_pos = random.randint(0, len(muse_dataset) - 1)
        used_muse_indices.add(idx_pos)
        try:
            sample_pos = muse_dataset[idx_pos]
            text_pos = sample_pos["text"]
            explanation_pos = sample_pos.get("explanation", "Contradiction/irony.")
            if sample_pos.get("label", 1) != 1: logger.warning(f"Muse sample {idx_pos} label not 1.", extra={})
        except Exception as e: 
            logger.error(f"Error accessing Muse sample {idx_pos}: {e}", exc_info=True, extra={})
            continue

        # Format positive example text
        answer_pos = f"Yes. Explanation: {explanation_pos}"
        example_parts.append(example_template.format(caption=text_pos, answer=answer_pos))

        #Get text for a negative (non-sarcastic) example from MMSD2
        attempts = 0; idx_neg = -1
        if not mmsd_dataset.neg_idx: 
            logger.warning("No MMSD2 neg_idx.", extra={})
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
            if sample_neg.get("label", 0) != 0: logger.warning(f"MMSD2 neg sample {idx_neg} label not 0.", extra={})
        except Exception as e: 
            logger.error(f"Error accessing MMSD2 sample {idx_neg}: {e}", exc_info=True, extra={})
            continue

        # Format negative example text
        answer_neg = "No."
        example_parts.append(example_template.format(caption=text_neg, answer=answer_neg))

    # Combine example parts into a prefix string, separated by double newlines for clarity
    example_prompt_prefix = "\n\n".join(example_parts)
    if example_prompt_prefix:
        example_prompt_prefix += "\n\n" # Separator before final query

    print(f"Built InstructBLIP text example assets for {num_samples}-shot successfully.")
    return example_prompt_prefix



def parse_instructblip_output(generated_text):
    output = {
        "classification": "Error parsing output",
        "explanation": None,
        "raw_output": generated_text.strip()
    }
    processed_text = generated_text.strip().lower()

    if processed_text.startswith("yes"):
        output["classification"] = "Sarcastic"
        exp_match = re.search(r"explanation:(.*)", processed_text, re.IGNORECASE | re.DOTALL)
        if exp_match:
            output["explanation"] = exp_match.group(1).strip()
        else:
            explanation_part = processed_text[3:].strip().lstrip('., ')
            output["explanation"] = explanation_part if explanation_part else "Explanation not found after 'Yes'."
    elif processed_text.startswith("no"):
        output["classification"] = "Not Sarcastic"
    elif "sarcastic" in processed_text and "not" not in processed_text:
         output["classification"] = "Sarcastic (Inferred)"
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

def run_instructblip_inference(model, processor, dataset, hp, mp, infer_type, prebuilt_example_prompt_prefix):
    """
    Args:
        model: Loaded InstructBLIP model.
        processor: InstructBLIP processor.
        dataset: Dataset object.
        hp: HyperParams.
        mp: ModelParams.
        infer_type: 'zero-shot', 'one-shot', 'few-shot'.
        prebuilt_example_prompt_prefix (str): Text prefix containing few-shot examples.
    """
    logger.info(f"Starting InstructBLIP inference: type='{infer_type}', dataset='{dataset.__class__.__name__}'")

    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    try:
        all_data_loader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
        logger.info(f"DataLoader created with {len(all_data_loader)} batches.")
    except Exception as e:
        logger.error(f"Failed to create DataLoader: {e}", exc_info=True, extra={}); return


    final_query_template = (
         "Caption: \"{caption}\"\n\nIs this image-caption pair Sarcastic?" 
    )

    with torch.no_grad():
        data_iterator = tqdm(all_data_loader, desc=f"InstructBLIP Infer ({infer_type}) on {dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                # Extract data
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

            # Construct the SINGLE final prompt string
            final_query_part = final_query_template.format(caption=current_caption)
            full_prompt = f"{mp.global_instruction} \n###\n {prebuilt_example_prompt_prefix} \n{final_query_part}"

            try:
                # Process SINGLE image and the combined prompt
                # InstructBlipProcessor expects image first, then text
                inputs = processor(
                    images=current_image_pil,
                    text=full_prompt,
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=50
                ).to(model.device, dtype=torch.float16) 

                # Generate Output (Unified)
                # Use generate parameters suitable for Flan-T5 based models
                
                qformer_kwargs = {}
                if "qformer_input_ids" in inputs and inputs.qformer_input_ids is not None:
                    qformer_kwargs["qformer_input_ids"] = inputs.qformer_input_ids
                if "qformer_attention_mask" in inputs and inputs.qformer_attention_mask is not None:
                    qformer_kwargs["qformer_attention_mask"] = inputs.qformer_attention_mask


                generate_ids = model.generate(
                    pixel_values=inputs.pixel_values,
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **qformer_kwargs,
                    max_length=100, # Max length of the *generated* sequence 
                    num_beams=3, 
                    do_sample=False, # Use greedy with beams or set to True for sampling
                    repetition_penalty=1.5,
                    length_penalty=1.0
                )

                # Decode and Parse Output
                # Decode the generated IDs. Processor handles decoding correctly.
                generated_text = processor.batch_decode(generate_ids, skip_special_tokens=True)[0].strip()

                parsed_output = parse_sarcasm_output(generated_text)

            except Exception as e:
                logger.error(f"Error during InstructBLIP inference for image_id {image_id}: {e}", exc_info=True, extra={})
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
                "model": INSTRUCTBLIP_MODEL_ID.split('/')[-1], 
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
            if batch_idx >= hp.items_to_process -1 : break


    # Final Metrics Calculation and Reporting
    print(f"InstructBLIP inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        metrics_json_filename = f"{INSTRUCTBLIP_MODEL_ID.split('/')[-1]}_metrics.json"
        try:
            # Use the function that also writes .log file
            write_metrics_to_json( # Ensure this is the correct function name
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


def generate_instructblip_sarcasm_explanation():
    results = []
    base_prompt_template = """Context: The following image and caption pair is sarcastic.
                                Original Caption: "{}"
                                Provided Explanation for Sarcasm: "{}"
                                \n Sarcasm can arise when the Text means something different than the Image.
                                Task: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic. Focus on the contradiction between what the image shows and what the caption says.
                                Generated Explanation:"""

    try:
        model, processor = get_instructblip_model_processor()
        muse_dataset = get_dataset(hp=hp, name="muse")
        muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)
    except Exception as e:
        print(f"Failed to create DataLoader: {e}")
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

                #Q-Former Inputs (CRITICAL FIX for InstructBLIP)
                qformer_kwargs = {}
                if "qformer_input_ids" in inputs and inputs.qformer_input_ids is not None:
                     qformer_kwargs["qformer_input_ids"] = inputs.qformer_input_ids
                if "qformer_attention_mask" in inputs and inputs.qformer_attention_mask is not None:
                     qformer_kwargs["qformer_attention_mask"] = inputs.qformer_attention_mask
                

                generation_params = {
                    "max_new_tokens": 150, # Length for explanation
                    "num_beams": 3,
                    "do_sample": False,
                    "repetition_penalty": 1.2
                }
                generation_output = model.generate(
                    pixel_values=inputs.pixel_values,
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **qformer_kwargs, 
                    **generation_params
                )

                generated_explanation_raw = processor.batch_decode(generation_output, skip_special_tokens=True)[0].strip()
                generated_explanation_parsed = generated_explanation_raw.strip()
                
                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
               
                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.instructblip_model,
                    "label": label,
                    "prompt": prompt,
                    "generated_explanation": generated_explanation_parsed,
                    "raw_generated_output": generated_explanation_raw 
                }
                results.append(item_result)
                # if batch_idx == 5: break


            except Exception as e:
                print(f"Error during explanation generation for item {image_id}: {e}")
                continue
    return results




if __name__ == "__main__":
    print("Starting InstructBLIP Sarcasm Detection Pipeline...")

    try:
        model, processor = get_instructblip_model_processor()
        # Device placement handled by device_map="auto"

        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {
            # "MuseDataset": muse_dataset,
            "SarcNet": sarcnet_dataset,
            "MMSD2": mmsd_dataset,
        }
        print("InstructBLIP Model and Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup: {e}", exc_info=True, extra={})
        exit(1)

    for inf_type in hp.inference_type:
        print(f"\n===== Processing Inference Type: {inf_type} =====")

        num_samples = get_example_size(infer_type=inf_type)
        try:
            # Build text-only example assets ONCE
            prebuilt_example_prompt_prefix = build_instructblip_few_shot_assets(
                hp=hp, mp=mp, num_samples=num_samples
            )
        except Exception as e:
             logger.error(f"Failed to build InstructBLIP few-shot assets for {inf_type}: {e}", exc_info=True, extra={})
             continue # Skip type if assets fail

        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 print(f"Skipping dataset '{dataset_name}' as it was not loaded properly.")
                 continue

            # Note: device argument removed as model uses device_map
            run_instructblip_inference(
                model=model,
                processor=processor,
                dataset=current_dataset,
                hp=hp,
                mp=mp,
                infer_type=inf_type,
                prebuilt_example_prompt_prefix=prebuilt_example_prompt_prefix
            )

    print("\n==================== InstructBLIP Pipeline Finished ====================")
    
    # print("\n==================== Starting InstructBLIP Explanation  ====================")
    # results = generate_instructblip_sarcasm_explanation()
    # save_json(hp=hp, explanation_results=results, file_name="instructblip2_explanation.json")
    # print("\n==================== Completed Generating Explanation ====================")