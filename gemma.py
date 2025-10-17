import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from params import HyperParams, ModelParams
import logging
import os 
import random
from PIL import Image
from tqdm import tqdm
from accelerate import Accelerator
import datetime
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
TARGET_RESOLUTION = (896, 896)


logger = setup_generic_logger(log_dir=hp.logs_dir)
if not isinstance(logger, logging.Logger):
     print("Warning: setup_generic_logger did not return Logger. Using basic.")
     logging.basicConfig(level=logging.INFO)
     logger = logging.getLogger(__name__)


AUTH_TOKEN = "hf_your_auth_token_here"  # Replace with your actual Hugging Face token

def get_model_processor():
    print(f"Loading model: {mp.gemma_27b}...")
    processor = AutoProcessor.from_pretrained(mp.gemma_27b, padding_side="left", use_fast=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        mp.gemma_27b,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=AUTH_TOKEN
    )
    acc = Accelerator()
    model, processor = acc.prepare(model, processor)
    return model, processor

model, processor = get_model_processor()


def _generate_label(messages, max_new_tokens=10):
    """
    Internal helper: run the Gemma3 model on a sequence of chat-like messages,
    return the decoded text (the predicted label).
    """
    try:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=False,
        ).to(mp.device)

        #debug 
        # if "pixel_values" in inputs:
        #     print("pixel_values.shape:", inputs.pixel_values.shape)
        # elif "images" in inputs:
        #     print("images.shape:", inputs.images.shape)
        # else:
        #     print("No image tensor found in inputs; keys are:", inputs.keys())

        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, cache_implementation="dynamic")
        return processor.decode(output_ids[0], skip_special_tokens=True).strip()
    except Exception as e:
        print(f"############ Error during {mp.gemma_27b} inference. Message: {e} ########################")
        

#Zero-Shot Classification
def classify_zero_shot(image_data: Image.Image, caption: str) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": mp.global_instruction}]},
        {"role": "user", "content": [
            {"type": "image", "image": image_data},
            {"type": "text", "text": f"{caption} Is this sarcastic? Response:"}
        ]}
    ]
    generated_output = _generate_label(messages)
    return parse_sarcasm_response(generated_output)

#One-Shot Classification
def classify_one_shot(image_data: Image.Image, caption: str,
                      example_image: Image.Image, example_caption: str, example_label: str) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": mp.global_instruction}]},
        # Demonstration
        {"role": "user", "content": [
            {"type": "image", "image": example_image},
            {"type": "text", "text": f"{example_caption} Is this sarcastic?"}
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": example_label}]},
        # Actual query
        {"role": "user", "content": [
            {"type": "image", "image": image_data},
            {"type": "text", "text": f"{caption} Is this sarcastic? Response:"}
        ]}
    ]
    generated_output = _generate_label(messages)
    return parse_sarcasm_response(generated_output)

# Few-Shot Classification
def classify_few_shot(image_data: Image.Image, caption: str,
                      shots: list[dict]) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": mp.global_instruction}]}
    ]
    for shot in shots:
        messages.append({"role": "user", "content": [
                {"type": "image", "image": shot['image_pil']},
                {"type": "text", "text": f"{shot['caption']} Is this sarcastic?"}
            ]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": shot["label"]}]})
        
    
    # resize image to make even
    messages.append({
        "role": "user", "content": [
            {"type": "image", "image": image_data},
            {"type": "text", "text": f"{caption} Is this sarcastic?"}
        ]
    })
    return _generate_label(messages)


def parse_sarcasm_response(raw: str):
    if not raw: return {"label": None, "rephrase": None}

    snippet = raw[raw.rfind("Response:") + len("Response:"):].strip()
    lines = [l.strip() for l in snippet.splitlines() if l.strip()]
    if not lines:
        return {"label": "No", "rephrase": str(raw)}
    first = lines[0]
    label = "Yes" if first.lower().startswith("yes") else "No" if first.lower().startswith("no") else None
    rephrase = " ".join(lines[1:]).strip() if len(lines) > 1 else None
    return {"label": label, "rephrase": rephrase}



def build_samples(num_samples: int):
    """
    List[dict]: A list of length num_samples, each dict containing:
        {
            "image_path": str,   # path to the image file
            "caption": str,      # the text caption
            "label": int         # 1 for sarcastic (Muse), 0 for not sarcastic (MMSD2)
        }
    Returns an empty list on error or if num_samples <= 0.
    """
    if num_samples <= 0:
        return []

    # sinc we are exceding context i.e. 1024
    num_samples = 2 if num_samples == 3 else num_samples
    # Load datasets
    try:
        muse_dataset = get_dataset(hp=hp, name="muse")
        mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
        if not muse_dataset:
            raise ValueError("Muse dataset is empty or missing")
        if not getattr(mmsd_dataset, "neg_idx", None):
            raise ValueError("MMSD2 dataset or its neg_idx is missing")
    except Exception as e:
        logger.error(f"Failed to load datasets: {e}", exc_info=True)
        return []

    samples = []
    used_muse = set()
    used_mmsd = set()

    while len(samples) < num_samples:
        # Positive (sarcastic) example from Muse
        # pick a unique index
        for _ in range(5):
            idx = random.randrange(len(muse_dataset))
            if idx not in used_muse:
                break
        used_muse.add(idx)

        try:
            item = muse_dataset[idx]
            caption = item["text"]
            label = "Yes."
            # resolve image path
            image_path = item.get("image_path")
            image_pil = item.get("image_data")
            # image_pil = image_pil.resize(TARGET_RESOLUTION, resample=Image.BILINEAR)
            
        except Exception as e:
            logger.warning(f"Skipping Muse sample {idx}: {e}")
        else:
            samples.append({"image_path": image_path, "caption": caption, "label": label, "image_pil": image_pil})
            if len(samples) >= num_samples:
                break

        # Negative (not sarcastic) example from MMSD2
        neg_choices = getattr(mmsd_dataset, "neg_idx")
        for _ in range(5):
            idx = random.choice(neg_choices)
            if idx not in used_mmsd:
                break
        used_mmsd.add(idx)

        try:
            item = mmsd_dataset[idx]
            caption = item["text"]
            label = "No."
            image_path = item.get("image_path")
            image_pil = item.get("image_data")
            # image_pil = image_pil.resize(TARGET_RESOLUTION, resample=Image.BILINEAR)
        except Exception as e:
            logger.warning(f"Skipping MMSD2 sample {idx}: {e}")
        else:
            samples.append({"image_path": image_path, "caption": caption, "label": label, "image_pil": image_pil })

    return samples[:num_samples] # safety 



def run_inference(dataset, infer_type):
    dataloader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
    data_iterator = tqdm(dataloader, desc=f"{mp.gemma_27b}Infer ({infer_type}) on {dataset.__class__.__name__}")
    num_samples = get_example_size(infer_type=infer_type)
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    for batch_idx, batch in enumerate(data_iterator):
        image_caption = batch[0][0]
        image_id = batch[3][0]
        image_pil = batch[1][0]
        current_label = int(batch[2][0])
        image_path = batch[4][0]
        
        try:
            example_data = build_samples(num_samples)
            if infer_type == "zero": 
                parsed_output = classify_zero_shot(image_data=image_pil, caption=image_caption)
            elif infer_type == "one": 
                assert len(example_data) == 1 , "Unexpected number of exmaple in One shot inference!!"
                example_data = example_data[0]
                parsed_output = classify_one_shot(image_data=image_pil, caption=image_caption, 
                                                  example_image=example_data["image_pil"], example_caption=example_data["caption"],
                                                  example_label=example_data["label"])
                
            elif infer_type == "few" :
                assert len(example_data) >= 2 , "Unexpected number of exmaple in Few shot inference!!"
                
                parsed_output = classify_few_shot(image_data=image_pil, caption=image_caption, shots=example_data)

            else:
                parsed_output = "" 
                print(f"{infer_type} not expected !!")

        except Exception as e:
                logger.error(f"Error during {mp.gemma_27b} inference for image_id {image_id}: {e}", exc_info=True, extra={})
                parsed_output = {'label': None, 'rephrase': str(e)}
        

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
            "model": mp.gemma_27b,
            "infer_type": infer_type,
            "id": image_id,
            "image_path": image_path, 
            "pred_class": parsed_output["label"],
            "pred_label": prediction,
            "gt_label": current_label,
            "explanation": parsed_output.get("explanation", None),
            "raw_output": parsed_output["rephrase"]
        }
        results_log_list.append(log_entry)
        data_iterator.set_postfix({"acc": f"{correct_predictions/total_samples:.3f}"})

        # Breaking the loop if needed (use hp.items_to_process)
        if batch_idx >= hp.items_to_process: break
    
    print(f"Gemma3-27 inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        metrics_json_filename = f"{mp.gemma_27b.replace('/', '_')}_metrics.json" # Sanitize filename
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
        
           

def parse_explanation(raw: str):
    if not raw or not isinstance(raw, str):
        return None
    marker = "Explanation:"
    idx = raw.find(marker)
    if idx == -1:
        return None
    # grab everything after the marker
    expl = raw[idx + len(marker):].strip()
    return expl if expl else None


def generate_gemma_sarcasm_explanation():
    try:
        results = []
        muse_dataset = get_dataset(hp=hp, name="muse")
        print(f"Muse Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup (Dataset Loading): {e}", exc_info=True, extra={})
        
    
    muse_dataloader, _ = get_dataloaders(dataset=muse_dataset, batch_size=1, val_size=0, shuffle=False)

    with torch.no_grad():
        data_iterator = tqdm(muse_dataloader, desc=f"{mp.gemma_27b} Infer on {muse_dataset.__class__.__name__}")
        for batch_idx, batch in enumerate(data_iterator):
            try:
                if isinstance(batch, dict):
                    text = batch['text'][0]
                    label = int(batch['label'][0])
                    explanation = batch["explanation"][0]
                    image_pil = batch["image_data"][0]
                    image_id = batch.get('image_id', [image_id])[0]
                    image_path = batch.get("image_path", [None])[0]
                    if not image_path and image_id and hasattr(hp, 'muse_image_dir'):
                         image_path = os.path.join(hp.muse_image_dir, f"{image_id}.jpg")

                elif isinstance(batch, (list, tuple)):
                     if len(batch) < 6: raise IndexError("Batch tuple/list too short, missing required data.")
                     text = batch[0][0]
                     image_pil = batch[1][0] 
                     label = int(batch[2][0])
                     image_id = batch[3][0]
                     image_path = batch[4][0] 
                     explanation = batch[5][0] # Get explanation from batch
                else:
                     raise TypeError("Unexpected batch format")

                
                if not image_path or not isinstance(image_path, str):
                     raise ValueError(f"Invalid or missing image path for item {image_id}.")
                if not os.path.exists(image_path):
                     raise FileNotFoundError(f"Image path does not exist: {image_path}")
                

                messages = [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "You are a sarcasm Explainer."
                                                    "Given image and caption pair is sarcastic."
                                                    "Task: Based on the image and the original caption, generate your own clear explanation for why this pair is sarcastic."
                                                    "Focus on the contradiction between what the image shows and what the caption says."
                                                    }
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_pil},
                            {"type": "text", "text": f"Caption:{text}\n Explanation:"}
                        ]
                    }
                ]   

                generated_output = _generate_label(messages, max_new_tokens=128)
                parsed_text = parse_explanation(generated_output)

                
                current_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                item_result = {
                    "datetime": current_datetime,
                    "image_id": image_id,
                    "model": mp.gemma_27b,
                    "label": label,
                    "prompt": f"Original Caption: \"{text}\" Provided Explanation for Sarcasm: \"{explanation}\"", #required to use existing explanation scorer
                    "generated_explanation": parsed_text,
                    "raw_generated_output":generated_output
                }
                results.append(item_result)

                if (batch_idx + 1) % 100 == 0:
                    save_json(hp=hp, explanation_results=results, file_name="gemma_explanation.json")
                    print(f"Saved {len(results)}")
                    results = [] 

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

        # ressidue any remaining results
        if results:
            save_json(hp=hp, explanation_results=results, file_name="gemma_explanation.json")
            results = []
        print(f"{mp.gemma_27b} Sarcasm Explanation generation completed. Total samples: {len(results)}")
    


if __name__ == "__main__":
    print("Starting Gemma3-27B Sarcasm Detection Pipeline...")
    try:
        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {"SarcNet": sarcnet_dataset} #{"MMSD2": mmsd_dataset, "SarcNet": sarcnet_dataset}
        print("Datasets loaded successfully.")

    except Exception as e:
        logger.error(f"Failed during initial setup: {e}", exc_info=True, extra={})
        exit(1)

    for inf_type in hp.inference_type:
        print(f"\n===== Processing Inference Type: {inf_type} =====")
        num_samples = get_example_size(infer_type=inf_type)
    
        for dataset_name, current_dataset in all_datasets.items():
            if not current_dataset:
                 logger.warning(f"Skipping dataset '{dataset_name}' as it was not loaded properly.", extra={})
                 continue
            if not inf_type == "few": run_inference(current_dataset, inf_type)
    
    #print("Generating Explanation with Gemma3")
    #generate_gemma_sarcasm_explanation()
    # save_json(hp=hp, explanation_results=result, file_name="gemma_explanation.json")
    # print(f"Completed Generating explanation for {len(result)} Image-text pair.")
