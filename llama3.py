from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
import torch
from params import HyperParams, ModelParams
import logging
import os 
import random
from PIL import Image
from tqdm import tqdm
# from accelerate import Accelerator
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


AUTH_TOKEN = "hf_your_auth_token_here"  # Replace with your actual Hugging Face token

def get_model_processor():
    print(f"Loading model: {mp.llama4_17b}...")
    processor = AutoProcessor.from_pretrained(mp.llama4_17b,  use_fast=True, token=AUTH_TOKEN)

    quant_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        mp.llama4_17b,
        trust_remote_code=True,
        quantization_config=quant_config,  
        device_map="auto",
        offload_folder="offload",
        torch_dtype=torch.bfloat16,
        token=AUTH_TOKEN
    )
    #acc = Accelerator(mixed_precision="fp16")
    #model, processor = acc.prepare(model, processor)
    return model, processor

print(f"Loading Model: {mp.llama4_17b}")
model, processor = get_model_processor()
print(f"Loading Model: {mp.llama4_17b} ==> Completed.")


def _generate_label(messages, max_new_tokens=16):
    inp = processor.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device) 

    out = model.generate(**inp, max_new_tokens=max_new_tokens)
    # strip prompt tokens before decoding
    gen = out[:, inp["input_ids"].shape[-1]:]
    return processor.batch_decode(gen)[0].strip()


def classify_zero_shot(image_data, caption):
    messages = [
        {"role":"system", "content":[{"type":"text","text": mp.global_instruction}]},
        {"role":"user", "content":[
            {"type":"image", "image": image_data},
            {"type":"text",  "text": f"{caption} Is this sarcastic?"}
        ]}
    ]
    # write a parsing logic 
    return _generate_label(messages)


def classify_one_shot(image_data, caption, example_image, example_caption, example_label):
    messages = [
        {"role":"system",    "content":[{"type":"text","text": mp.global_instruction}]},
        # Example
        {"role":"user",      "content":[
            {"type":"image","image": example_image},
            {"type":"text", "text": f"{example_caption} Is this sarcastic?"}
        ]},
        {"role":"assistant","content":[{"type":"text","text": example_label}]},
        # Query
        {"role":"user",      "content":[
            {"type":"image","image": image_data},
            {"type":"text", "text": f"{caption} Is this sarcastic?"}
        ]}
    ]
    return _generate_label(messages)




def classify_few_shot(image_data, caption, shots):
    messages = [
        {"role":"system","content":[{"type":"text","text": mp.global_instruction}]}
    ]
    for shot in shots:
        messages += [
            {"role":"user",      "content":[
                {"type":"image","image": shot["image_pil"]}, 
                {"type":"text", "text": f"{shot['caption']} Is this sarcastic?"}
            ]},
            {"role":"assistant","content":[{"type":"text","text": shot["label"]}]}
        ]
    messages.append({
        "role":"user","content":[
            {"type":"image","image": image_data},
            {"type":"text", "text": f"{caption} Is this sarcastic?"}
        ]
    })
    return _generate_label(messages)



def run_inference(dataset, infer_type):
    dataloader, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0, shuffle=False)
    data_iterator = tqdm(dataloader, desc=f"{mp.llama4_17b}Infer ({infer_type}) on {dataset.__class__.__name__}")
    num_samples = get_example_size(infer_type=infer_type)
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    results_log_list = []

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_iterator):
            if batch_idx >= 10: break
            image_caption = batch[0][0]
            image_id = batch[3][0]
            image_pil = batch[1][0]
            current_label = batch[2][0]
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
                    logger.error(f"Error during {mp.llama4_17b} inference for image_id {image_id}: {e}", exc_info=True, extra={})
                    parsed_output = {'label': None , 'rephrase': str(e)}
            
            print(f"Parsed output:\n{parsed_output}")
            continue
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
                "model": mp.llama4_17b,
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
    
    return 
    print(f"{mp.llama4_17b} inference completed: type='{infer_type}', dataset='{dataset.__class__.__name__}'. Total samples: {total_samples}")
    if total_samples > 0:
        accuracy = correct_predictions / total_samples
        print(f"Overall Accuracy: {accuracy:.4f} ({correct_predictions}/{total_samples})")

        metrics_json_filename = f"{mp.llama4_17b.replace('/', '_')}_metrics.json" # Sanitize filename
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

    return samples[:num_samples] # safety net

if __name__ == "__main__":
    print(f"Starting {mp.llama4_17b} Sarcasm Detection Pipeline...")
    try:
        mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)
        all_datasets = {"MMSD2": mmsd_dataset, "SarcNet": sarcnet_dataset}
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
            run_inference(current_dataset, inf_type)
