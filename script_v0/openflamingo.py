import os
from params import HyperParams, ModelParams
from utils import * 
from tqdm import tqdm

from open_flamingo import create_model_and_transforms
from huggingface_hub import hf_hub_download
import torch


hp = HyperParams()
mp =ModelParams()
logger = setup_logger(log_dir=hp.logs_dir)

def get_openflamingo_mode_proc_tokenizer():
    model, image_processor, tokenizer = create_model_and_transforms(
        clip_vision_encoder_path="ViT-L-14",
        clip_vision_encoder_pretrained="openai",
        lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b",
        tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
        cross_attn_every_n_layers=1,
        #cache_dir="PATH/TO/CACHE/DIR"  # Defaults to ~/.cache
    )

    checkpoint_path = hf_hub_download("openflamingo/OpenFlamingo-3B-vitl-mpt1b", "checkpoint.pt")
    model.load_state_dict(torch.load(checkpoint_path), strict=False)
    
    return model, image_processor, tokenizer


def build_openfl_example_prompts(image_processor, num_samples=2)->tuple:
    """
    Returns:
        example_prompts: prompt strings.
        example_images (list[Tensor]): List of processed images (with unsqueeze applied).
    """

    mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
    muse_dataset = get_dataset(hp=hp, name="muse")

    example_prompts = ""
    example_images = []

    # Process positive examples (expected label 1)
    for _ in range(num_samples):
        index = random.randint(0, len(muse_dataset) -1)
        sample = muse_dataset[index]
        text = sample["text"]
        image = sample["image_data"]
        label = sample["label"]
        explanation = sample["explanation"]

        assert label == 1, "Expected positive example with label 1"
        processed_image = image_processor(image).unsqueeze(0)
        example_images.append(processed_image)
        prompt = (
            f"Image: <image>,  Text: \"{text}\". "
            f"Question: Does the text-image pair contain sarcasm? Label: Yes;<|endofchunk|>"
        )
        example_prompts = f"{example_prompts}{prompt}"

    # Process negative examples (expected label 0)
    for _ in range(num_samples):
        index = random.choice(mmsd_dataset.neg_idx)
        sample = mmsd_dataset[index]
        text = sample["text"]
        image = sample["image_data"]
        label = sample["label"]
        
        assert label == 0, "Expected negative example with label 0"
        processed_image = image_processor(image).unsqueeze(0)
        example_images.append(processed_image)
        prompt = (
            f"Image: <image>,  Text: \"{text}\". "
            f"Question: Does the text-image pair contain sarcasm? Label: No;<|endofchunk|>"
        )
        example_prompts = f"{example_prompts}{prompt}"

    return example_prompts, example_images


def generate_decode(model, tokenizer, vision_x, prompt_test, device):
    lang_x = tokenizer(
        prompt_test,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)
    
    generated_text = model.generate(
        vision_x=vision_x,
        lang_x=lang_x["input_ids"],
        attention_mask=lang_x["attention_mask"],
        max_new_tokens=20,
        num_beams=3,
    )
    output_text = tokenizer.decode(generated_text[0].to('cpu'), skip_special_tokens=True)
    print(f"Output text: {output_text}\n\n")
    prediction_text = output_text.split('Label')[0].strip()
    print(f"Pred: {prediction_text}")
    return prediction_text


def run_openflamingo_inference(model, tokenizer, processor, dataset, hp, mp, infer_type="few_shots"):
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []
    
    num_samples = get_example_size(infer_type=infer_type)
    train_loaders, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0.1, shuffle=False)

    with torch.no_grad():
        for texts, images, labels, image_ids in tqdm(train_loaders, desc=f"Interring on {dataset.__class__.__name__} dataset"):
            example_prompts, example_images = build_openfl_example_prompts(image_processor=processor, num_samples=num_samples)
            
            # get train data 
            processed_image = processor(images[0]).unsqueeze(0)
            example_images.append(processed_image)
            
            test_prompt = f"Image: <image>, {generate_test_prompt(texts[0])}Question: Does the text-image pair contain sarcasm? Label:"
            example_prompts = f"{example_prompts}\n{test_prompt}"

            """batch_size x num_media x num_frames x channels x height x width. 
            In this case batch_size = 1, num_media = 3, num_frames = 1,
            channels = 3, height = 224, width = 224."""
            
            combined_tensor = torch.cat(example_images, dim=0)
            combined_images = combined_tensor.unsqueeze(1).unsqueeze(0).to(hp.device)  # shape: [1, T_img, 1, C, H, W]
            # print(f"S Comb T:{combined_tensor.size()}, Comb IM: {combined_images.size()}, Prompt:{len(example_prompts)}")
            # print(example_prompts)
            # return
            

            prediction_text = generate_decode(model=model, tokenizer=tokenizer, vision_x=combined_images, prompt_test=example_prompts, device=hp.device)

            if "No" in prediction_text or "no" in prediction_text:
                prediction = 0
                logger.info("", extra={"model": "OpenFlamingo", "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})
            elif "Yes" in prediction_text or "yes" in prediction_text:
                prediction = 1
                # For sarcastic predictions, generate a non-sarcastic explanation
                explanation_prompt = test_prompt + "Yes, non-sarcastic version:<|endofchunk|>"
                last_image = combined_images[:, -1, :].unsqueeze(0)
    
                generated_explanation = generate_decode(model=model, tokenizer=tokenizer, vision_x=last_image, prompt_test=[explanation_prompt], device=hp.device)
                logger.info("", extra={"model": "OpenFlamingo", "infer_type": infer_type,  "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": generated_explanation})
            else:
                print("Prediction extraction did not work as expected.")
                prediction = -1  # Error indicator
                logger.info("", extra={"model": "OpenFlamingo", "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})

            # Get ground truth and update metrics
            ground_truth = int(labels[0])
            true_labels.append(ground_truth)
            predicted_labels.append(prediction)
            total_samples += 1
            if ground_truth == prediction:
                correct_predictions += 1

    
    metrics_file_name = f"{mp.openflamingo_model.split('/')[-1]}.json"
    # compute metrices 
    write_metrics_to_json(true_labels=true_labels, predicted_labels=predicted_labels, 
                          total_samples=total_samples, correct_predictions= correct_predictions, 
                          hp=hp, dataset_name=dataset.__class__.__name__, file_name=metrics_file_name, infer_type=infer_type)
    # Print overall accuracy after processing all samples
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    print(f"Overall Accuracy: {accuracy:.4f}")



if __name__ == "__main__":

    model, processor, tokenizer = get_openflamingo_mode_proc_tokenizer()
    model.to(hp.device)
    tokenizer.padding_side = "left" 
    model.eval()

    mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)

    for inf_type in hp.inference_type:
        if inf_type == "few_shots":
            print(f"Running {inf_type}")
            run_openflamingo_inference(model=model, tokenizer=tokenizer, processor=processor, dataset=muse_dataset, hp=hp, mp=mp, infer_type=inf_type)
            print(f"Running {inf_type}")
            run_openflamingo_inference(model=model, tokenizer=tokenizer, processor=processor, dataset=mmsd_dataset, hp=hp, mp=mp, infer_type=inf_type)
            print(f"Running {inf_type}")
            run_openflamingo_inference(model=model, tokenizer=tokenizer, processor=processor, dataset=sarcnet_dataset, hp=hp, mp=mp, infer_type=inf_type)    