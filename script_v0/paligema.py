from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from huggingface_hub import HfApi

from utils import *
from params import *
from tqdm import tqdm

hp = HyperParams()
mp = ModelParams()

logger = setup_logger(log_dir=hp.logs_dir)


def get_paligemma_model_processor():
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        mp.paligemma_model,
        use_auth_token="hf_your_auth_token_here"  # Replace with your actual Hugging Face token
    )
    processor = AutoProcessor.from_pretrained(
        mp.paligemma_model,
        use_auth_token="hf_your_auth_token_here"  # Replace with your actual Hugging Face token
    )

    model.to(hp.device)
    
    return model, processor


def build_paligemma_example_prompts(hp, model_params, num_samples=3):
    example_prompts = []
    example_images = []

    if num_samples == 0: return example_prompts, example_images

    # Retrieve the dataset using your existing helper function.
    mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
    muse_dataset = get_dataset(hp=hp, name="muse")
    
    # Define prompt parts from model_params (or set defaults)
    task_def = model_params.task_def
    instruction = model_params.instruction
    
    # Check if dataset has negative indices.
    if hasattr(mmsd_dataset, "neg_idx") and mmsd_dataset.neg_idx:
        for _ in range(num_samples):
            index = random.choice(mmsd_dataset.neg_idx)
            sample = mmsd_dataset[index]
            text = sample["text"]
            image = sample["image_data"]
            label = sample["label"]
            # Ensure label is 0
            assert int(label) == 0, "Expected a non-sarcastic example (label 0)"
            example_images.append(image)
            example_prompts.append(
                f"<image>{task_def}{instruction}Text: \"{text}\". Question: Does the text-image pair contain sarcasm? Label: No, The provided text is the non-sarcastic version"
            )
    else:
        # If negative samples are not available (e.g., in "muse"), simply skip.
        print("No negative samples available for this dataset; skipping negative examples.")

    # Process positive examples (sarcastic examples or the only class in 'muse')
    for _ in range(num_samples):
        index = random.randint(0, len(muse_dataset) -1)
        sample = muse_dataset[index]
        text = sample["text"]
        image = sample["image_data"]
        label = sample["label"]
        # For positive examples, we check if there's an 'explanation' field.
        explanation = sample.get("explanation", "")
        assert int(label) == 1, "Expected a sarcastic example (label 1)"
        example_images.append(image)
        example_prompts.append(
            f"<image>{task_def}{instruction}Text: \"{text}\". Question: Does the text-image pair contain sarcasm? Label: Yes, Annotated explanation, the ground truth explanation for the sarcasm in a post: \"{explanation}\";"
        )
    
    return example_prompts, example_images


def run_paligemma_inference(model, processor, dataset, hp, mp, infer_type):
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []

    num_samples = get_example_size(infer_type=infer_type) 
    
    train_loaders, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0.1, shuffle=False)

    with torch.no_grad():
        for texts, images, labels, image_ids in tqdm(train_loaders, desc=f"Interring on {dataset.__class__.__name__} dataset"):
            
            example_prompts, example_images = build_paligemma_example_prompts(hp=hp, model_params=mp, num_samples=num_samples)
            
            test_prompt = generate_test_prompt(text=texts[0])
            test_prompt += f"<image> Text: {test_prompt}\n Question: Does the text-image pair contain sarcasm? Label:"

            example_prompts.append(test_prompt)
            example_images.append(images[0])
            # print(f"\n\nPormpt: {example_prompts}\n")
            
            inputs = processor(images= example_images, text=example_prompts, return_tensors="pt").to(hp.device)

            output = model.generate(**inputs, max_new_tokens=3)
            prediction_text = processor.decode(output[0], skip_special_tokens=True)[inputs.input_ids.shape[1]:]
            prediction_text = prediction_text.split("Label:")[-1].strip()
            # return
            model_name = mp.openflamingo_model.split('/')[-1]
            if "No" in prediction_text or "no" in prediction_text:
                prediction = 0
                logger.info("", extra={"model": model_name, "infer_type": infer_type,"id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})
            elif "Yes" in prediction_text or "yes" in prediction_text:
                prediction = 1
                # For sarcastic predictions, generate a non-sarcastic explanation
                explanation_prompt = test_prompt + "Yes, Generate non-sarcastic version. Assistant: "

                explanation_input = processor(images=[example_images[-1]], text=[explanation_prompt], return_tensors="pt").to(hp.device)

                exp_output = model.generate(**explanation_input, max_new_tokens=20)
                exp_prediction_exp = processor.decode(exp_output[0], skip_special_tokens=True)[inputs.input_ids.shape[1]:]
                
                logger.info("", extra={"model": model_name, "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": exp_prediction_exp})
            else:
                prediction = 0  # Error indicator
                logger.info("", extra={"model": model_name, "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})

            # Get ground truth and update metrics
            ground_truth = int(labels[0])
            true_labels.append(ground_truth)
            predicted_labels.append(prediction)
            total_samples += 1
            if ground_truth == prediction:
                correct_predictions += 1

    
    metrics_file_name = f"{mp.paligemma_model.split('/')[-1]}.json"
    # compute metrices 
    write_metrics_to_json(true_labels=true_labels, predicted_labels=predicted_labels, 
                          total_samples=total_samples, correct_predictions= correct_predictions, 
                          hp=hp, dataset_name=dataset.__class__.__name__, file_name=metrics_file_name, infer_type=infer_type)
    # Print overall accuracy after processing all samples
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    print(f"Overall Accuracy: {accuracy:.4f}")



if __name__ == "__main__":

    model, processor = get_paligemma_model_processor()
    mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)

    for inf_type in hp.inference_type:
        print(f"Running: {inf_type} on MUSE")
        run_paligemma_inference(model=model, processor=processor, dataset=muse_dataset, hp=hp, mp=mp, infer_type=inf_type)
        print(f"Running: {inf_type} on SarcNet")
        run_paligemma_inference(model=model, processor=processor, dataset=sarcnet_dataset, hp=hp, mp=mp, infer_type=inf_type)
        #print(f"Running: {inf_type} on MMSD")
        #run_paligemma_inference(model=model, processor=processor, dataset=mmsd_dataset, hp=hp, mp=mp, infer_type=inf_type)
        