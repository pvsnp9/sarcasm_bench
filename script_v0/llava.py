from transformers import AutoProcessor, LlavaForConditionalGeneration
from utils import *
from params import *
from tqdm import tqdm


hp = HyperParams()
mp =ModelParams()
logger = setup_logger(log_dir=hp.logs_dir)


def get_llava_model_processor():
    model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf")
    processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    model.to(hp.device)
    model.eval()
    return model, processor


def build_llava_example(image_processor,mp, num_samples=3)->tuple:
    """
    Returns:
        example_prompts: prompt strings.
        example_images (list[Tensor]): List of processed images (with unsqueeze applied).
    """

    mmsd_dataset = get_dataset(hp=hp, name="mmsd2")
    muse_dataset = get_dataset(hp=hp, name="muse")

    example_prompts = ""
    example_images = []

    

    example_prompts_tup = (
            f"[INST]You are an assistant tasked to detect a sarcasm in the given image with provided text with it.\n",
            f"{mp.task_def}\n",
            f"{mp.instruction}\n",
            f"{mp.output_format}\n"
            f"The explanation is provided if the given image is sarcastic.\n",
            f"[/INST]"
        )
    example_prompts = "".join(example_prompts_tup)
    # zero shot example 
    if num_samples == 0: return example_prompts, example_images

    for i in range(num_samples):
        # Process positive examples (expected label 1)
        index = random.randint(0, len(muse_dataset) -1)
        sample = muse_dataset[index]
        text = sample["text"]
        image = sample["image_data"]
        label = sample["label"]
        explanation = sample["explanation"]

        assert label == 1, "Expected positive example with label 1"
        # processed_image = image_processor(image).unsqueeze(0)
        example_images.append(image)

        example_prompts += f"Example {i+1}:\n"
        example_prompts += f"User: <image> Text: {text}\nDoes the text-image pair contain sarcasm? Assistant: Yes;\n"
        example_prompts += f"Explnation: {explanation} \n\n"

        # Process negative examples (expected label 0)
        index = random.choice(mmsd_dataset.neg_idx)
        sample = mmsd_dataset[index]
        text = sample["text"]
        image = sample["image_data"]
        label = sample["label"]
        
        assert label == 0, "Expected negative example with label 0"
        # processed_image = image_processor(image).unsqueeze(0)
        example_images.append(image)
        example_prompts += f"User: <image> Text: {text}\nDoes the text-image pair contain sarcasm? Assistant: No;\n"

    return example_prompts, example_images



def run_llava_inference(model, processor, dataset, hp, mp, infer_type):
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []

    num_samples = get_example_size(infer_type=infer_type) 
    
    train_loaders, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0.1, shuffle=False)

    with torch.no_grad():
        for texts, images, labels, image_ids in tqdm(train_loaders, desc=f"Interring on {dataset.__class__.__name__} dataset"):
            
            example_prompts, example_images = build_llava_example(image_processor=processor, mp=mp, num_samples=num_samples)
            
            test_prompt = generate_test_prompt(text=texts[0])
            example_prompts += "Please detect sarcasm in the following image: \n"
            example_prompts += f"User: <image>{test_prompt}Assistant:"

            example_images.append(images[0])
            
            inputs = processor(images= example_images, text=example_prompts, return_tensors="pt").to(hp.device)

            generate_ids = model.generate(**inputs, max_new_tokens=3)
            prediction_text = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

            prediction_text = prediction_text.split("Assistant")[-1]
            #print(f"Predicted toeksns: {prediction_text}")
            # return
            model_name = mp.openflamingo_model.split('/')[-1]
            if "No" in prediction_text or "no" in prediction_text:
                prediction = 0
                logger.info("", extra={"model": model_name, "infer_type": infer_type,"id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})
            elif "Yes" in prediction_text or "yes" in prediction_text:
                prediction = 1
                # For sarcastic predictions, generate a non-sarcastic explanation
                explanation_prompt = test_prompt + "<image> Yes, Generate non-sarcastic version. Assistant: "
                explanation_input = processor(images=[example_images[-1]], text=explanation_prompt, return_tensors="pt").to(hp.device)

                generate_ids = model.generate(**explanation_input, max_new_tokens=20)
                prediction_exp = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                
                logger.info("", extra={"model": model_name, "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_exp})
            else:
                print("Prediction extraction did not work as expected.")
                prediction = 0  # Error indicator
                logger.info("", extra={"model": model_name, "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})

            # Get ground truth and update metrics
            ground_truth = int(labels[0])
            true_labels.append(ground_truth)
            predicted_labels.append(prediction)
            total_samples += 1
            if ground_truth == prediction:
                correct_predictions += 1

    
    metrics_file_name = f"{mp.llava_model.split('/')[-1]}.json"
    # compute metrices 
    write_metrics_to_json(true_labels=true_labels, predicted_labels=predicted_labels, 
                          total_samples=total_samples, correct_predictions= correct_predictions, 
                          hp=hp, dataset_name=dataset.__class__.__name__, file_name=metrics_file_name, infer_type=infer_type)
    # Print overall accuracy after processing all samples
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    print(f"Overall Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    model, processor = get_llava_model_processor()

    mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)

    for inf_type in hp.inference_type:
        print(f"Running {inf_type}")
        run_llava_inference(model=model, processor=processor, dataset=mmsd_dataset, hp=hp, mp=mp, infer_type=inf_type)
        # print(f"Running {inf_type} on sarcnet")
        # run_llava_inference(model=model, processor=processor, dataset=sarcnet_dataset, hp=hp, mp=mp, infer_type=inf_type)
        # print(f"Running {inf_type} on Musenet")
        # run_llava_inference(model=model, processor=processor, dataset=muse_dataset, hp=hp, mp=mp, infer_type=inf_type)
        