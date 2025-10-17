from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
import json
import torch
from PIL import Image
import requests
from params import HyperParams, ModelParams
from utils import * 
from tqdm import tqdm

hp = HyperParams()
mp =ModelParams()
logger = setup_logger(log_dir=hp.logs_dir)



def generate_and_decode(model, processor, inputs):
    """
    Generate model outputs with beam search and decode them into text.
    """
    outputs = model.generate(
        **inputs,
        do_sample=False,
        num_beams=3,
        max_length=256,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.5,
        length_penalty=1.0,
        temperature=1
    )
    decoded = processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()
    return decoded


def run_instruct_blip_inference(hp, mp, model, processor, dataset, infer_type):

    # Initialize evaluation metrics
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []

    train_loader, _ = get_dataloaders(dataset, batch_size=1, val_size=0.1, shuffle=False)

    num_samples = get_example_size(infer_type=infer_type)

    # Inference loop over test samples without gradient computation
    with torch.no_grad():
        for texts, images, labels, image_ids in tqdm(train_loader, desc="Evaluating"):
            # Build few-shot prompts using training examples
            example_prompts, example_images = build_example_prompts(hp=hp, model_params=mp, num_samples=num_samples)

            # Build test prompt using the test sample's text
            test_prompt = f"{generate_test_prompt(texts[0])}\nQuestion: Does the text-image pair contain sarcasm?"
            example_prompts.append(test_prompt)

            # Combine example images with the test image (test image appended last)
            test_image = images[0]
            combined_images = [*example_images, *test_image] if type(images) == "list" else [*example_images, *[test_image]]

            # Process the multimodal inputs using the processor
            inputs = processor(
                images=combined_images,
                text=example_prompts,
                return_tensors="pt",
                padding=True
            ).to(mp.device)

            # Generate output for the prompt
            generated_text = generate_and_decode(model=model, processor=processor, inputs=inputs)

            # Extract predicted label from generated text
            prediction_str = generated_text.split('Label')[-1].split(',')[0].strip()
            if "No" in prediction_str or "no" in prediction_str:
                prediction = 0
                logger.info("", extra={"model": "instructionBlip", "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": ""})
            elif "Yes" in prediction_str or "yes" in prediction_str:
                prediction = 1

                # For sarcastic predictions, generate a non-sarcastic explanation
                explanation_prompt = test_prompt + "Yes, Generate non-sarcastic version of text:"
                explanation_inputs = processor(
                    images=[combined_images[-1]],  # Only the test image
                    text=[explanation_prompt],      # Only the explanation prompt
                    return_tensors="pt",
                    padding=True
                ).to(hp.device)
                generated_explanation = generate_and_decode(model=model, processor=processor, inputs=explanation_inputs)
                logger.info("", extra={"model": "instructionBlip", "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": generated_explanation})
            else:
                print("Prediction extraction did not work as expected.")
                prediction = 0  # Error indicator

            # Get ground truth and update metrics
            ground_truth = int(labels[0])
            true_labels.append(ground_truth)
            predicted_labels.append(prediction)
            total_samples += 1
            if ground_truth == prediction:
                correct_predictions += 1

    
    metrics_file_name = f"{mp.instructblip_model.split('/')[-1]}.json"
    # compute metrices 
    write_metrics_to_json(true_labels=true_labels, predicted_labels=predicted_labels, 
                          total_samples=total_samples, correct_predictions= correct_predictions, 
                          hp=hp, dataset_name=dataset.__class__.__name__, file_name=metrics_file_name, infer_type=infer_type)
    # Print overall accuracy after processing all samples
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    print(f"Overall Accuracy: {accuracy:.4f}")


def get_instruct_model_processor():
    model = InstructBlipForConditionalGeneration.from_pretrained("Salesforce/instructblip-flan-t5-xl")
    processor = InstructBlipProcessor.from_pretrained("Salesforce/instructblip-flan-t5-xl")
    return model, processor





if __name__ == "__main__":

    model, processor = get_instruct_model_processor()
    model.to(hp.device)

    model.eval()

    mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)

    for inf_type in hp.inference_type:
        print(f"Running {inf_type}")
        #run_instruct_blip_inference(hp=hp, mp=mp, model=model, processor=processor, dataset=muse_dataset, infer_type=inf_type)
        print(f"Running {inf_type} on MMSD")
        run_instruct_blip_inference(hp=hp, mp=mp, model=model, processor=processor, dataset=mmsd_dataset, infer_type=inf_type)
        # print(f"Running {inf_type} on SarcNet")
        # run_instruct_blip_inference(hp=hp, mp=mp, model=model, processor=processor, dataset=sarcnet_dataset, infer_type=inf_type)
        
        

    # for inf_type in hp.inference_type:
    #     print(f"Running {inf_type}")
    #     run_instruct_blip_inference(hp=hp, mp=mp, model=model, processor=processor, dataset=sarcnet_dataset, infer_type=inf_type)