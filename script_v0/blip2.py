from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
from utils import *
from params import *
from tqdm import tqdm


hp = HyperParams()
mp =ModelParams()
logger = setup_logger(log_dir=hp.logs_dir)



def get_blip2_model_processor():
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b", load_in_8bit=True, device_map="auto", torch_dtype=torch.float16
    )
    return model, processor



def run_blip2_inference(model, processor, dataset, hp, mp, infer_type = "few_shots"):
    
    total_samples = 0
    correct_predictions = 0
    true_labels = []
    predicted_labels = []

    num_samples = get_example_size(infer_type=infer_type)
    
    train_loaders, _ = get_dataloaders(dataset=dataset, batch_size=1, val_size=0.1, shuffle=False)

    with torch.no_grad():
        for texts, images, labels, image_ids in tqdm(train_loaders, desc=f"Interring on {dataset.__class__.__name__} dataset"):
            example_prompts, example_images = build_example_prompts(hp=hp, model_params=mp, num_samples=num_samples)
            
            test_prompt = generate_test_prompt(text=texts[0])
            test_prompt += f"Text: {test_prompt}\n Question: Does the text-image pair contain sarcasm? Assistant: "
            
            example_prompts.append(test_prompt)
            
            example_images.append(images[0])
            
            inputs = processor(images= example_images, text=example_prompts, return_tensors="pt", padding=True,  truncation=True).to(hp.device)

            generate_ids = model.generate(**inputs, max_new_tokens=3)
            prediction_text = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            
            prediction_text = prediction_text.split("Assistant")[-1]

            # print(f"\n \n Predicted toeksns: {prediction_text}")
            
            model_name = mp.openflamingo_model.split('/')[-1]
            if "No" in prediction_text or "no" in prediction_text:
                prediction = 0
                logger.info("", extra={"model": model_name, "infer_type": infer_type,"id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})
            elif "Yes" in prediction_text or "yes" in prediction_text:
                prediction = 1
                # For sarcastic predictions, generate a non-sarcastic explanation
                explanation_prompt = test_prompt + "Yes, non-sarcastic version. Assistant: "

                explanation_input = processor(images=[example_images[-1]], text=[explanation_prompt], return_tensors="pt", padding=True,  truncation=True).to(hp.device)

                generate_ids = model.generate(**explanation_input, max_new_tokens=20)
                prediction_exp = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                
                logger.info("", extra={"model": model_name, "infer_type": infer_type, "id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_exp})
            else:
                print("Prediction extraction did not work as expected.")
                prediction = 0  # Error indicator
                logger.info("", extra={"model": model_name, "infer_type": infer_type,"id":image_ids[0], "pred": prediction, "gt": labels[0], "gtext": prediction_text})

            # Get ground truth and update metrics
            ground_truth = int(labels[0])
            true_labels.append(ground_truth)
            predicted_labels.append(prediction)
            total_samples += 1
            if ground_truth == prediction:
                correct_predictions += 1

    
    metrics_file_name = f"{mp.blip2_model.split('/')[-1]}.json"
    # compute metrices 
    write_metrics_to_json(true_labels=true_labels, predicted_labels=predicted_labels, 
                          total_samples=total_samples, correct_predictions= correct_predictions, 
                          hp=hp, dataset_name=dataset.__class__.__name__, file_name=metrics_file_name, infer_type=infer_type)
    # Print overall accuracy after processing all samples
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    print(f"Overall Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    model, processor = get_blip2_model_processor()

    mmsd_dataset, muse_dataset, sarcnet_dataset = get_all_dataset(hp=hp)




    for inf_type in hp.inference_type:
        print(f"Running: {inf_type} on MUSE")
        run_blip2_inference(model=model, processor=processor, dataset=muse_dataset, hp=hp, mp=mp, infer_type=inf_type)
        # print(f"Running: {inf_type} on SarcNet")
        # run_blip2_inference(model=model, processor=processor, dataset=sarcnet_dataset, hp=hp, mp=mp, infer_type=inf_type)
        print(f"Running: {inf_type} on MMSD")
        run_blip2_inference(model=model, processor=processor, dataset=mmsd_dataset, hp=hp, mp=mp, infer_type=inf_type)