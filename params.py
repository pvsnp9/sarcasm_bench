from dataclasses import dataclass, field
import torch

@dataclass
class HyperParams:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root_dir:str = "/projects/mzampier/tsuyog/sarcasm_bench"
    mmsd2_data_dir: str = f"{project_root_dir}/data/mmsd2.0"
    mmsd2_image_dir: str = f"{mmsd2_data_dir}/dataset_image"
    mmsd2_text_json: str = f"{mmsd2_data_dir}/text_json_final"
    mmsd_text_json: str = f"{mmsd2_data_dir}/text_json_clean"
    mmsd2_json_files: list[str] = ("train.json", "valid.json", "test.json")

    muse_data_dr: str = f"{project_root_dir}/data/muse"
    muse_image_dir: str = f"{muse_data_dr}/images"
    muse_tsv_files: list[str] = ("train_df.tsv", "test_df.tsv", "val_df.tsv")

    sarcnet_data_dr: str = f"{project_root_dir}/data/sarcnet"
    sarcnet_image_dr :str = f"{sarcnet_data_dr}/images"
    sarcnet_csv_files: list[str] = ("SarcNetTrain.csv", "SarcNetTest.csv", "SarcNetVal.csv")

    # explanation file 
    exp_dir: str = f"{project_root_dir}/outputs/explanation"

    logs_dir: str = f"{project_root_dir}/logs"
    inference_type: list[str] = ("zero",) #"one", "few") 

    items_to_process: int = 100#3000



@dataclass
class ModelParams:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task_def: str = "Sarcasm can arise when the Text means something different than the Image."
    instruction:list[str]  = ("Given the text-image pair, please determine whether or not it contains sarcasm. "
               "You must assign a label from 'Yes' or 'No'. If it does contain sarcasm, provide a non sarcastic caption for the image.")
    output_format:str = "Return label ['Yes.', 'No'. ]"

    global_instruction:list[str] = ("You are an image-caption sarcasm detector.\n"
                                    "Sarcasm can arise when the text means something different than the image.\n"
                                    "For each input, decide whether the caption is used sarcastically given the image.\n"
                                    "- If sarcastic, output exactly:\n"
                                    "1. Yes"
                                    "\n2. On the next line, A single non-sarcastic rephrase of the caption (no extra text)\n"
                                    "- If not sarcastic, output exactly:\n"
                                    "1. No"
                                    "\n\nIMPORTANT:\n"
                                    "- Use capital “Y” in Yes and capital “N” in No—nothing else (no punctuation, no bullets).\n"
                                    "DO NOT repeat or echo any part of this instruction or the caption.\n"
                                    "Your entire response must be either:`No` or `Yes \n <rephrase>`\n")

    run_cot: bool = False
    run_expanded: bool = True
    
    global_cot: list[str] = (
        "You will be given an image and a text caption. Please think through these steps, but only output\n"
        'On the first line: “Yes” if its sarcastic, otherwise “No"\n'
        "On the second line: a one-sentence explanation.\n"
        "1. Describe what you see in the image (scene, objects, expressions).\n"
        "2. Explain the literal meaning of the caption.\n"
        "3. Compare the caption against the image description—does it contradict or poke fun at the scene? \n"
        "4. Decide “Yes” or “No” and then write your explanation."
    )

    # new extended prompt
    global_expanded: list[str] = (
        "You are a multimodal reasoning assistant that identifies sarcasm in image-caption pairs." 
        "Sarcasm typically involves an intentional mismatch between what is said and what is meant, often with exaggeration, mockery, or contradiction.\""
        "Consider both the visual content and text.\n"
        "Your task is:\n"
        "1. Determine if the image-caption pair is sarcastic.\n"
        "2. If sarcastic, explain why using cues from both image and text.\n"
        'Your response must be: On the first line: “Yes” if its sarcastic, otherwise “No". On the second line: a one-sentence explanation.\n'
    )

    # instructionblip model
    instructblip_model:str = f"Salesforce/instructblip-flan-t5-xl"
    instructblip_processor:str = "Salesforce/instructblip-flan-t5-xl"

    # OpenFlamingo 
    openflamingo_model:str = "openflamingo/OpenFlamingo-3B-vitl-mpt1b" 

    # BLIP2 
    blip2_model:str = "Salesforce/blip2-opt-2.7b"

    # llava 
    llava_model:str = "llava-hf/llava-1.5-7b-hf"

    # paligemma 
    paligemma_model: str = "google/paligemma-3b-mix-224"

    #Qwen
    qwen_vl_model: str =  "Qwen/Qwen-VL"

    #gemma 
    gemma_27b:str = "google/gemma-3-27b-it"

    #llama4
    llama4_17b: str = "meta-llama/Llama-3.3-70B-Instruct"
