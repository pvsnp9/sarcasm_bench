import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import random

class MMSD2Dataset(Dataset):
    def __init__(self, params, transform =  None):
        """
        Args:
            params: An instance of Params containing directory paths.
            transform: Optional torchvision transforms to apply to the image.
        """
        self.params = params
        self.transform = transform
        self.data = []
        
        # Directory that contains JSON files
        json_dir = self.params.mmsd2_text_json
        
        # List of JSON filenames 
        json_files = self.params.mmsd2_json_files
        
        # Combine all JSON files
        for json_file in json_files:
            json_path = os.path.join(json_dir, json_file)
            if os.path.exists(json_path):
                with open(json_path, "r") as f:
                    json_data = json.load(f)
                    self.data.extend(json_data)
            else:
                print(f"Warning: {json_path} not found!")
                
        # Store indices of positive and negative classes
        self.pos_idx = [i for i, item in enumerate(self.data) if item["label"] == 1]
        self.neg_idx = [i for i, item in enumerate(self.data) if item["label"] == 0]
                
    def __len__(self) -> int:
        return len(self.data)
        
    def __getitem__(self, idx) -> dict:
        # Get the sample data from the combined JSON
        sample = self.data[idx]
        image_id = sample["image_id"]
        text = sample["text"]
        label = sample["label"]
        
        # Build the image path based on image_id
        image_path = os.path.join(self.params.mmsd2_image_dir, f"{image_id}.jpg")
        image = Image.open(image_path).convert("RGB")
        
        # Apply transform if provided
        if self.transform:
            image = self.transform(image)
        
        return {
            "image_id": image_id,
            "image_data": image,
            "text": text,
            "label": label,
            "image_path": image_path
        }

    @staticmethod
    def collate_func(batch):
        if not len(batch): 
            return {} 
        images = [item['image_data'] for item in batch]
        texts = [item['text'] for item in batch]
        labels = [item['label'] for item in batch]
        image_ids = [item['image_id'] for item in batch]
        image_paths = [item['image_path'] for item in batch]
        
        # Return the collated batch as a dictionary
        return texts, images, labels, image_ids, image_paths

# if __name__ == "__main__":
#     from params import HyperParams

#     params = HyperParams()
#     dataset = MMSD2Dataset(params)
#     sample = dataset[0]
#     pos_sample = dataset[random.choice(dataset.pos_idx)]
#     neg_sample = dataset[random.choice(dataset.neg_idx)]
#     print(pos_sample, neg_sample)
#     print(f"Pos: {dataset.pos_count}, Neg: {dataset.neg_count}")
#     print("Image ID:", sample["image_id"])
#     print("Text:", sample["text"])
#     print("Label:", sample["label"])