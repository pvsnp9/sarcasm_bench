import os
import csv
import torch
from PIL import Image
from torch.utils.data import Dataset

class SarcNetDataset(Dataset):
    def __init__(self, params, transform=None):
        """
        Args:
            params: An object with sarcnet parameters.
            transform: Optional transform to apply to the images.
        """
        self.params = params
        self.transform = transform
        self.data = []
        
        # Iterate through each CSV file listed in params
        for csv_file in self.params.sarcnet_csv_files:
            csv_path = os.path.join(self.params.sarcnet_data_dr, csv_file)
            if os.path.exists(csv_path):
                with open(csv_path, newline='', encoding='utf-8', errors='replace') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        # Map the CSV fields to our desired keys
                        sample = {
                            "text": row["Text"],
                            "image_id": row["Imagepath"],
                            "label": row["Multi_label"]
                        }
                        self.data.append(sample)
            else:
                print(f"Warning: {csv_path} not found!")
        
        # Store indices of positive and negative classes
        # Assuming label "1" is positive, and any other value is negative.
        self.pos_idx = [i for i, item in enumerate(self.data) if int(item["label"]) == 1]
        self.neg_idx = [i for i, item in enumerate(self.data) if int(item["label"]) != 1]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        image_id = sample["image_id"]
        text = sample["text"]
        label = sample["label"]
        
        # Build the full path for the image file
        image_path = os.path.join(self.params.sarcnet_image_dr, image_id)
        image = Image.open(image_path).convert('RGB') 
        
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
#     dataset = SarcNetDataset(params)
#     import random
#     if dataset.pos_idx:
#         pos_sample = dataset[random.choice(dataset.pos_idx)]
#         print("Positive sample:", pos_sample)
#     if dataset.neg_idx:
#         neg_sample = dataset[random.choice(dataset.neg_idx)]
#         print("Negative sample:", neg_sample)
    
#     # Print indices counts for verification:
#     print(f"Total positive indices: {len(dataset.pos_idx)}")
#     print(f"Total negative indices: {len(dataset.neg_idx)}")
