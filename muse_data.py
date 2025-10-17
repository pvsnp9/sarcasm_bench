import os
import csv
from PIL import Image
from torch.utils.data import Dataset
import torch

class MuseDataset(Dataset):
    def __init__(self, params, transform=None):
        """
        Args:
            params: An object with muse dataset parameters.
            transform: Optional transform to apply to the images.
        """
        self.params = params
        self.transform = transform
        self.data = []
        
        # Iterate through each TSV file listed in the parameters
        for tsv_file in self.params.muse_tsv_files:
            tsv_path = os.path.join(self.params.muse_data_dr, tsv_file)
            if os.path.exists(tsv_path):
                with open(tsv_path, newline='', encoding='utf-8', errors='replace') as f:
                    reader = csv.reader(f, delimiter='\t')
                    # If there is a header, uncomment the next line to skip it:
                    # next(reader, None)
                    for row in reader:
                        # Ensure the row has at least two columns
                        if len(row) < 2:
                            continue
                        image_id = row[0]
                        text = row[1]
                        # Label is always True for all samples
                        label = 1
                        sample = {
                            "image_id": image_id,
                            "text": str(text),
                            "label": label,
                            "explanation": str(row[2])
                        }
                        self.data.append(sample)
            else:
                print(f"Warning: {tsv_path} not found!")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        image_id = sample["image_id"]
        text = sample["text"]
        label = sample["label"]
        explanation = sample["explanation"]
        
        # Build the full path for the image file (assumed JPEG)
        image_path = os.path.join(self.params.muse_image_dir, f"{image_id}.jpg")
        image = Image.open(image_path).convert('RGB') 
        
        if self.transform:
            image = self.transform(image)
        
        return {
            "image_id": image_id,
            "image_data": image,
            "text": text,
            "label": label,
            "explanation": explanation,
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
        explanation = [item['explanation'] for item in batch]
        image_paths = [item['image_path'] for item in batch]
        
        # Return the collated batch as a dictionary
        return texts, images, labels, image_ids, image_paths, explanation


# if __name__ == "__main__":
#     from params import HyperParams

#     params = HyperParams()
#     dataset = MuseDataset(params)
    
#     print(len(dataset))
#     # Print the first sample to verify the dataset works as expected
#     sample = dataset[0]
#     print("Image ID:", sample["image_id"])
#     print("Text:", sample["text"])
#     print("Label:", sample["label"])
#     print("Explanation:", sample["explanation"])

