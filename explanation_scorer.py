import re
import os
import torch

import nltk
nltk.download('wordnet', quiet=True)

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import BERTScorer
import clip
from PIL import Image
from transformers import ViltProcessor, ViltForQuestionAnswering

import evaluate

from params import HyperParams

class ExplanationScorer:
    def __init__(self, image_dir: str, device: str = None):
        """
        Args:
            image_dir: path where images (named <image_id>.jpg) are stored
            device: 'cuda' or 'cpu'; if None, auto-detect
        """
        self.image_dir = image_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # surface & semantic scorers
        self.smoothing = SmoothingFunction().method1
        self.rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        self.bertscorer = BERTScorer(lang="en", rescale_with_baseline=True, device=self.device)
        
        # CLIP for cross-modal
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        
        # learned metrics
        # self.bleurt =  evaluate.load("bleurt", module_type="metric", device=self.device)
        # self.comet = evaluate.load("comet_mqm", module_type="metric", device=self.device)
        
        # VQA
        self.vqa_processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
        self.vqa_model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa").to(self.device)

    def parse_prompt(self, prompt: str):
        # Extract the caption between the first pair of double quotes after "Original Caption:"
        cap_match = re.search(r'Original Caption:\s*"([^"]*)"', prompt, flags=re.DOTALL)
        caption = cap_match.group(1).strip() if cap_match else ""

        # Extract the explanation after "Provided Explanation for Sarcasm:"
        exp_m = re.search(
            r'Provided Explanation for Sarcasm:\s*(.*?)\s*(?=\n)',
            prompt,
            flags=re.DOTALL
        )
        reference = exp_m.group(1).strip() if exp_m else ""

        return caption, reference

    def compute_delta_clip(self, image: Image.Image, caption: str, explanation: str):
        """Compute Δ-CLIPScore = CLIPScore(image, explanation)  CLIPScore(image, caption),
           automatically truncating any text that exceeds the 77-token context window."""
        # preprocess the image
        inputs_img = self.clip_preprocess(image).unsqueeze(0).to(self.device)

        # tokenize with automatic truncation
        # note: truncate=True will clip any input >77 tokens
        text_tokens = clip.tokenize(
            [caption, explanation],
            truncate=True
        ).to(self.device)

        # encode
        with torch.no_grad():
            img_feat = self.clip_model.encode_image(inputs_img)
            txt_feats = self.clip_model.encode_text(text_tokens)

        # normalize
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)

        # compute cosine-similarities ×100
        score_cap = (img_feat @ txt_feats[0].unsqueeze(-1)).item() * 100
        score_exp = (img_feat @ txt_feats[1].unsqueeze(-1)).item() * 100

        return score_exp - score_cap


    def compute_vqa_score(self, image: Image.Image, explanation: str) -> float:
        """
        Derive yes/no questions from the explanation, truncate them to the ViLT max length,
        run the VQA model, and return fraction of 'yes' answers.
        """
        # Break explanation into clauses
        clauses = re.split(r'\s+but\s+|[.?!]\s*', explanation.strip())
        clauses = [c.strip() for c in clauses if c.strip()]
        if not clauses:
            return 0.0

        # Form questions
        questions = [c.rstrip('.') + "?" for c in clauses]

        # preventing from error when the size is bad 
        try:
            image = image.resize((224, 224), resample=Image.BILINEAR)
        except Exception:
            return 0.0

        correct = 0
        for q in questions:
            # Tokenize + truncate to ViLT’s max text length
            # ViLTProcessor.tokenizer.model_max_length is typically 40
            inputs = self.vqa_processor(
                images=image,
                text=q,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.vqa_processor.tokenizer.model_max_length
            ).to(self.device)

            # Forward pass
            outputs = self.vqa_model(**inputs)

            # ecode the top answer
            pred_idx = outputs.logits.argmax(-1).item()
            pred_answer = self.vqa_processor.decode(pred_idx).lower()

            if "yes" in pred_answer or "right" in pred_answer:
                correct += 1

        return correct / len(questions)



    def score_example(self, item: dict):
        """
        Args:
            item: a dict with keys "image_id", "prompt", "generated_explanation"
        Returns:
            dict of all metric scores
        """
        caption, reference = self.parse_prompt(item["prompt"])

        raw = item.get("generated_explanation")
        gen = (raw or "").lstrip(": ").strip()
        
        # BLEU-4
        ref_tokens = reference.split()
        gen_tokens = gen.split()
        bleu4 = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=self.smoothing)
        
        # ROUGE-L
        rouge_l = self.rouge.score(reference, gen)["rougeL"].fmeasure
        
        # METEOR
        meteor = meteor_score([ref_tokens], gen_tokens)
        
        # BERTScore-F1
        P, R, F1 = self.bertscorer.score([gen], [reference])
        bert_f1 = F1.item()
        
        # Δ-CLIPScore
        img_path = os.path.join(self.image_dir, f"{item['image_id']}.jpg")
        image = Image.open(img_path).convert("RGB")
        delta_clip = self.compute_delta_clip(image, caption, gen)
        
        # BLEURT
        # bleurt_res = self.bleurt.compute(predictions=[gen], references=[reference])
        # bleurt_score = bleurt_res["scores"][0]
        
        # comet_res = self.comet.compute(sources=[reference], predictions=[gen], references=[reference])
        # # MQM score is returned under "scores"
        # comet_score = comet_res["scores"][0]
        
        # VQAScore (stub)
        vqa_score = self.compute_vqa_score(image, gen)
        
        return {
            "BLEU-4": bleu4,
            "ROUGE-L": rouge_l,
            "METEOR": meteor,
            "BERTScore-F1": bert_f1,
            "Δ-CLIPScore": delta_clip,
            # "BLEURT": bleurt_score,
            # "COMET": comet_score,
            "VQAScore": vqa_score
        }

    def score_dataset(self, data: list):
        """Compute scores for a list of items."""
        results = []
        for item in data:
            scores = self.score_example(item)
            results.append({**{"model": item["model"], "image_id": item["image_id"]}, **scores})
        return results
