import os
import time


class VQAPipeline:
    model = None

    def generate(self, image, question):
        import torch
        from transformers import BlipProcessor, BlipForQuestionAnswering

        if self.model is None:
            source = os.getenv("BLIP_SOURCE", "Salesforce/blip-vqa-base")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = BlipProcessor.from_pretrained(source)
            self.model = BlipForQuestionAnswering.from_pretrained(
                source, use_safetensors=True
            ).to(self.device).eval()

        start = time.monotonic()
        inputs = self.processor(images=image, text=question, return_tensors="pt",
                                truncation=True, max_length=512).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=32, num_beams=1, do_sample=False,
                return_dict_in_generate=True, output_scores=True
            )
            tokens = output.sequences[0, -len(output.scores):]
            answer = self.processor.decode(tokens, skip_special_tokens=True).strip()
            # Greedy decoding selects the highest scoring token at each step.
            scores = [score[0].float().log_softmax(-1).max()
                      for token, score in zip(tokens.tolist(), output.scores)
                      if token not in self.processor.tokenizer.all_special_ids]
            if not answer or not scores:
                raise ValueError("Empty BLIP output")
            confidence = torch.stack(scores).mean().exp().item()

        return dict(answer=answer, confidence=confidence, risk_level="Unassessed",
                    inference_time_ms=round((time.monotonic() - start) * 1000),
                    model="BLIP-VQA-Base")


vqa_pipeline = VQAPipeline()
