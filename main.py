from sys import argv
import numpy as np
import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2Tokenizer
np.random.seed(12)
torch.manual_seed(12)


def generate(
        model, tok, text,
        do_sample=True, max_length=75, repetition_penalty=5.0,
      top_k=5, top_p=0.95, temperature=1,
        num_beams=None,
        no_repeat_ngram_size=3
):
    input_ids = tok.encode(text, return_tensors="pt")
    print(model.generate.__globals__['__file__'])
    out = model.generate(
        input_ids,
        max_length=max_length,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        top_k=top_k, top_p=top_p, temperature=temperature,
        num_beams=num_beams, no_repeat_ngram_size=no_repeat_ngram_size
    )
    return list(map(tok.decode, out))
def load_tokenizer_and_model(model_name_or_path):
  return GPT2Tokenizer.from_pretrained(model_name_or_path ), GPT2LMHeadModel.from_pretrained(model_name_or_path)
tok, model = load_tokenizer_and_model("sberbank-ai/rugpt3large_based_on_gpt2")
generated = generate(model, tok, "Двe наиболее распространенные природные зоны в России- это морозная тундра, а также хвойная и находящаяся за Уральские", num_beams=10)
print(generated[0])