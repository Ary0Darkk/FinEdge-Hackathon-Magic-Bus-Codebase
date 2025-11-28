from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import contextlib
import io
import sys

def suppress_stdout():
    @contextlib.contextmanager
    def _suppress():
        saved_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            yield
        finally:
            sys.stdout = saved_stdout
    return _suppress()

class FastChatModel:
    def __init__(self, model_id):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Silence Accelerate's meta-device prints
        with suppress_stdout():
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float16,
                device_map="auto",
                attn_implementation="sdpa"
            )

    def _format(self, user_msg):
        return f"<|system|>\nYou are a helpful assistant.\n<|user|>\n{user_msg}\n<|assistant|>"

    def invoke(self, message):
        prompt = self._format(message)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        output = self.model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.3,
            do_sample=True
        )

        decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return decoded.split("<|assistant|>")[-1].strip()



model = FastChatModel("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

response = model.invoke("What is the capital of Bhutan?")
print(response)


# from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
# import os

# # os.environ['HF_HOME'] = 'D:/huggingface_cache'

# llm = HuggingFacePipeline.from_model_id(
#     model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
#     task='text-generation',
#     pipeline_kwargs=dict(
#         temperature=0.5,
#         max_new_tokens=100
#     )
# )
# model = ChatHuggingFace(llm=llm)

# result = model.invoke("What is the capital of India")

# print(result.content)