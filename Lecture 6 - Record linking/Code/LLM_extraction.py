"""
Structured extraction: turn a news text into a table row with a small open-weight LLM.
Runs on a laptop CPU (the model is about 1 GB). pip install torch transformers
"""

import json
from transformers import pipeline

text = ("Fisher Asset Management LLC lessened its holdings in Novo Nordisk A/S (NYSE:NVO) by 0.5% "
        "during the third quarter, according to the company in its most recent Form 13F filing with "
        "the Securities & Exchange Commission. The institutional investor owned 13,305,474 shares of "
        "the company's stock after selling 65,153 shares during the quarter.")

schema = {"investor": "string", "company": "string", "ticker": "string",
          "action": "buy | sell | hold", "shares_traded": "integer", "quarter": "string"}

prompt = (f"Extract the following fields from the news text. Answer with JSON only, "
          f"using this schema: {json.dumps(schema)}\n\nText: {text}")

llm = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")
out = llm([{"role": "user", "content": prompt}], max_new_tokens=150, do_sample=False)
answer = out[0]["generated_text"][-1]["content"]
print(answer)

# Always check the output: parse it, and validate it against the text
row = json.loads(answer.strip().removeprefix("```json").removesuffix("```"))
print(row)
