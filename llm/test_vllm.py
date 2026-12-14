"""Quick check that vLLM can serve the teacher in thinking / non-thinking mode."""
import sys
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

path = sys.argv[1] if len(sys.argv) > 1 else "/models/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(path)
llm = LLM(path, dtype="bfloat16", gpu_memory_utilization=0.6, max_model_len=8192, enable_prefix_caching=True)
q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
msgs = [{"role": "user", "content": q + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
for think in (False, True):
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
    t = time.time()
    out = llm.generate([p] * 64, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=4096))
    n = sum(len(o.outputs[0].token_ids) for o in out)
    print(f"think={think} tokens/sample={n/64:.0f} throughput={n/(time.time()-t):.0f} tok/s")
    print(out[0].outputs[0].text[:1500])
    print("=" * 80)
