"""Teacher throughput check: single stream and batched."""
import sys, time
from mlx_lm import load, generate, batch_generate
from mlx_lm.sample_utils import make_sampler

model, tok = load(sys.argv[1])
system = ("You are a patient tutor on a TI-84 Plus CE calculator. Reply in one or two short "
          "sentences, at most 25 words, plain ASCII, no lists.")
users = ["how do plants make food", "my program crashes when it returns", "what does the carry flag do",
         "i keep getting the wrong answer on this equation", "how do i know if a calculator game is safe",
         "why does ice float", "hi there", "i'm stressed about my test"] * 4
prompts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}],
                                   add_generation_prompt=True) for u in users]
sampler = make_sampler(temp=0.7)
t = time.time()
one = generate(model, tok, prompts[0], max_tokens=60, sampler=sampler)
n1 = len(tok.encode(one))
print(f"single: {n1/(time.time()-t):.1f} tok/s ->", one)
t = time.time()
out = batch_generate(model, tok, prompts, max_tokens=60, sampler=sampler)
texts = out.texts
n = sum(len(tok.encode(x)) for x in texts)
print(f"batch of {len(prompts)}: {n/(time.time()-t):.1f} tok/s")
for u, x in list(zip(users, texts))[:8]:
    print(f"  {u} -> {x}")
