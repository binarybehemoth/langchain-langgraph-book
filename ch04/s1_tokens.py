"""Count tokens two ways: larch's rule and a BPE tokenizer."""
import tiktoken

from larch import tokens

bpe = tiktoken.get_encoding("o200k_base")    # downloads once
SAMPLES = [
    "Where is my order LL-12006?",
    "LL-12006",
    "larch-lantern.example/returns",
    '{"order_id":"LL-12006","late":true}',
    "electroluminescent",
]
print(f"{'text':36}{'chars':>6}{'rule':>6}{'bpe':>6}{'c/t':>6}")
for text in SAMPLES:
    n_rule, n_bpe = tokens.count(text), len(bpe.encode(text))
    print(f"{text:36}{len(text):6}{n_rule:6}{n_bpe:6}"
          f"{len(text) / n_bpe:6.1f}")
print([bpe.decode([t]) for t in bpe.encode("LL-12006")])
