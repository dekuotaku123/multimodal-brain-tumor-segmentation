"""Encode the fixed region prompts with a frozen biomedical BERT and save token
embeddings for the Text-Spatial Attention module.

Output: artifacts/text/region_text_embeddings.pt with
  embeddings (T, 768) float32  - last-layer token states of all 3 prompts, concatenated
  mask       (T,)     bool     - valid tokens (no padding, as prompts are concatenated unpadded)
  region_ids (T,)     long     - 0/1/2 = WT/TC/ET prompt each token came from
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attention.text_prompts import REGION_PROMPTS, TEXT_ENCODER  # noqa: E402


def main():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEXT_ENCODER)
    enc = AutoModel.from_pretrained(TEXT_ENCODER).eval()
    embs, rids = [], []
    with torch.no_grad():
        for i, (r, text) in enumerate(REGION_PROMPTS.items()):
            t = tok(text, return_tensors="pt")
            h = enc(**t).last_hidden_state[0]  # (L, 768) incl. [CLS] ... [SEP]
            embs.append(h)
            rids.append(torch.full((h.shape[0],), i, dtype=torch.long))
            print(r, h.shape[0], "tokens")
    emb = torch.cat(embs)
    out = ROOT / "artifacts" / "text" / "region_text_embeddings.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeddings": emb, "mask": torch.ones(emb.shape[0], dtype=torch.bool),
                "region_ids": torch.cat(rids), "encoder": TEXT_ENCODER, "prompts": REGION_PROMPTS}, out)
    print("saved", out, tuple(emb.shape))


if __name__ == "__main__":
    main()
