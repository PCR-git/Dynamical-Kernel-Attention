"""
Length extrapolation: test perplexity of trained language models at context lengths beyond training.

    python eval_extrapolation.py --lengths 512 1024 2048 4096 8192 <run dirs>
    (DKA-C layers process sequences longer than --query-chunk, default 4096, in blocks of queries)

Protocol of the paper: PG-19's test books are cut into spans of the longest length evaluated, within books (no span
crosses a book boundary; a book's tail shorter than a span is dropped), and each span into non-overlapping windows of
each length L, so every length sees the same tokens; each window is one sequence (batch size 1), and the perplexity
covers every next-token prediction in it. (Before 2026-12-25, PG-19 was cut into blocks of the stream, across books;
those results were moved to extrapolation_crossbook.txt.)
Each model is rebuilt from the args stored in its checkpoint (the latest lm_epoch_N.pt in the run
directory). Results go to <run dir>/extrapolation.txt and are printed as a table.
"""

import argparse
import ast
import glob
import math
import os
import re
import time

import torch

from dka.training.lm_data import load_tokenizer, pg19_blocks, _raw_datasets, _tokenize, _group_texts
from dka.training.presets import build_language_model, checkpoint_args


def pg19_book_spans(tokenizer, span, root, split="test"):
    """[n, span] token ids: span-token spans within the books of a PG-19 split (books split at EOS)."""
    import numpy as np
    from dka.training.lm_data import pg19_tokens
    tokens = pg19_tokens(split, tokenizer, root)
    ends = np.flatnonzero(np.asarray(tokens) == tokenizer.eos_token_id)
    starts = np.concatenate([[0], ends[:-1] + 1])
    spans = [np.asarray(tokens[s + k * span:s + (k + 1) * span], dtype=np.int64)
             for s, e in zip(starts, ends) for k in range((e - s) // span)]
    return torch.from_numpy(np.stack(spans))


def test_blocks(dataset, tokenizer, block_size, root, num_proc, split="test"):
    """[n_blocks, block_size] token ids of a split (default test), grouped as in training."""
    if dataset == "pg19":
        return pg19_blocks(split, tokenizer, block_size, root)
    babylm = dataset == "babylm"
    raw = _raw_datasets(dataset, root)[split]
    tok = raw.map(_tokenize, batched=True, num_proc=num_proc, remove_columns=["text"],
                  fn_kwargs={"tokenizer": tokenizer, "skip_blank": babylm})
    lm = tok.map(_group_texts, batched=True, num_proc=num_proc, fn_kwargs={"block_size": block_size})
    ids = [x for x in lm["input_ids"] if len(x) == block_size]
    return torch.tensor(ids, dtype=torch.long)


def latest_checkpoint(run_dir):
    files = glob.glob(os.path.join(run_dir, "lm_epoch_*.pt"))
    if not files:
        raise FileNotFoundError(f"no lm_epoch_*.pt in {run_dir}")
    return max(files, key=lambda f: int(re.search(r"lm_epoch_(\d+)\.pt$", f).group(1)))


@torch.no_grad()
def perplexity(model, blocks, pad_token_id, device):
    total_nll, total_tokens = 0.0, 0
    for row in blocks:
        input_ids = row[None].to(device)
        labels = input_ids.masked_fill(input_ids == pad_token_id, -100)
        loss, _ = model.loss(input_ids, labels, causal=True)
        n = (labels[:, 1:] != -100).sum().item()
        total_nll += loss.item() * n
        total_tokens += n
    return math.exp(total_nll / total_tokens)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories written by train_lm.py")
    p.add_argument("--dataset", choices=("pg19",), default="pg19")
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--num-proc", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override fields of the checkpoint's args, e.g. yarn_original_length=512 (YaRN for RoPE)")
    p.add_argument("--label", default=None, help="suffix for the model name and extrapolation_<label>.txt")
    p.add_argument("--query-chunk", type=int, default=4096,
                   help="DKA-C layers process longer sequences in blocks of this many queries (same result, less memory)")
    cli = p.parse_args()
    overrides = {}
    for pair in cli.set:
        key, _, value = pair.partition("=")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value

    device = torch.device(f"cuda:{cli.gpu}" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    spans = pg19_book_spans(tokenizer, max(cli.lengths), cli.data_dir)        # the same tokens at every length
    blocks = {L: spans.reshape(-1, L) for L in cli.lengths}
    print({L: tuple(b.shape) for L, b in blocks.items()}, "test windows per length (PG-19, within books)")

    table = {}
    for run_dir in cli.runs:
        ckpt_path = latest_checkpoint(run_dir)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        args = checkpoint_args(ckpt)
        args.device = device
        for key, value in overrides.items():
            setattr(args, key, value)
        model = build_language_model(args).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        for m in model.modules():
            if hasattr(m, "query_chunk"):
                m.query_chunk = cli.query_chunk
        name = os.path.basename(os.path.normpath(run_dir)).split("__")[0] + (f"+{cli.label}" if cli.label else "")
        table[name] = {}
        lines = [f"# {ckpt_path} (preset {args.preset}); PG-19 test spans of {max(cli.lengths)} tokens within books",
                 f"{'length':>6} {'test_ppl':>9} {'time_s':>7}"]
        for L in cli.lengths:
            t0 = time.time()
            ppl = perplexity(model, blocks[L], tokenizer.pad_token_id, device)
            table[name][L] = ppl
            lines.append(f"{L:>6} {ppl:>9.2f} {time.time() - t0:>7.0f}")
            print(f"{name:<16} L={L:<5} ppl {ppl:7.2f}  ({time.time() - t0:.0f}s)", flush=True)
        out_name = f"extrapolation_{cli.label}.txt" if cli.label else "extrapolation.txt"
        with open(os.path.join(run_dir, out_name), "w") as f:
            f.write("\n".join(lines) + "\n")
        del model
        torch.cuda.empty_cache()

    print("\n" + f"{'model':<16}" + "".join(f"{'L=' + str(L):>9}" for L in cli.lengths))
    for name, row in table.items():
        print(f"{name:<16}" + "".join(f"{row[L]:>9.2f}" for L in cli.lengths))


if __name__ == "__main__":
    main()
