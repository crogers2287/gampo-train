"""Align Ling-3.0-flash teacher logprobs (data/ling-flash) to Ling's own tokenization of the answer. 2026-12-06.

Why: OpenRouter's logprob stream drops whitespace-only tokens ('\\n\\n', indentation, ' '), so `lp_ids` is the answer
minus those tokens. Some rows also carry byte-fallback tokens whose bytes were lost (emoji), and in 'thinking on' rows
the window starts at '</think>' or partway into the answer.

align(row, tk) tokenizes the answer region with Ling's tokenizer (C) and matches lp_ids (L) to it with difflib on
token ids. Matched positions get the teacher logprob; whitespace-only tokens of C that L skipped get None (hard
label, no teacher number); kd entries are re-indexed from L positions to C positions (only for matched positions).
Returns None if the match is poor.
"""
import difflib

END = "<|role_end|>"


def _ws_only(tk, tid, cache={}):
    if tid not in cache:
        s = tk.decode([tid], skip_special_tokens=False)
        cache[tid] = s != "" and s.strip() == ""
    return cache[tid]


def align(row, tk, min_match=0.97):
    """-> dict(head_txt, tgt, tlp, kd, stats) or None.
    head_txt: text of the answer region before the window (goes into the prompt prefix); tgt: C[start:] ids;
    tlp: teacher logprob per tgt position or None; kd: [[tgt_pos, ids, lps], ...]."""
    L = row["lp_ids"]
    if not L or any(t < 0 for t in L):
        return None
    on = row["mode"] == "on"
    region = ("</think>" if on else "") + row["content"] + END
    C = tk.encode(region, add_special_tokens=False).ids
    sm = difflib.SequenceMatcher(None, C, L, autojunk=False)
    l2c = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            l2c[blk.b + k] = blk.a + k
    if len(l2c) < min_match * len(L):
        return None
    start = min(l2c.values())
    # tokens of C inside the window that L lacks: should be whitespace-only
    matched_c = set(l2c.values())
    gap = [j for j in range(start, len(C)) if j not in matched_c]
    end_c = max(l2c.values()) + 1  # L may stop before the final role_end
    tgt = C[start:end_c]
    tlp = [None] * len(tgt)
    for li, cj in l2c.items():
        tlp[cj - start] = row["lp"][li]
    kd = [[l2c[p] - start, ids, lps] for p, ids, lps in row["kd"] if p in l2c and all(t >= 0 for t in ids)]
    head_txt = tk.decode(C[:start], skip_special_tokens=False)
    return {"head_txt": head_txt, "head_ids": C[:start], "tgt": tgt, "tlp": tlp, "kd": kd,
            "stats": {"L": len(L), "matched": len(l2c), "gap": len([j for j in gap if j < end_c]),
                      "gap_nonws": len([j for j in gap if j < end_c]) - sum(_ws_only(tk, C[j]) for j in gap if j < end_c)}}
