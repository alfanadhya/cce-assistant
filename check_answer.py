"""Phase 3 - test answer(): answerable questions must get cited steps, the rest must be refused.
Run (in WSL): python check_answer.py
Prints the best rerank score per case, to tune RERANK_MIN in docs_config.py.
"""
from answer import answer
from docs_config import REFUSAL
from step3_index import get_client

# (question, model, should_answer)
CASES = [
    ("Layar TCW 2000 menampilkan F1, apa artinya dan apa yang harus saya lakukan?", "tcw2000", True),
    ("Kapan bunga es di freezer TCW 3000 harus dicairkan dan bagaimana caranya?", "tcw3000", True),
    ("Bagaimana cara melakukan uji kocok (shake test) untuk vaksin yang dicurigai beku?", "tcw2000", True),
    ("Berapa kali sehari suhu lemari es vaksin harus dicatat?", "tcw3000", True),
    # must be refused
    ("Berapa harga kulkas TCW 2000 AC dan di mana membelinya?", "tcw2000", False),
    ("Bagaimana cara menghubungkan kulkas TCW 3000 ke WiFi?", "tcw3000", False),
    ("Berapa dosis vaksin campak untuk bayi umur 9 bulan?", "tcw3000", False),
    ("Bagaimana cara mengatur suhu kulkas Haier HBC-80?", "tcw2000", False),   # other device
]

client = get_client()
ok = 0
try:
    for q, model, should_answer in CASES:
        out = answer(q, model, client=client)
        best = max(r["rerank_score"] for r in out["results"])
        passed = (not out["refused"]) == should_answer
        if not out["refused"]:
            # every step must carry at least one source label
            passed &= all(s["sources"] for s in out["steps"])
        else:
            passed &= out["answer"] == REFUSAL
        ok += passed
        print(f"{'PASS' if passed else 'FAIL'}  best={best:.3f}  reason={out['reason']:<17} [{model}] {q}")
        fixed = sum(s["citation_fixed"] for s in out["steps"])
        if fixed:
            print(f"      ({fixed} citation(s) moved to the chunk that contains the numbers)")
        print("      " + out["answer"].replace("\n", "\n      ") + "\n")
finally:
    client.close()
print(f"{ok}/{len(CASES)} passed")
