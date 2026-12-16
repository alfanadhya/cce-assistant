"""Phase 2 - smoke test for search(). Run (in WSL): python check_search.py

Each case: question, model, a section the top 5 must contain.
Also checks the model filter: no chunk of the OTHER TCW model may ever appear.
"""
from retrieval import search
from step3_index import get_client

CASES = [
    ("Layar TCW 2000 menampilkan F1, apa artinya dan apa yang harus saya lakukan?", "tcw2000", "18 Trouble Shooting"),
    ("Kapan bunga es di freezer TCW 3000 harus dicairkan dan bagaimana caranya?", "tcw3000", "9.4 Defrosting"),
    ("Bagaimana cara melakukan uji kocok (shake test) untuk vaksin yang dicurigai beku?", "tcw2000", "8.3 How is the shake test done"),
    ("Berapa kali sehari suhu lemari es vaksin harus dicatat?", "tcw3000", "4.1 Monitoring vaccine refrigerator temperature"),
]
OTHER = {"tcw2000": "tcw3000", "tcw3000": "tcw2000"}

client = get_client()
passed = 0
try:
    for q, model, expected in CASES:
        out = search(q, model, client=client)
        sections = [r["section"] for r in out["results"]]
        hit = next((r["rank"] for r in out["results"] if expected in r["section"]), None)
        assert all(r["asset_model"] != OTHER[model] for r in out["results"]), "model filter broken!"
        passed += hit is not None
        print(f"{'PASS' if hit else 'FAIL'} (rank {hit}) [{model}] {q}\n      EN: {out['question_en']}")
        for r in out["results"]:
            print(f"      {r['rank']}. p.{r['printed_page']:<4} {r['rerank_score']:.3f} {r['section'][:80]}")
finally:
    client.close()
print(f"\n{passed}/{len(CASES)} passed; model filter OK")
