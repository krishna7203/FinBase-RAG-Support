"""Small, human-labelled evaluation. Reports actual measured results, not claims."""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
from rag import Retriever, answer_question, normalize

ROOT=Path(__file__).resolve().parent
def contains_all(text, facts):
    return all(f.casefold() in text.casefold() for f in facts)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--provider",choices=["extractive","ollama","gemini"],default="extractive")
    parser.add_argument("--quick",action="store_true",help="8-case model smoke evaluation (not comparable to full run)")
    args=parser.parse_args()
    cases=json.loads((ROOT/"evaluation"/"cases.json").read_text(encoding="utf-8"))
    if args.quick: cases=[cases[i] for i in (0,3,6,9,12,15,18,22)]
    r=Retriever(); lookup={c.id:c for c in r.chunks}
    rows=[]; actual_modes=[]
    for c in cases:
        x=answer_question(c["question"],c.get("previous_question",""),provider=args.provider,retriever=r)
        actual_modes.append(x["mode"])
        supported=c["file"] is not None
        def relevant(hit):
            return supported and hit["file"]==c["file"] and contains_all(hit["excerpt"],c["facts"])
        ranks=[i+1 for i,h in enumerate(x["retrieved"]) if relevant(h)]
        rank=min(ranks,default=0)
        w=r.word.transform([normalize(x["retrieval_query"])])
        indices=np.argsort(-(r.word_matrix @ w.T).toarray().ravel())[:5]
        baseline=any(supported and r.chunks[i].file==c["file"] and contains_all(r.chunks[i].answer or r.chunks[i].text,c["facts"]) for i in indices)
        correct=(x["status"]=="answered" and contains_all(x["answer"],c["facts"]) and
                 any(s["file"]==c["file"] for s in x["sources"])) if supported else x["status"]=="not_found"
        citations=all(s["id"] in lookup and s["file"]==lookup[s["id"]].file and s["page_start"]==lookup[s["id"]].page_start
                      and s["page_end"]==lookup[s["id"]].page_end for s in x["sources"])
        grounded=all(s["excerpt"] in (lookup[s["id"]].answer or lookup[s["id"]].text) for s in x["sources"])
        rows.append({"question":c["question"],"expected_file":c["file"],"expected_facts":c["facts"],"policy_only":c.get("policy_only",False),
                     "status":x["status"],"mode":x["mode"],"answer":x["answer"],"correct":correct,
                     "rank":rank,"hit_at_5":bool(rank),"word_only_hit_at_5":baseline,"citation_valid":citations if x["sources"] else None,
                     "quote_grounded":grounded if x["sources"] else None,"latency_ms":x["latency_ms"],"sources":x["sources"]})
        print(("PASS" if correct else "REVIEW"),c["question"]," | rank:",rank," | mode:",x["mode"])
    positive=[x for x in rows if x["expected_file"]]
    faq=[x for x in positive if not x["policy_only"]]
    negative=[x for x in rows if not x["expected_file"]]
    answered=[x for x in rows if x["status"]=="answered"]
    ratio=lambda xs,f: round(sum(f(x) for x in xs)/len(xs),4) if xs else None
    metrics={"retrieval_hit_at_5":ratio(positive,lambda x:x["hit_at_5"]),
             "word_only_hit_at_5":ratio(positive,lambda x:x["word_only_hit_at_5"]),
             "mean_reciprocal_rank_at_5":ratio(positive,lambda x:1/x["rank"] if x["rank"] else 0),
             "answerable_fact_match":ratio(positive,lambda x:x["correct"]),
             "faq_fact_match":ratio(faq,lambda x:x["correct"]),
             "unanswerable_abstention":ratio(negative,lambda x:x["correct"]),
             "citation_metadata_accuracy":ratio(answered,lambda x:x["citation_valid"]),
             "verbatim_groundedness":ratio(answered,lambda x:x["quote_grounded"])}
    result={"description":f"{len(rows)} hand-labelled questions · requested {args.provider} mode · {len(positive)} answerable / {len(negative)} out of scope",
            "metrics":metrics,
            "note":"Fact match is an exact-keyword/source proxy, not full human semantic grading. Hit@5 requires the expected document and all labelled facts in one retrieved chunk. Citation metadata/quote integrity are measured only on answered cases. The offline engine intentionally abstains on many non-FAQ questions. LLM fallbacks are counted separately and never represented as model-generated answers.",
            "actual_mode_counts":{mode:actual_modes.count(mode) for mode in sorted(set(actual_modes))},
            "median_latency_ms":round(statistics.median(x["latency_ms"] for x in rows),1),
            "cases":rows}
    dest=ROOT/"evaluation"/("results.json" if args.provider=="extractive" and not args.quick else f"results_{args.provider}{'_quick' if args.quick else ''}.json")
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(metrics,indent=2));print("Actual modes:",result["actual_mode_counts"]);print("Saved",dest)
if __name__=="__main__": main()
