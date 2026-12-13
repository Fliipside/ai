"""Evaluate accumulated memory using labeled fictional sales transcripts.

Perfect-identity mode uses artificial orthogonal vectors from fixture contact IDs to isolate
memory/graph behavior from acoustic errors. It is NOT a real voice-recognition benchmark.
Gold names, roles and facts are never sent to the extraction model.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.features.memory.service import ExtractionService, relation_graph, relation_timeline
from app.features.memory.voice_matching import MIN_SIMILARITY, MIN_MARGIN
from app.providers.llm import create_llm, create_memory_reviewer
from app.schemas.memory import CompanyMemory, Conversation, ExtractRequest, MemoryState, RelationRequest
from scripts.memory_eval import CachedLLM, score_extraction, score_queries, speaker_contacts


def one(path, mode, out, review=False):
    scenario = json.loads(path.read_text())
    sid = scenario['scenario_id']
    folder = out/mode/sid
    folder.mkdir(parents=True, exist_ok=True)
    settings = get_settings().model_copy(update={'llm_model':'gpt-6-luna','llm_extraction_reasoning_effort':'low'})
    gateway = create_llm(settings, extraction=True)
    llm = CachedLLM(gateway, out/'cache')
    review_gateway = create_memory_reviewer(settings) if review else None
    review_llm = CachedLLM(review_gateway, out/'cache') if review else None
    service = ExtractionService(llm, review_llm)
    identities = sorted({u['contact_id'] for conv in scenario['interactions'] for u in conv['utterances'] if u.get('contact_id')})
    contact_vectors = {cid:[float(i==n) for i in range(len(identities))] for n,cid in enumerate(identities)}
    state = MemoryState()
    errors, graph_errors, timings = [], [], []
    for raw in sorted(scenario['interactions'], key=lambda c:c['occurred_at']):
        conv = Conversation.model_validate(raw)
        if mode == 'perfect_identity':
            voices = {}
            for u in raw['utterances']:
                if u['role'] == 'me':
                    continue
                cid = u.get('contact_id')
                if cid in contact_vectors:
                    voices[u['speaker']] = {'engine':'fixture:perfect-identity','vector':contact_vectors[cid]}
                else:
                    voices[u['speaker']] = None
            conv = Conversation.model_validate(conv.model_dump() | {'voices':voices})
        started = time.monotonic()
        try:
            extracted = service.extract(ExtractRequest(company=scenario['company']['name'],conversation=conv,memory=state))
        except Exception as exc:
            errors.append({'conversation':conv.id,'code':getattr(exc,'code',type(exc).__name__)})
            break  # later memory cannot be compared as a complete chronological run
        timings.append(round(time.monotonic()-started,3))
        people={p.id:p for p in state.people};people.update({p.id:p for p in extracted.people})
        facts={f.id:f for f in state.facts};facts.update({f.id:f for f in extracted.facts})
        state=MemoryState(people=list(people.values()),facts=list(facts.values()),
                          conversations=[*state.conversations,conv.model_dump(exclude={'utterances','voices'})])
        state_path=folder/'state.json'
        state_path.write_text(state.model_dump_json(indent=2))
        state=MemoryState.model_validate_json(state_path.read_text())
        request=RelationRequest(company=scenario['company']['name'],memory=state,as_of=scenario['as_of'])
        graph=relation_graph(request)
        timeline=relation_timeline(request)
        nodes={node.id for node in graph.nodes}
        if len(nodes)!=len(graph.nodes): graph_errors.append('duplicate_node')
        if any(e.from_ not in nodes or e.to not in nodes for e in graph.edges): graph_errors.append('dangling_edge')
        if len(timeline.entries)!=len(state.conversations): graph_errors.append('missing_timeline_conversation')
        known_sources={i['id'] for c in scenario['interactions'] for i in c['utterances']}
        if any(not f.source_utterance_ids or set(f.source_utterance_ids)-known_sources for f in state.facts): graph_errors.append('invalid_fact_source')
        for edge in graph.edges:
            if edge.type=='approval_by':
                supporting=next((f for f in state.facts if f.id==edge.evidence_fact_id),None)
                if not supporting or supporting.approver_id!=edge.to or supporting.superseded_by:
                    graph_errors.append('invalid_approval_evidence')
        (folder/'graph.json').write_text(graph.model_dump_json(by_alias=True,indent=2))
        (folder/'timeline.json').write_text(timeline.model_dump_json(indent=2))
    memory=CompanyMemory(company=scenario['company']['name'],**state.model_dump())
    score=score_extraction(scenario,memory)
    matched=score.pop('matched_pairs')
    queries=score_queries(scenario,memory,matched)
    gold={f['id']:f for f in scenario['gold_facts']}
    unmatched_gold=[f for f in scenario['gold_facts'] if f['id'] not in set(matched.values())]
    unmatched_pred=[f.model_dump() for f in memory.facts if f.id not in matched]
    role_counts=Counter()
    contacts=speaker_contacts(scenario)
    gold_people={p['id']:p for p in scenario['contacts']}
    for p in memory.people:
        owners={contacts.get((cid,label)) for cid,label in p.appearances}&gold_people.keys()
        if len(owners)==1:
            expected=gold_people[next(iter(owners))]['role_in_deal']
            role_counts['total']+=1
            role_counts['correct' if p.role_in_deal==expected else 'unknown' if p.role_in_deal=='unknown' else 'wrong']+=1
    result={'scenario':sid,'mode':mode,'complete':not errors,'score':score,'queries':queries,
            'errors':errors,'graph_errors':graph_errors,'role_counts':dict(role_counts),
            'approval_edges':sum(e.type=='approval_by' for e in graph.edges) if state.conversations else 0,
            'seconds':timings,'fresh_calls':llm.calls+(review_llm.calls if review else 0),'review_fresh_calls':review_llm.calls if review else 0,
            'tokens':dict(Counter(gateway.usage)+(Counter(review_gateway.usage) if review else Counter())),
            'matched_pairs':matched,'unmatched_gold':unmatched_gold,'unmatched_predicted':unmatched_pred}
    (folder/'score.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({'scenario':sid,'mode':mode,'facts':f"{score['matched']}/{score['gold']}",
                      'people_merged':score['people_merged'],'complete':not errors},ensure_ascii=False),flush=True)
    return result


def summarize(results):
    totals=Counter();role=Counter();tokens=Counter();queries=[]
    for r in results:
        totals.update({k:v for k,v in r['score'].items() if isinstance(v,(int,float))})
        role.update(r['role_counts']);tokens.update(r['tokens']);queries+=r['queries']
    def pct(n,d):return round(100*n/d,2) if d else None
    return {'scenarios':len(results),'complete':all(r['complete'] for r in results),
            'totals':dict(totals),'fact_recall_percent':pct(totals['matched'],totals['gold']),
            'evidence_type_precision_percent':pct(totals['matched'],totals['predicted']),
            'speaker_percent':pct(totals['speaker_ok'],totals['matched']),
            'recurring_linked_percent':pct(totals['recurring_linked'],totals['recurring']),
            'promise_owner_percent':pct(totals['owner_ok'],totals['promises']),
            'promise_due_percent':pct(totals['due_ok'],totals['due_total']),
            'promise_status_percent':pct(totals['status_ok'],totals['promises']),
            'changes_linked_percent':pct(totals['changes_linked'],totals['changes']),
            'open_promises_exact_percent':pct(sum(q['exact'] for q in queries),len(queries)),
            'open_promise_queries':len(queries),'role_counts':dict(role),
            'graph_error_count':sum(len(r['graph_errors']) for r in results),
            'extraction_error_count':sum(len(r['errors']) for r in results),
            'approval_edges':sum(r['approval_edges'] for r in results),'tokens':dict(tokens),
            'fresh_calls':sum(r['fresh_calls'] for r in results)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--count',type=int,default=10)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--review',action='store_true')
    parser.add_argument('--modes',nargs='+',choices=['text_only','perfect_identity'],default=['text_only','perfect_identity'])
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    selection=args.out/'selection.json'
    if selection.exists():paths=[Path(p) for p in json.loads(selection.read_text())['files']]
    else:
        candidates=[p for p in Path('fixtures/sales').glob('*.json') if int(json.loads(p.read_text())['scenario_id'][1:])>=201]
        paths=sorted(random.SystemRandom().sample(candidates,args.count))
        selection.write_text(json.dumps({'files':[str(p.resolve()) for p in paths],'method':'Uniform SystemRandom sample fixed before model outputs; fictional existing fixtures, not claimed unseen.'},indent=2))
    jobs=[(p,mode) for mode in args.modes for p in paths]
    results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,p,mode,args.out,args.review) for p,mode in jobs]
        for future in as_completed(futures):results.append(future.result())
    summary={'min_voice_similarity':MIN_SIMILARITY,'min_voice_margin':MIN_MARGIN,
             'review_enabled':args.review,'conditions':{mode:summarize([r for r in results if r['mode']==mode]) for mode in args.modes},
             'notes':['Same fictional transcripts, gpt-6-luna/low, current implementation in both conditions.',
                      'Perfect-identity vectors encode gold speaker continuity and do not measure acoustic accuracy.',
                      'Facts matched by evidence overlap and type, not an independent semantic judge.',
                      'Graph checks test structure and provenance; a structurally valid edge may still be semantically wrong.',
                      'Role and fact gold labels can disagree with current explicit-evidence policy; inspect mismatches.']}
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False),flush=True)
