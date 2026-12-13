"""Audit labeled memory results without model calls or changing the original headline scores."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.memory_eval import gold_memory, score_queries


def evidence_changes(scenario, state):
    """Check both ends against source evidence, allowing a gold bundle to have several facts.

    This is a structural evidence check, not an independent judgment of semantic equivalence.
    """
    predicted={f['id']:f for f in state['facts']}
    gold={g['id']:g for g in scenario['gold_facts']}
    rows=[]
    for g in gold.values():
        if not g.get('supersedes'):
            continue
        old=gold[g['supersedes']]
        links=[]
        for new in predicted.values():
            if new['conversation_id']!=g['interaction_id'] or new['type']!=g['type']:
                continue
            if not set(new['source_utterance_ids']) & set(g['source_utterance_ids']):
                continue
            prior=predicted.get(new.get('supersedes'))
            if (prior and prior['conversation_id']==old['interaction_id'] and prior['type']==old['type']
                    and set(prior['source_utterance_ids']) & set(old['source_utterance_ids'])):
                links.append([new['id'],prior['id']])
        rows.append({'gold':g['id'],'previous_gold':old['id'],'linked':bool(links),'paths':links})
    return rows


def audit(folder):
    scenarios={}
    for file in json.loads((folder/'selection.json').read_text())['files']:
        scenario=json.loads(Path(file).read_text());scenarios[scenario['scenario_id']]=scenario
    results=[]
    for path in sorted((folder/'perfect_identity').glob('*/score.json')):
        scored=json.loads(path.read_text());scenario=scenarios[path.parent.name]
        state=json.loads((path.parent/'state.json').read_text())
        gold_queries={q['id']:q for q in score_queries(scenario,gold_memory(scenario),None)}
        queries=[q|{'gold_self_consistent':gold_queries[q['id']]['exact']} for q in scored['queries']]
        results.append({'scenario':scenario['scenario_id'],'changes':evidence_changes(scenario,state),'queries':queries})
    changes=[row for r in results for row in r['changes']]
    queries=[q for r in results for q in r['queries']]
    consistent=[q for q in queries if q['gold_self_consistent']]
    return {'change_evidence_paths':[sum(r['linked'] for r in changes),len(changes)],
            'open_membership_exact':[sum(q['evidence_exact'] for q in queries),len(queries)],
            'consistent_open_full_exact':[sum(q['exact'] for q in consistent),len(consistent)],
            'inconsistent_gold_query_ids':[q['id'] for q in queries if not q['gold_self_consistent']],
            'results':results,'notes':['Original scores are unchanged; these are diagnostic views.',
              'Evidence paths tolerate gold fact bundles split into separate extracted facts; this does not prove semantic equivalence.',
              'Full-exact includes deadlines; membership-exact does not.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    result=audit(args.folder)
    (args.folder/'diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='results'},ensure_ascii=False))
