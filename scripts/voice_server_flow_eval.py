"""Run real audio through a test AI HTTP service and persist/reload its memory as backend would.

Plan annotations and cached per-channel vectors grade decisions only; neither is sent to APIs.
This checks AI HTTP integration, not the actual backend DB, frontend, or ASR word accuracy.
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import httpx


def cosine(a, b):
    return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))


def run(base, plan_path, out):
    plan = json.loads(plan_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    memory_path = out/'memory.json'
    memory_path.write_text(json.dumps({'people': [], 'facts': [], 'conversations': []}))
    results, events, identities = [], [], {}
    with httpx.Client(base_url=base, timeout=700) as client:
        def post(path, **kwargs):
            started = time.monotonic()
            response = client.post('/api/v1/'+path, **kwargs)
            payload = response.json()
            events.append({'endpoint': path, 'status': response.status_code,
                           'seconds': round(time.monotonic()-started, 2)})
            (out/'events.json').write_text(json.dumps(events, indent=2))
            if response.status_code != 200 or not payload.get('success'):
                raise RuntimeError(f"{path}: HTTP {response.status_code}, code={payload.get('code')}")
            return payload['data']

        for n, query in enumerate(plan['queries'], 1):
            with (plan_path.parent/query['file']).open('rb') as audio:
                analysis = post('voice/analyze', files={'file': (query['file'], audio, 'audio/flac')})
            (out/f'{n}-analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2))
            if not analysis['utterances']:
                raise RuntimeError('Speech-to-text returned no utterances')
            conv = {'id': f"server-test-{query['id']}", 'kind': 'call', 'title': f'공개 한국어 자유대화 시험 {n}',
                    'occurred_at': f'2026-12-{n:02d}T10:00:00+09:00',
                    'voices': {s['speaker']: s.get('voiceprint') for s in analysis['speakers']},
                    'utterances': [dict(u, id=f"{query['id']}-u{i}") for i, u in enumerate(analysis['utterances'], 1)]}
            memory = json.loads(memory_path.read_text())
            before_people = list(memory['people'])
            before_ids = {p['id'] for p in before_people}
            extracted = post('memory/extract', json={'company': plan['company'], 'conversation': conv, 'memory': memory})
            (out/f'{n}-extracted.json').write_text(json.dumps(extracted, ensure_ascii=False, indent=2))
            for kind in ('people', 'facts'):
                updated = {item['id']: item for item in memory[kind]}
                updated.update({item['id']: item for item in extracted[kind]})
                memory[kind] = list(updated.values())
            memory['conversations'].append({k:v for k,v in conv.items() if k not in ('voices','utterances')})
            memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2))
            # Force the next API request to use the saved JSON, not live Python objects.
            restored = json.loads(memory_path.read_text())
            body = {'company': plan['company'], 'memory': restored}
            graph = post('memory/graph', json=body)
            timeline = post('memory/timeline', json=body)
            (out/f'{n}-graph.json').write_text(json.dumps(graph, ensure_ascii=False, indent=2))
            (out/f'{n}-timeline.json').write_text(json.dumps(timeline, ensure_ascii=False, indent=2))
            node_ids = {node['id'] for node in graph['nodes']}
            if any(edge['from'] not in node_ids or edge['to'] not in node_ids for edge in graph['edges']):
                raise RuntimeError('Graph has a dangling edge')
            if len(timeline['entries']) != n:
                raise RuntimeError('Timeline lost a saved conversation')
            appearances = {label:p['id'] for p in restored['people'] for cid,label in p['appearances'] if cid == conv['id']}
            rows=[]
            for speaker in analysis['speakers']:
                label = speaker['speaker']
                voice = speaker.get('voiceprint')
                if not voice:
                    rows.append({'speaker': label, 'outcome': 'missing_voiceprint'})
                    continue
                scores = sorted([(cosine(voice['vector'], v['vector']), channel)
                                 for channel,v in query['grading_voices'].items() if v], reverse=True)
                if not scores or scores[0][0] < .95 or (len(scores)>1 and scores[0][0]-scores[1][0]<.1):
                    rows.append({'speaker': label, 'outcome': 'inconclusive_channel_grading'})
                    continue
                real = query['channel_speakers'][scores[0][1]]
                pid = appearances.get(label)
                if not pid:
                    outcome = 'unattributed'
                elif real in identities:
                    outcome = 'correct_revisit' if pid == identities[real] else 'wrong_revisit'
                else:
                    outcome = 'correct_new' if pid not in before_ids and pid not in identities.values() else 'wrongly_merged'
                    identities[real] = pid
                candidates = sorted([(cosine(voice['vector'], p['voiceprint']['vector']), p['id'])
                                     for p in before_people if p.get('voiceprint')
                                     and p['voiceprint']['engine'] == voice['engine']
                                     and len(p['voiceprint']['vector']) == len(voice['vector'])], reverse=True)
                rows.append({'speaker':label, 'real_person':real, 'stored_person':pid, 'outcome':outcome,
                             'channel_grading_similarity':round(scores[0][0],4),
                             'best_previous_voice_similarity':round(candidates[0][0],4) if candidates else None,
                             'runner_up_similarity':round(candidates[1][0],4) if len(candidates)>1 else None})
            result={'recording':query['id'],'speakers':len(analysis['speakers']),
                    'utterances':len(analysis['utterances']),'new_or_updated_facts':len(extracted['facts']),
                    'stored_people':len(restored['people']),'graph_nodes':len(graph['nodes']),
                    'graph_edges':len(graph['edges']),'rows':rows}
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        counts=Counter(row['outcome'] for result in results for row in result['rows'])
        expected = sum(len(set(q['channel_speakers'].values())) for q in plan['queries'])
        passed = (counts['correct_new'] + counts['correct_revisit'] == expected
                  and sum(counts.values()) == expected)
        report={'complete':True,'passed':passed,'expected_person_appearances':expected,
                'results':results,'counts':dict(counts),'events':events,
                'notes':['Real audio, real STT and real LLM through HTTP; no transcript or identity annotations supplied to production.',
                         'Backend persistence simulated by JSON save/reload; actual backend DB and frontend not exercised.',
                         'Channel references from the same source recording grade output labels only, after the production decision.',
                         'Repeated dataset IDs do not prove different recording days. No new holdout accuracy estimate.']}
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps({'complete':True,'passed':passed,'counts':dict(counts)},ensure_ascii=False),flush=True)
        if not passed:
            raise RuntimeError('Voice identity checks failed; inspect the saved report')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default='http://127.0.0.1:8123')
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.base,args.plan,args.out)
