"""Save/reload an unnamed identity, enrich it later, and ground approval graph edges."""
from copy import deepcopy

import pytest

from app.features.memory.service import relation_graph, relation_timeline
from app.schemas.memory import RelationRequest
from tests.test_memory_extract_api import Backend, ScriptedLLM, client_with, conversation, fact, person


def with_voice(conv, **vectors):
    return conv | {'voices': {label: {'engine': 'test', 'vector': vector} for label, vector in vectors.items()}}


def save(client, backend, conv):
    response = client.post('/api/v1/memory/extract', json={
        'company': '삼성', 'conversation': conv, 'memory': backend.memory(),
    })
    assert response.status_code == 200, response.text
    data = response.json()['data']
    backend.save(conv, data)
    return data


def test_unnamed_voice_survives_label_changes_and_later_identity_enrichment_and_approval():
    meetings = [
        with_voice(conversation('meeting-1', 1, [
            ('A', 'customer', '가공 오차를 줄여야 합니다.'),
            ('B', 'customer', '납기는 다음 달을 생각하고 있어요.'),
        ]), A=[1, 0, 0], B=[0, 1, 0]),
        with_voice(conversation('meeting-2', 2, [
            ('C', 'customer', '검토 결과 필요한 수량은 20대입니다.'),
        ]), C=[1, .01, 0]),
        with_voice(conversation('meeting-3', 3, [
            ('me', 'me', '김민수 과장님, 구매 업무를 맡고 계시죠?'),
            ('B', 'customer', '네, 제가 구매 담당입니다.'),
        ]), B=[1, .02, 0]),
        with_voice(conversation('meeting-4', 4, [
            ('D', 'customer', '최종 승인은 박 팀장이 합니다.'),
        ]), D=[1, .01, 0]),
    ]
    llm = ScriptedLLM([
        {'people': [], 'facts': [fact('requirement', 'A', '가공 오차를 줄여야 한다.', ['U1'])],
         'resolved_promise_ids': []},
        {'people': [person('C', known_person_id='P2')],
         'facts': [fact('requirement', 'C', '필요한 수량은 20대다.', ['U1'])], 'resolved_promise_ids': []},
        {'people': [person('B', name='김민수', surname='김', title='과장', role_in_deal='procurement',
                           source_utterance_ids=['U1', 'U2'])], 'facts': [], 'resolved_promise_ids': []},
        {'people': [person('D')], 'facts': [fact('decision', 'D', '최종 승인은 박 팀장이 한다.', ['U1'],
             approver={'speaker': None, 'name': None, 'surname': '박', 'title': '팀장'})],
         'resolved_promise_ids': []},
    ])
    client, backend = client_with(llm), Backend()
    save(client, backend, meetings[0])
    first_ids = list(backend.people)
    assert len(first_ids) == 2
    labels = [p['anonymous_label'] for p in backend.people.values()]
    assert len(set(labels)) == 2
    first_id = backend.facts['meeting-1-F01']['said_by']
    original_voice = deepcopy(backend.people[first_id]['voiceprint'])
    save(client, backend, meetings[1])
    assert len(backend.people) == 2
    assert backend.facts['meeting-2-F01']['said_by'] == first_id
    save(client, backend, meetings[2])
    assert len(backend.people) == 2
    updated = backend.people[first_id]
    assert (updated['name'], updated['title'], updated['role_in_deal']) == ('김민수', '과장', 'procurement')
    assert updated['voiceprint'] == original_voice
    assert updated['anonymous_label'] == labels[0]
    assert ['meeting-3', 'meeting-3-0001'] in updated['identity_sources']
    save(client, backend, meetings[3])
    assert len(llm.prompts) == 4  # one extraction call per meeting, no identity LLM call
    assert all('vector' not in prompt for prompt in llm.prompts)
    assert len(backend.people) == 3
    approver_id = backend.facts['meeting-4-F01']['approver_id']
    approver = backend.people[approver_id]
    assert (approver['surname'], approver['title']) == ('박', '팀장')
    assert approver['appearances'] == []
    assert approver['voiceprint'] is None
    assert approver['mentioned_in'] == ['meeting-4']
    assert backend.people[first_id]['name'] == '김민수'
    assert backend.people[first_id]['title'] == '과장'
    request = RelationRequest(company='삼성', memory=backend.memory())
    graph = relation_graph(request)
    assert sum(n.id == first_id for n in graph.nodes) == 1
    assert '김민수 과장' in next(n.label for n in graph.nodes if n.id == first_id)
    approval = [e for e in graph.edges if e.type == 'approval_by']
    assert [(e.from_, e.to, e.evidence_fact_id) for e in approval] == [('meeting-4-F01', approver_id, 'meeting-4-F01')]
    assert not any(e.type == 'attended' and e.from_ == approver_id for e in graph.edges)
    timeline = relation_timeline(request)
    assert '김민수' in timeline.entries[0].participants[0].label
    assert '김민수' in timeline.entries[0].events[0].said_by
    assert backend.facts['meeting-1-F01']['said_by'] == first_id
    # Hiding the only source hides its mention-only person and approval edge too.
    visible = backend.memory()
    visible['conversations'] = visible['conversations'][:3]
    hidden_graph = relation_graph(RelationRequest(company='삼성', memory=visible))
    assert not any(n.id == approver_id for n in hidden_graph.nodes)
    assert not any(e.type == 'approval_by' for e in hidden_graph.edges)


@pytest.mark.parametrize('sources', [[], ['U999']])
def test_voice_match_does_not_accept_unsupported_identity_attributes(sources):
    conv1 = with_voice(conversation('q1', 1, [('A', 'customer', '가공이 필요합니다.')]), A=[1, 0])
    conv2 = with_voice(conversation('q2', 2, [('B', 'customer', '김민수 과장이 최종 승인합니다.')]), B=[1, .01])
    replies = [
        {'people': [person('A')], 'facts': [], 'resolved_promise_ids': []},
        {'people': [person('B', name='김민수', title='과장', role_in_deal='decision_maker',
                           source_utterance_ids=sources)], 'facts': [], 'resolved_promise_ids': []},
    ]
    backend = Backend()
    client = client_with(ScriptedLLM(replies))
    save(client, backend, conv1)
    save(client, backend, conv2)
    [p] = backend.people.values()
    assert len(p['appearances']) == 2
    assert (p['name'], p['title'], p['role_in_deal']) == (None, None, 'unknown')


def test_unknown_role_with_voice_is_preserved_even_if_llm_omits_person():
    conv = with_voice(conversation('q1', 1, [('A', 'unknown', '가공 오차를 줄여야 합니다.')]), A=[1, 0])
    backend = Backend()
    save(client_with(ScriptedLLM([{'people': [], 'facts': [], 'resolved_promise_ids': []}])), backend, conv)
    [p] = backend.people.values()
    assert p['name'] is None and p['voiceprint'] == conv['voices']['A']


@pytest.mark.parametrize('text,source', [
    ('박 팀장과 검토합니다.', 'U1'),
    ('최종 승인은 박 팀장이 합니다.', 'U999'),
    ('최종 승인은 김 과장이 합니다.', 'U1'),
])
def test_approval_without_matching_explicit_source_is_not_graphed(text, source):
    conv = with_voice(conversation('q1', 1, [('A', 'customer', text)]), A=[1, 0])
    reply = {'people': [person('A')], 'facts': [fact('decision', 'A', text, [source],
        approver={'speaker': None, 'name': None, 'surname': '박', 'title': '팀장'})], 'resolved_promise_ids': []}
    backend = Backend()
    save(client_with(ScriptedLLM([reply])), backend, conv)
    assert len(backend.people) == 1
    graph = relation_graph(RelationRequest(company='삼성', memory=backend.memory()))
    assert not any(e.type == 'approval_by' for e in graph.edges)


def test_mentioned_approver_can_later_introduce_themself_and_get_their_first_voice():
    first = with_voice(conversation('q1', 1, [('A', 'customer', '최종 승인은 박 팀장이 합니다.')]), A=[1, 0])
    second = with_voice(conversation('q2', 2, [('B', 'customer', '안녕하세요. 박준호 팀장입니다.')]), B=[0, 1])
    replies = [
        {'people': [person('A')], 'facts': [fact('decision', 'A', '최종 승인은 박 팀장이 한다.', ['U1'],
            approver={'speaker': None, 'name': None, 'surname': '박', 'title': '팀장'})], 'resolved_promise_ids': []},
        {'people': [person('B', name='박준호', surname='박', title='팀장', source_utterance_ids=['U1'])],
         'facts': [], 'resolved_promise_ids': []},
    ]
    backend = Backend()
    client = client_with(ScriptedLLM(replies))
    save(client, backend, first)
    approver_id = backend.facts['q1-F01']['approver_id']
    save(client, backend, second)
    # A complete name refines a unique earlier surname+title mention.
    assert len(backend.people) == 2
    approver = backend.people[approver_id]
    assert approver['name'] == '박준호'
    assert approver['voiceprint'] == second['voices']['B']
    assert approver['appearances'] == [['q2', 'B']]
    assert backend.facts['q1-F01']['approver_id'] == approver_id


def test_replaced_approval_keeps_history_but_only_draws_current_dependency():
    meetings = [with_voice(conversation(f'q{n}', n, [('A', 'customer', text)]), A=[1, 0])
                for n, text in [(1, '최종 승인은 박 팀장이 합니다.'),
                                (2, '최종 승인 담당이 김 부장으로 변경됐습니다.')]]
    replies = [
        {'people': [person('A')], 'facts': [fact('decision', 'A', text, ['U1'],
            supersedes_fact_id='F1' if n == 2 else None,
            approver={'speaker': None, 'name': None, 'surname': surname, 'title': title})],
         'resolved_promise_ids': []}
        for n, text, surname, title in [(1, meetings[0]['utterances'][0]['text'], '박', '팀장'),
                                        (2, meetings[1]['utterances'][0]['text'], '김', '부장')]]
    backend = Backend()
    client = client_with(ScriptedLLM(replies))
    for conv in meetings:
        save(client, backend, conv)
    graph = relation_graph(RelationRequest(company='삼성', memory=backend.memory()))
    approvals = [e for e in graph.edges if e.type == 'approval_by']
    assert len(approvals) == 1
    assert approvals[0].from_ == 'q2-F01'
    assert backend.facts['q1-F01']['superseded_by'] == 'q2-F01'
    assert backend.people[approvals[0].to]['surname'] == '김'


def test_duplicate_unvoiced_mentions_are_not_resolved_by_context():
    from app.features.memory.extraction import find_mentioned_person
    from app.schemas.memory import CompanyMemory, ExtractedPerson, Person
    people = [Person(id=f'p{n}', name=None, surname='박', title='팀장', role_in_deal='unknown',
                     appearances=[], mentioned_in=['earlier']) for n in (1, 2)]
    memory = CompanyMemory(company='삼성', people=people, facts=[], conversations=[])
    extracted = ExtractedPerson(speaker='A', known_person_id=None, name='박준호', surname='박',
                                title='팀장', role_in_deal='unknown')
    assert find_mentioned_person(memory, extracted) is None


def test_a_reported_completion_never_becomes_an_open_task():
    conv=with_voice(conversation('q1',1,[('A','customer','자료는 어제 보냈습니다.')]),A=[1,0])
    reply={'people':[person('A')], 'resolved_promise_ids':[],
           'facts':[fact('promise','A','자료를 보냈다.',['U1'],owner='customer',status='done')]}
    backend=Backend()
    save(client_with(ScriptedLLM([reply])),backend,conv)
    [stored]=backend.facts.values()
    assert stored['status']=='done' and stored['resolved_in']=='q1'
    timeline=relation_timeline(RelationRequest(company='삼성',memory=backend.memory()))
    assert not timeline.upcoming
    assert len(timeline.entries[0].events)==1
    assert timeline.entries[0].events[0].type=='promise_done'


@pytest.mark.parametrize('source,expected', [('U1','done'),('U999','open')])
def test_old_promise_update_requires_a_real_completion_source(source,expected):
    first=with_voice(conversation('q1',1,[('me','me','자료를 내일 보내드리겠습니다.'),('A','customer','네.')]),A=[1,0])
    second=with_voice(conversation('q2',2,[('B','customer','보내주신 자료 잘 받았습니다.')]),B=[1,.01])
    replies=[{'people':[person('A')],'resolved_promise_ids':[],
              'facts':[fact('promise','me','자료를 보낸다.',['U1'],owner='me')]},
             {'people':[person('B')],'resolved_promise_ids':[], 'facts':[],
              'promise_updates':[{'fact_id':'F1','status':'done','source_utterance_ids':[source]}]}]
    backend=Backend();client=client_with(ScriptedLLM(replies))
    save(client,backend,first);save(client,backend,second)
    assert backend.facts['q1-F01']['status']==expected


def test_explicit_open_review_does_not_get_closed_by_legacy_resolution_list():
    first=with_voice(conversation('q1',1,[('me','me','자료를 보내겠습니다.'),('A','customer','알겠습니다.')]),A=[1,0])
    second=with_voice(conversation('q2',2,[('B','customer','자료는 아직 못 받았습니다.')]),B=[1,.01])
    replies=[{'people':[person('A')],'resolved_promise_ids':[],
              'facts':[fact('promise','me','자료를 보낸다.',['U1'],owner='me')]},
             {'people':[person('B')],'facts':[],'resolved_promise_ids':['F1'],
              'promise_updates':[{'fact_id':'F1','status':'open','source_utterance_ids':['U1']}]}]
    backend=Backend();client=client_with(ScriptedLLM(replies))
    save(client,backend,first);save(client,backend,second)
    assert backend.facts['q1-F01']['status']=='open'
