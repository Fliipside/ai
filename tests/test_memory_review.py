from datetime import datetime

from app.features.memory.review import review_memory
from app.schemas.memory import CompanyMemory, Conversation, MemoryFact


class ReviewReply:
    def __init__(self, **reply): self.reply=reply
    def generate(self,system,prompt,schema): return schema.model_validate(self.reply)


def states():
    conv=Conversation.model_validate({'id':'second','kind':'call','title':'후속 통화','occurred_at':'2026-12-02T10:00:00+09:00',
         'utterances':[{'id':'u1','speaker':'me','role':'me','start':0,'end':2,'text':'할인해 월 80만원입니다.'}]})
    before=CompanyMemory(company='고객사',people=[],conversations=[{
         'id':'first','kind':'call','title':'첫 통화','occurred_at':'2026-12-01T10:00:00+09:00'}],
         facts=[MemoryFact(id='old',conversation_id='first',type='price_reaction',said_by='me',
                           content='월 100만원이다.',source_utterance_ids=['old-u1'])])
    after=before.model_copy(deep=True)
    after.conversations.append(conv)
    after.facts.append(MemoryFact(id='new',conversation_id='second',type='price_reaction',said_by='me',
                                 content='월 80만원이다.',source_utterance_ids=['u1']))
    return before,after,conv


def test_review_links_revised_price_without_rewriting_people_or_content():
    before,after,conv=states()
    review_memory(ReviewReply(facts=[{'fact_id':'F2','type':'price_reaction','supersedes_fact_id':'F1'}],promises=[]),before,after,conv)
    assert after.facts[0].superseded_by=='new' and after.facts[1].supersedes=='old'
    assert after.facts[1].content=='월 80만원이다.'
    assert before.facts[0].superseded_by is None


def test_review_cannot_erase_an_extracted_task_by_reclassifying_it():
    before,after,conv=states()
    after.facts[1].type='promise';after.facts[1].status='open';after.facts[1].owner='me'
    review_memory(ReviewReply(facts=[{'fact_id':'F2','type':'purchase_timing','supersedes_fact_id':None}],promises=[]),before,after,conv)
    assert after.facts[1].type=='promise'
    assert after.facts[1].status=='open' and after.facts[1].owner=='me'


def test_review_never_closes_a_task_without_a_current_source():
    before,after,conv=states()
    before.facts[0].type=after.facts[0].type='promise'
    before.facts[0].status=after.facts[0].status='open'
    review_memory(ReviewReply(facts=[],promises=[{'fact_id':'F1','status':'done','source_utterance_ids':['U999']}]),before,after,conv)
    assert after.facts[0].status=='open'


def test_failed_optional_review_returns_the_successful_extraction():
    from app.core.errors import AppError
    from app.features.memory.service import ExtractionService
    from app.schemas.memory import ExtractRequest
    from tests.test_memory_extract_api import FIRST, REPLIES, ScriptedLLM

    class FailingReview:
        name='test:review'
        def generate(self,*args):
            raise AppError(status_code=502,code='LLM_UNAVAILABLE',message='test')

    result=ExtractionService(ScriptedLLM([REPLIES[0]]),FailingReview()).extract(
        ExtractRequest.model_validate({'company':'회사','conversation':FIRST}))
    assert len(result.facts)==2
    assert len(result.people)==1


def test_unsupported_review_target_cannot_change_an_old_fact():
    before,after,conv=states()
    review_memory(ReviewReply(facts=[{'fact_id':'F1','type':'promise','supersedes_fact_id':None}],promises=[]),before,after,conv)
    assert after.facts[0].type=='price_reaction'


def test_two_new_conditions_can_both_reference_the_same_prior_bundle():
    before,after,conv=states()
    before.facts[0].content=after.facts[0].content='월 100만원, 구축비 300만원이다.'
    after.facts.append(MemoryFact(id='new-setup',conversation_id=conv.id,type='price_reaction',said_by='me',
                                 content='구축비는 면제다.',source_utterance_ids=['u1']))
    review_memory(ReviewReply(facts=[
        {'fact_id':'F2','type':'price_reaction','supersedes_fact_id':'F1'},
        {'fact_id':'F3','type':'price_reaction','supersedes_fact_id':'F1'},
    ],promises=[]),before,after,conv)
    assert after.facts[1].supersedes==after.facts[2].supersedes=='old'
    assert after.facts[0].superseded_by in {'new','new-setup'}


def test_uncertain_review_cannot_reopen_a_confirmed_completion():
    before,after,conv=states()
    before.facts[0].type=after.facts[0].type='promise'
    before.facts[0].status='open'
    after.facts[0].status='done';after.facts[0].resolved_in=conv.id
    review_memory(ReviewReply(facts=[],promises=[{'fact_id':'F1','status':'open','source_utterance_ids':[]}]),before,after,conv)
    assert after.facts[0].status=='done' and after.facts[0].resolved_in==conv.id


def test_uncertain_review_keeps_an_existing_valid_version_link():
    before,after,conv=states()
    after.facts[0].superseded_by='new';after.facts[1].supersedes='old'
    review_memory(ReviewReply(facts=[{'fact_id':'F2','type':'price_reaction','supersedes_fact_id':None}],promises=[]),before,after,conv)
    assert after.facts[1].supersedes=='old' and after.facts[0].superseded_by=='new'


def test_review_uses_code_resolved_people_without_receiving_voice_vectors():
    from app.schemas.memory import Person
    from app.schemas.voice import Voiceprint
    before,after,conv=states()
    person=Person(id='customer-person',name=None,title=None,role_in_deal='unknown',
                  appearances=[('first','A'),('second','B')],voiceprint=Voiceprint(engine='test',vector=[.123,.456]))
    before.people=[person.model_copy(deep=True)];after.people=[person]
    before.facts[0].said_by=after.facts[0].said_by='customer-person'
    after.facts[1].said_by='customer-person'
    conv.utterances[0].speaker='B';conv.utterances[0].role='customer'
    class Capture:
        def generate(self,system,prompt,schema):
            assert '말한 사람 P1' in prompt and 'U1 P1:' in prompt
            assert 'vector' not in prompt and '.123' not in prompt
            return schema(facts=[],promises=[])
    review_memory(Capture(),before,after,conv)


def test_initial_extraction_keeps_all_explicit_links_from_one_prior_bundle():
    from app.features.memory.extraction import apply_extraction
    from app.schemas.memory import ConversationExtraction
    from tests.test_memory_extract_api import fact
    before,after,conv=states()
    result=ConversationExtraction.model_validate({'people':[],'resolved_promise_ids':[],
      'facts':[fact('price_reaction','me','월 80만원이다.',['u1'],supersedes_fact_id='old'),
               fact('price_reaction','me','구축비는 면제다.',['u1'],supersedes_fact_id='old')]})
    apply_extraction(before,conv,result)
    assert [f.supersedes for f in before.facts[1:]]==['old','old']
    assert before.facts[0].superseded_by==before.facts[1].id
