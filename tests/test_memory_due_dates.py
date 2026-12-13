from datetime import date

import pytest

from app.features.memory.due_dates import deadline


@pytest.mark.parametrize('text,day,suggested,expected', [
    ('이번 달 안에',date(2026,9,17),'2026-09-25','2026-09-30'),
    ('이달 말까지',date(2026,2,1),None,'2026-02-28'),
    ('다음 달 중',date(2027,12,20),None,'2028-01-31'),
    ('다음 달 말일까지',date(2028,1,31),None,'2028-02-29'),
    ('내년 6월',date(2026,11,1),None,'2027-06-30'),
    ('내년 1월 중',date(2026,11,1),None,'2027-01-31'),
    ('12월 중순까지',date(2026,11,1),None,None),
    ('10월 첫 주',date(2026,9,1),'2026-10-02','2026-10-02'),
    ('내일까지',date(2026,12,31),None,'2027-01-01'),
    ('다음 날',date(2026,11,1),'2026-12-18','2026-12-18'),
    (None,date(2026,11,1),'bad',None),
])
def test_explicit_deadline_resolution_preserves_uncertain_event_dates(text,day,suggested,expected):
    assert deadline(text,day,suggested)==expected
