"""Resolve explicit deadline periods with the conversation date; retain ambiguous wording."""
import calendar
import re
from datetime import date, timedelta


def valid_date(value):
    try:
        return date.fromisoformat(value).isoformat() if value else None
    except (ValueError, TypeError):
        return None


def month_end(year, month):
    return date(year, month, calendar.monthrange(year, month)[1]).isoformat()


def deadline(text: str | None, day: date, suggested: str | None) -> str | None:
    raw = re.sub(r'\s+', '', text or '').rstrip('.。')
    # These refer directly to the conversation day. '다음 날' may refer to an event instead.
    for word, offset in [('오늘', 0), ('내일', 1), ('모레', 2)]:
        if raw in (word, word+'까지', word+'중', word+'안에'):
            try:
                return (day+timedelta(days=offset)).isoformat()
            except OverflowError:
                return valid_date(suggested)
    # A month-only deadline means no later than that month's end, not an invented appointment.
    suffix = r'(?:말(?:일)?|중|안(?:에)?|내)?(?:까지)?'
    relative = re.fullmatch(r'(이번달|이달|다음달|내달|다다음달)'+suffix, raw)
    if relative:
        offset = {'이번달':0,'이달':0,'다음달':1,'내달':1,'다다음달':2}[relative[1]]
        index = day.year*12+day.month-1+offset
        year, month = index//12, index%12+1
        if 1 <= year <= 9999:
            return month_end(year, month)
    absolute = re.fullmatch(r'(?:(내년|올해|금년|\d{4}년))?(\d{1,2})월'+suffix, raw)
    if absolute:
        year_word, month = absolute[1], int(absolute[2])
        year = day.year+1 if year_word=='내년' else int(year_word[:-1]) if year_word and year_word[:-1].isdigit() else day.year
        # Without a year a later conversation can refer to an upcoming month across New Year.
        if year_word is None and month < day.month:
            year += 1
        if 1 <= month <= 12 and 1 <= year <= 9999:
            return month_end(year, month)
    return valid_date(suggested)
