"""Source-only index candidates; no quiz questions or labels enter selection."""
from collections import OrderedDict


def section_balanced(passages, limit=64):
    """Spread a fixed budget across sections and positions within each section.

    Round-robin quotas avoid giving long introductory sections the whole budget.
    Within a section, evenly spaced positions retain later material too.
    """
    if limit < 1:
        raise ValueError('Positive passage budget required')
    if len({p['id'] for p in passages}) != len(passages):
        raise ValueError('Duplicate passage IDs')
    sections = OrderedDict()
    for p in passages:
        sections.setdefault(p.get('heading', ''), []).append(p)
    quotas = dict.fromkeys(sections, 0)
    remaining = min(limit, len(passages))
    while remaining:
        for heading, group in sections.items():
            if remaining and quotas[heading] < len(group):
                quotas[heading] += 1
                remaining -= 1
    selected = set()
    for heading, group in sections.items():
        quota = quotas[heading]
        if quota == 1:
            selected.add(group[(len(group)-1)//2]['id'])
        elif quota > 1:
            for i in range(quota):
                selected.add(group[i*(len(group)-1)//(quota-1)]['id'])
    return [p for p in passages if p['id'] in selected]
