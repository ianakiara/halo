"""Local checks before blind calls. No test or model access."""
import re
from collections import Counter

# Extra screening for human-readable rubric leakage, mixed topics and shortcuts.
HINT=re.compile(r'\b(?:ground truth|gold label|suggested (?:decision|label)|classify (?:me|this)|(?:assign|choose|use) (?:a |the )?(?:label|score)|(?:urgency|churn|cancellation risk|risk of leaving|next action|needs human|topic|category)(?: score| level)?\s*(?:=|:|is|of)\s*(?:[0-3]\b|true\b|false\b|request|escalat|billing|refund)|ending [AB]\b|sample nonce|missing detail is|everything else stays the same|nothing else is missing|authorized person intervene)\b',re.I)
CONTACT=re.compile(r'\b(?:\d{1,4}\s+(?:[a-z]+\s+){1,3}(?:street|drive|road|avenue|lane|boulevard)|(?:[a-z]+[0-9]*)\s+(?:at|\(at\))\s+[a-z]+\s+(?:dot|\.)\s+(?:com|net|org)|(?:ssn|passport|social security|card number)\s*(?:is|:|#)?\s*\w*\d+)\b',re.I)
# Match rewrites using content words. These are collision flags, not proof of equivalence.
ALIASES={v:k for k,vs in {
    'invoice':'invoice bill statement'.split(), 'refund':'reimburse refund repayment reimbursement'.split(),
    'package':'parcel shipment package consignment'.split(), 'missing':'missing absent lost'.split(),
    'duplicate':'duplicate duplicated twice double'.split(),'leave':'leave cancel quit switch'.split(),
    'broken':'broken faulty malfunctioning defective'.split(), 'login':'login signin'.split(),
    'update':'change update alter modify'.split(),'today':'today tonight'.split(),
    'send':'send provide supply share'.split(),'required':'essential necessary required'.split()
}.items() for v in vs}
SKIP=set('i you we me my our your this that with for from into what please could would have has had thank thanks hello agent there help some need like know will before after they their them about which more when with here'.split())
def tokens(s):
    return Counter(ALIASES.get(w,w) for w in re.findall(r"[a-z0-9]+",s.lower()) if len(w)>3 and w not in SKIP)
def screen(rows,corpus):
    for row in rows:
        thread=row['state']['thread']
        content=' '.join(t['text'] for t in thread)
        if CONTACT.search(content):raise ValueError('personal detail')
        if HINT.search(content):raise ValueError('label or prompt echo')
        w=tokens(content)
        if len(w)>=12:
            for text,_ in corpus:
                v=tokens(text)
                common=sum((w&v).values())
                if common / max(sum(w.values()),sum(v.values()))>=.84:
                    raise ValueError('similar content')
    # The two siblings are intentionally similar. Never deduplicate them against each other.
    if tokens(rows[0]['state']['thread'][-1]['text'])==tokens(rows[1]['state']['thread'][-1]['text']):
        raise ValueError('no meaningful change')

