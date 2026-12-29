#!/usr/bin/env python3
"""Puts finished videos into the owner's Buffer for TikTok, and schedules them to post by themselves.
The owner asked for automatic posting on 2026-12-28. A video with an open question in post.md stays a draft.

  python3 buffer.py status         is TikTok connected, and every recent video: the day it was made (Eastern), and when it posts or posted
  python3 buffer.py draft <slug>   upload out/<slug>/<slug>.mp4 and save it as a draft, with the text from post.md
  python3 buffer.py text <slug>    put the new text from post.md on a draft that is already there; the video stays
  python3 buffer.py schedule <slug>  let the draft post by itself today, at 6:30pm Eastern, or 4:30pm if something else posts around then
  python3 buffer.py breaking <slug>  for breaking news only: let the draft post in about 15 minutes, away from other posts

There is no key here: the environment's network secrets for api.buffer.com and uploads.buffer.com add it to each request."""
import base64, json, os, re, sys, urllib.error, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
R = os.path.dirname(os.path.abspath(__file__))
ACCOUNT = 'thealtsignal1'  # the TikTok these videos are for; any other account in the owner's Buffer is left alone
AI_LABEL = False  # TikTok's AI-generated label: off since 2026-12-29, at the owner's request
NY = ZoneInfo('America/New_York')
SLOTS = ((18, 30), (16, 30))  # both before the Fear & Greed index changes at midnight UTC
NOTICE, SPACING = timedelta(minutes=45), timedelta(minutes=90)  # time for the owner to step in; gap between two posts
RUSH_NOTICE, RUSH_SPACING, RUSH_WAIT, DAY_LIMIT = timedelta(minutes=15), timedelta(minutes=45), timedelta(hours=2), 3  # breaking news
RESULT = '__typename ...on PostActionSuccess{post{id status text dueAt schedulingType sharedNow metadata{...on TiktokPostMetadata{isAiGenerated}} assets{...on VideoAsset{id}}}} ...on NotFoundError{message} ...on UnauthorizedError{message} ...on UnexpectedError{message} ...on RestProxyError{message} ...on LimitReachedError{message} ...on InvalidInputError{message}'

def call(url, body, headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={'user-agent': 'video-studio', **headers}), timeout=120) as r: return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403): sys.exit('Buffer refused the key. The owner needs to renew it in the environment settings (network secrets).')
        sys.exit(f'Buffer answered HTTP {e.code}: {e.read().decode(errors="replace")[:300]}')
    except urllib.error.URLError as e: sys.exit(f'Could not reach Buffer: {e.reason}')

def ask(query, **variables):
    d = call('https://api.buffer.com', json.dumps(dict(query=query, variables=variables)).encode(), {'content-type': 'application/json'})
    if d.get('errors'): sys.exit('Buffer says: ' + '; '.join(e['message'] for e in d['errors']))
    return d['data']

def tiktok():
    """thealtsignal's TikTok account and its organization. Stops if it isn't connected."""
    found = [(o['id'], c) for o in ask('{account{organizations{id}}}')['account']['organizations']
             for c in ask('query($o:OrganizationId!){channels(input:{organizationId:$o}){id name service isDisconnected isLocked}}', o=o['id'])['channels'] if c['service'] == 'tiktok' and c['name'] == ACCOUNT]
    if not found: sys.exit(f'The TikTok account {ACCOUNT} is not connected to Buffer. The owner needs to add it in Buffer under Channels, or say if it was renamed.')
    org, channel = found[0]
    if channel['isDisconnected'] or channel['isLocked']: sys.exit(f"Buffer has lost its link to TikTok ({channel['name']}). The owner needs to reconnect it in Buffer.")
    return org, channel

def posts(org, channel):
    q = 'query($o:OrganizationId!,$c:[ChannelId!]){posts(first:50,input:{organizationId:$o,filter:{channelIds:$c},sort:[{field:createdAt,direction:desc}]}){edges{node{id status text createdAt dueAt sentAt externalLink error{message}}}}}'
    return [e['node'] for e in ask(q, o=org, c=[channel['id']])['posts']['edges']]

def status():
    org, channel = tiktok(); print('Connected to TikTok:', channel['name'])
    for p in posts(org, channel):
        t, made = when(p), datetime.fromisoformat(p['createdAt'].replace('Z', '+00:00')).astimezone(NY)
        print(f"  made {made:%Y-%m-%d %H:%M}  {p['status']:10} {t.strftime('%a %b %d %I:%M %p ET') if t else '':24} {words(p['text'])[:110]}", p['externalLink'] or '', 'ERROR: ' + p['error']['message'] if p['error'] else '')

def when(p):
    t = p['sentAt'] or p['dueAt']
    return datetime.fromisoformat(t.replace('Z', '+00:00')).astimezone(NY) if t else None

def slot(now, busy):
    """The first posting time today that leaves the owner notice and is clear of other posts, or None."""
    for h, m in SLOTS:
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if t - now >= NOTICE and all(abs(t - b) >= SPACING for b in busy): return t

def post_text(slug):
    m = re.search(r'^\*\*Post:\*\* (.+)$', open(f'{R}/videos/{slug}/post.md', encoding='utf8').read(), re.M); text = m[1].strip() if m else ''
    if not text or len(text) > 150 or not 3 <= len(re.findall(r'#\w+', text)) <= 5: sys.exit(f'post.md needs a "**Post:** ..." line of at most 150 characters (now {len(text)}) with 3 to 5 hashtags. TikTok allows no more than 5.')
    return text

def words(text):
    """The text without its hashtags: how a video is recognized when only its hashtags changed."""
    return ' '.join(re.sub(r'#\w+', '', text).split())

def rush_slot(now, busy):
    """For breaking news: the first time from 15 minutes on that is clear of other posts, or None. Never a fourth post in a day."""
    t, end = (now + RUSH_NOTICE + timedelta(minutes=1)).replace(second=0, microsecond=0), now + RUSH_WAIT
    while t <= end:
        if all(abs(t - b) >= RUSH_SPACING for b in busy) and sum(b.date() == t.date() for b in busy) < DAY_LIMIT: return t
        t += timedelta(minutes=5)

def the_draft(text, there):
    same = [p for p in there if words(p['text']) == words(text)]
    if len(same) != 1 or same[0]['status'] != 'draft': sys.exit(f"Nothing changed: expected one draft with these words, found {[p['status'] for p in same] or 'none'}.")
    return same[0]

def edit(p, **change):
    r = ask('mutation($i:EditPostInput!){editPost(input:$i){' + RESULT + '}}', i=dict(id=p['id'], **change))['editPost']
    if r['__typename'] != 'PostActionSuccess': sys.exit(f"Buffer did not change the draft: {r['__typename']}: {r.get('message')}")
    return r['post']

def schedule(slug, pick=slot):
    text = post_text(slug); note = re.search(r'^\*\*Check before posting:?\*\*:?\s*(.*)$', open(f'{R}/videos/{slug}/post.md', encoding='utf8').read(), re.M | re.I)
    if note: sys.exit(f'Left as a draft for the owner, because post.md still has an open question: {note[1]}')
    org, channel = tiktok(); there = posts(org, channel); p = the_draft(text, there)
    if p['text'] != text: sys.exit(f'Left as a draft: its text in Buffer differs from post.md. Run buffer.py text {slug} first.')
    t = pick(datetime.now(NY), [when(x) for x in there if x['status'] != 'draft' and when(x)])
    if not t: sys.exit('Left as a draft for the owner: no free posting time is left, and the facts may be out of date later.')
    q = edit(p, mode='customScheduled', dueAt=t.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000Z'), schedulingType='automatic', saveToDraft=False)
    good = q['status'] == 'scheduled' and q['dueAt'] and when(dict(sentAt=None, dueAt=q['dueAt'])) == t and not q['sharedNow'] and q['text'] == text and q['assets'] and (q['metadata'] or {}).get('isAiGenerated') == AI_LABEL
    if not good:
        q = edit(p, saveToDraft=True); sys.exit(f"WARNING: Buffer did not schedule it as asked, so it was put back. It is now: {q['status']}. Tell the owner.")
    print(f"Scheduled for {channel['name']}: {t.strftime('%a %b %d, %I:%M %p Eastern')}. It posts by itself. The owner can stop or move it in Buffer until then.")

def retext(slug):
    text = post_text(slug); org, channel = tiktok(); p = the_draft(text, posts(org, channel))
    if p['text'] == text: sys.exit('That draft already has this text.')
    q = edit(p, text=text, saveToDraft=True); print(f"Text changed on the {q['status']}: {q['text']}")
    if q['status'] != 'draft': sys.exit('WARNING: this is no longer a draft. Tell the owner right away.')

def draft(slug):
    video, folder = f'{R}/out/{slug}/{slug}.mp4', f'{R}/videos/{slug}'
    if not os.path.exists(video): sys.exit(f'No finished video for {slug}. Run build.py final {slug}.')
    if any(os.path.getmtime(video) < os.path.getmtime(f'{folder}/{f}') for f in ('scenes.js', 'script.txt')): sys.exit(f'{slug}.mp4 is older than its script or scenes. Run build.py final {slug} again.')
    text = post_text(slug); org, channel = tiktok()
    same = [p for p in posts(org, channel) if words(p['text']) == words(text)]
    if same: sys.exit(f"Already in Buffer ({same[0]['status']}). Nothing sent.")
    data, b64 = open(video, 'rb').read(), lambda s: base64.b64encode(s.encode()).decode()
    asset = call('https://uploads.buffer.com/uploads', data, {'Tus-Resumable': '1.0.0', 'Content-Type': 'application/offset+octet-stream', 'Upload-Length': str(len(data)), 'Upload-Metadata': f'filename {b64(slug + ".mp4")},organizationId {b64(org)}'})
    if asset.get('size') != len(data) or asset.get('status') == 'failed': sys.exit(f'The upload did not arrive whole: {asset}')
    r = ask('mutation($i:CreatePostInput!){createPost(input:$i){' + RESULT + '}}',
        i=dict(channelId=channel['id'], text=text, assets=[dict(video=dict(id=asset['id']))], mode='addToQueue', schedulingType='automatic', saveToDraft=True, aiAssisted=True, metadata=dict(tiktok=dict(isAiGenerated=AI_LABEL))))['createPost']
    if r['__typename'] != 'PostActionSuccess': sys.exit(f"Buffer did not save the draft: {r['__typename']}: {r.get('message')}")
    p = r['post']; print(f"Saved as a {p['status']} for {channel['name']}: {p['text']}\nAI-generated label: {(p['metadata'] or {}).get('isAiGenerated')}\nIt posts only once it is scheduled: buffer.py schedule {slug}")
    if p['status'] != 'draft': sys.exit('WARNING: this was not saved as a draft. Tell the owner right away.')

if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['status']: status()
    elif len(a) == 2 and a[0] == 'draft': draft(a[1])
    elif len(a) == 2 and a[0] == 'text': retext(a[1])
    elif len(a) == 2 and a[0] == 'schedule': schedule(a[1])
    elif len(a) == 2 and a[0] == 'breaking': schedule(a[1], rush_slot)
    else: print(__doc__)
