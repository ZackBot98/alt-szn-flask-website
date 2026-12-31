#!/usr/bin/env python3
"""Puts finished videos into the owner's Buffer for TikTok, and schedules them to post by themselves.
The owner asked for automatic posting on 2026-12-28. A video with an open question in post.md stays a draft.

  python3 buffer.py status         is TikTok connected, and every recent video: when it was made (Eastern), when it posts or posted, and its story
  python3 buffer.py stats          views, seconds watched, likes, comments and shares of every posted video
  python3 buffer.py story <slug>   is this story new? Reads post.md; run it before making the video. draft and schedule check it again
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

PAGE = 50  # posts per request

def posts(org, channel):
    """Every post, newest first, page by page: an old story must not drop out of the record."""
    q = 'query($o:OrganizationId!,$c:[ChannelId!],$a:String){posts(first:%d,after:$a,input:{organizationId:$o,filter:{channelIds:$c},sort:[{field:createdAt,direction:desc}]}){pageInfo{hasNextPage endCursor} edges{node{id status text createdAt dueAt sentAt externalLink error{message}}}}}' % PAGE
    out, after = [], None
    while True:
        r = ask(q, o=org, c=[channel['id']], a=after)['posts']; out += [e['node'] for e in r['edges']]
        if not r['pageInfo']['hasNextPage']: return out
        after = r['pageInfo']['endCursor']

def status():
    org, channel = tiktok(); print('Connected to TikTok:', channel['name']); there = posts(org, channel); told = stories(there)
    for p, o in zip(there, told):
        t, made = when(p), datetime.fromisoformat(p['createdAt'].replace('Z', '+00:00')).astimezone(NY)
        print(f"  made {made:%Y-%m-%d %H:%M}  {p['status']:10} {t.strftime('%a %b %d %I:%M %p ET') if t else '':24} {o['story'] or '(no story note)'}  /  {words(p['text'])[:90]}", p['externalLink'] or '', 'ERROR: ' + p['error']['message'] if p['error'] else '')
    print('Told before Buffer was used:'); [print(f"  {o['when']:%Y-%m-%d}  {o['story']}") for o in told[len(there):]]

def stats():
    org, channel = tiktok(); sent = [p for p in posts(org, channel) if p['status'] == 'sent']
    print('Posted (Eastern)   views  avg seconds  likes  comments  shares  numbers from')
    for i in range(0, len(sent), 20):
        part = sent[i:i + 20]
        r = ask('query(' + ','.join(f'$a{n}:PostInput!' for n in range(len(part))) + '){' + ' '.join(f'a{n}:post(input:$a{n}){{metricsUpdatedAt metrics{{type value}}}}' for n in range(len(part))) + '}', **{f'a{n}': dict(id=p['id']) for n, p in enumerate(part)})
        for n, p in enumerate(part):
            q = r[f'a{n}']; m = {x['type']: x['value'] for x in q['metrics'] or []}; read = q['metricsUpdatedAt'] and datetime.fromisoformat(q['metricsUpdatedAt'].replace('Z', '+00:00')).astimezone(NY)
            if not m or not read or read < when(p): print(f"{when(p):%Y-%m-%d %H:%M}   no numbers yet                                                  {words(p['text'])[:60]}"); continue
            print(f"{when(p):%Y-%m-%d %H:%M} {m.get('views', 0):7.0f} {m.get('averageTimeWatched', 0):12.1f} {m.get('reactions', 0):6.0f} {m.get('comments', 0):9.0f} {m.get('shares', 0):7.0f}  {read:%b %d %H:%M}   {words(p['text'])[:60]}")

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

# Which story a video tells is kept in a private note on its Buffer post: "Story: Mt. Gox | wallets move $1.66 billion [mt-gox-moves]".
COMMON = set('''the and for with from into its his her their this that was were are has have had not but one two three all just now still after before over under more most than
    bitcoin btc crypto cryptocurrency coin coins altcoin altcoins token tokens blockchain exchange exchanges wallet wallets price prices market markets money dollar dollars million billion trillion thousand percent
    yet says said new first biggest largest day days week weeks month months year years number numbers data news story scam scams scammer scammers hack hacked stolen lost moves move moved court police customers people company
    january february march april may june july august september october november december jan feb mar apr jun jul aug sep oct nov dec'''.split())

def names(s):
    return {w for w in re.findall(r'[a-z0-9]{3,}', s.lower().replace("'s", '')) if w not in COMMON and not w.isdigit()}

def field(slug, name):
    m = re.search(rf'^\*\*{name}:?\*\*:?[ \t]*(\S.*)$', open(f'{R}/videos/{slug}/post.md', encoding='utf8').read(), re.M | re.I); return m[1].strip() if m else ''

def story_line(slug):
    s = field(slug, 'Story')
    if not re.match(r'[^|]{2,60} \| .{8,140}$', s): sys.exit('post.md needs a line like "**Story:** Mt. Gox | wallets move $1.66 billion in Bitcoin": who or what it is about, by name, then what happened.')
    return s

def stories(there):
    """Every story told so far: from the notes in Buffer, and topics.md for videos that never went through Buffer."""
    out = []
    for i in range(0, len(there), 20):
        part = there[i:i + 20]
        q = 'query(' + ','.join(f'$a{n}:CollaborationNotesInput!' for n in range(len(part))) + '){' + ' '.join(f'a{n}:collaborationNotes(first:20,input:$a{n}){{edges{{node{{text}}}}}}' for n in range(len(part))) + '}'
        r = ask(q, **{f'a{n}': dict(subject=dict(postId=p['id'])) for n, p in enumerate(part)})
        for n, p in enumerate(part):
            t = next((e['node']['text'][7:] for e in r[f'a{n}']['edges'] if e['node']['text'].startswith('Story: ')), '')
            m = re.match(r'(.*?)(?: \[([\w-]+)\])?$', t, re.S); out.append(dict(id=p['id'], story=m[1], slug=m[2] or '', caption=words(p['text']), status=p['status'], when=when(p)))
    known = {o['slug'] for o in out}
    for d, slug, kind, topic in re.findall(r'^\| (\d{4}-\d\d-\d\d) \| ([\w-]+) \| (\w+) \| (.+) \|$', open(f'{R}/topics.md', encoding='utf8').read(), re.M):
        if slug not in known: out.append(dict(id=None, story=topic, slug=slug, caption='', status='not in Buffer', when=datetime.fromisoformat(d).replace(tzinfo=NY)))
    return out

def same_story(new, old):
    """Shares a name with the other story's subject, or most of what happened. Errs on the side of asking."""
    who, what = (x.strip() for x in new.split('|', 1)); told = names(old['story'] + ' ' + old['slug'].replace('-', ' ') + ' ' + old['caption'])
    subject = old['story'].split('|')[0].strip()
    return bool(names(who) & told or ('|' in old['story'] and names(subject) & names(new)) or who.lower() == subject.lower() or len(names(what) & told) >= 3)

UPDATE_RULES = 'the post text must start with "Update:"', 'one of the first two spoken lines must say "update"', "the first scene must show a tag that says 'Update'"

def check_story(slug, there, me=None, early=False):
    """Stops at a repeat. Returns a line that says why this video is fine."""
    new = story_line(slug); hits = [o for o in stories(there) if (me is None or o['id'] != me) and o['slug'] != slug and same_story(new, o)]
    show = lambda o: f"  {o['when']:%b %d} ({o['status']}): {o['story'] or o['caption']}" if o['when'] else f"  ({o['status']}): {o['story'] or o['caption']}"
    listing = '\n'.join(map(show, hits)); update, other = field(slug, 'Update'), field(slug, 'Not the same')
    if update:
        if not any(o['status'] == 'sent' for o in hits): sys.exit('This is marked as an update, but no earlier video on this story has been posted' + (f':\n{listing}\nIf it is waiting to post, pick another topic and tell the owner.' if hits else '. Name the story the way buffer.py status does, or remove the Update line.'))
        what = lambda s: names(s.split('|', 1)[-1])
        again = [o for o in hits if o['story'] and len(what(new) & what(o['story'])) >= max(2, .6 * len(what(new)))]
        if again: sys.exit("STOP, this update says what we already told:\n" + '\n'.join(map(show, again)) + "\nOnly make an update when something new has happened since.")
        if early and not os.path.exists(f'{R}/videos/{slug}/scenes.js'): return f'Update to an earlier story:\n{listing}\nAn update has to say so: ' + '; '.join(UPDATE_RULES) + '.'
        said = ' '.join(re.sub(r'\{[^=}]*=([^}]*)\}', r'\1', l.split('|', 2)[-1]) for l in open(f'{R}/videos/{slug}/script.txt', encoding='utf8').read().strip().splitlines()[:2])
        missing = [n for n, ok in zip(UPDATE_RULES, (post_text(slug).startswith('Update:'), 'update' in said.lower(), bool(re.search(r"tag\('Update", open(f'{R}/videos/{slug}/scenes.js', encoding='utf8').read())))) if not ok]
        if missing: sys.exit('An update has to say so: ' + '; '.join(missing) + '.')
        return f'Update to an earlier story, and marked as one:\n{listing}'
    if hits and not other: sys.exit(f'STOP, this looks like a story we already told:\n{listing}\nPick another topic. If something new happened since that video was posted, make it an update (PLAYBOOK, "Same story twice"). If it really is a different story, add "**Not the same:** why" to post.md.')
    return f'Similar to an earlier story, but different ({other}):\n{listing}' if hits else 'New story.'

def record(p, slug):
    """Makes sure the post carries its story note. Without it a later run could repeat the story."""
    if any(o['story'] for o in stories([p]) if o['id'] == p['id']): return
    r = ask('mutation($i:CreateCollaborationNoteInput!){createCollaborationNote(input:$i){__typename ...on InvalidInputError{message} ...on LimitReachedError{message} ...on CollaborationNoteThreadClosedError{message}}}',
        i=dict(subject=dict(postId=p['id']), text=f'Story: {story_line(slug)} [{slug}]'))['createCollaborationNote']
    if r['__typename'] != 'CreateCollaborationNoteSuccess': sys.exit(f"Left as a draft: Buffer did not save the story note ({r.get('message')}), so a later video could repeat this story. Tell the owner.")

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
    check_story(slug, there, me=p['id']); record(p, slug)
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
    print(check_story(slug, posts(org, channel)))
    data, b64 = open(video, 'rb').read(), lambda s: base64.b64encode(s.encode()).decode()
    asset = call('https://uploads.buffer.com/uploads', data, {'Tus-Resumable': '1.0.0', 'Content-Type': 'application/offset+octet-stream', 'Upload-Length': str(len(data)), 'Upload-Metadata': f'filename {b64(slug + ".mp4")},organizationId {b64(org)}'})
    if asset.get('size') != len(data) or asset.get('status') == 'failed': sys.exit(f'The upload did not arrive whole: {asset}')
    r = ask('mutation($i:CreatePostInput!){createPost(input:$i){' + RESULT + '}}',
        i=dict(channelId=channel['id'], text=text, assets=[dict(video=dict(id=asset['id']))], mode='addToQueue', schedulingType='automatic', saveToDraft=True, aiAssisted=True, metadata=dict(tiktok=dict(isAiGenerated=AI_LABEL))))['createPost']
    if r['__typename'] != 'PostActionSuccess': sys.exit(f"Buffer did not save the draft: {r['__typename']}: {r.get('message')}")
    p = r['post']; print(f"Saved as a {p['status']} for {channel['name']}: {p['text']}\nAI-generated label: {(p['metadata'] or {}).get('isAiGenerated')}\nIt posts only once it is scheduled: buffer.py schedule {slug}")
    if p['status'] != 'draft': sys.exit('WARNING: this was not saved as a draft. Tell the owner right away.')
    record(p, slug)

if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['status']: status()
    elif a == ['stats']: stats()
    elif len(a) == 2 and a[0] == 'story': print(check_story(a[1], posts(*tiktok()), early=True))
    elif len(a) == 2 and a[0] == 'draft': draft(a[1])
    elif len(a) == 2 and a[0] == 'text': retext(a[1])
    elif len(a) == 2 and a[0] == 'schedule': schedule(a[1])
    elif len(a) == 2 and a[0] == 'breaking': schedule(a[1], rush_slot)
    else: print(__doc__)
