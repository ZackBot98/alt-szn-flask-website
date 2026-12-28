#!/usr/bin/env python3
"""Puts finished videos into the owner's Buffer as TikTok drafts. It can't post: the owner approves each draft in Buffer.

  python3 buffer.py status         is TikTok connected, and what is waiting
  python3 buffer.py draft <slug>   upload out/<slug>/<slug>.mp4 and save it as a draft, with the text from post.md
  python3 buffer.py text <slug>    put the new text from post.md on a draft that is already there; the video stays

There is no key here: the environment's network secrets for api.buffer.com and uploads.buffer.com add it to each request."""
import base64, json, os, re, sys, urllib.error, urllib.request
R = os.path.dirname(os.path.abspath(__file__))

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
    """The connected TikTok account and its organization. Stops if there isn't exactly one."""
    found = [(o['id'], c) for o in ask('{account{organizations{id}}}')['account']['organizations']
             for c in ask('query($o:OrganizationId!){channels(input:{organizationId:$o}){id name service isDisconnected isLocked}}', o=o['id'])['channels'] if c['service'] == 'tiktok']
    if not found: sys.exit('TikTok is not connected to Buffer yet. The owner needs to add it in Buffer under Channels.')
    if len(found) > 1: sys.exit('More than one TikTok account is connected: ' + ', '.join(c['name'] for _, c in found))
    org, channel = found[0]
    if channel['isDisconnected'] or channel['isLocked']: sys.exit(f"Buffer has lost its link to TikTok ({channel['name']}). The owner needs to reconnect it in Buffer.")
    return org, channel

def posts(org, channel):
    q = 'query($o:OrganizationId!,$c:[ChannelId!]){posts(first:50,input:{organizationId:$o,filter:{channelIds:$c}}){edges{node{id status text dueAt}}}}'
    return [e['node'] for e in ask(q, o=org, c=[channel['id']])['posts']['edges']]

def status():
    org, channel = tiktok(); print('Connected to TikTok:', channel['name'])
    for p in posts(org, channel): print(f"  {p['status']:10} {p['dueAt'] or '':25} {p['text'][:80]}")

def post_text(slug):
    m = re.search(r'^\*\*Post:\*\* (.+)$', open(f'{R}/videos/{slug}/post.md', encoding='utf8').read(), re.M); text = m[1].strip() if m else ''
    if not text or len(text) > 150 or not 3 <= len(re.findall(r'#\w+', text)) <= 5: sys.exit(f'post.md needs a "**Post:** ..." line of at most 150 characters (now {len(text)}) with 3 to 5 hashtags. TikTok allows no more than 5.')
    return text

def words(text):
    """The text without its hashtags: how a video is recognized when only its hashtags changed."""
    return ' '.join(re.sub(r'#\w+', '', text).split())

def retext(slug):
    text = post_text(slug); org, channel = tiktok()
    same = [p for p in posts(org, channel) if words(p['text']) == words(text)]
    if len(same) != 1 or same[0]['status'] != 'draft': sys.exit(f"Nothing changed: expected one draft with these words, found {[p['status'] for p in same] or 'none'}.")
    if same[0]['text'] == text: sys.exit('That draft already has this text.')
    r = ask('mutation($i:EditPostInput!){editPost(input:$i){__typename ...on PostActionSuccess{post{status text}} ...on NotFoundError{message} ...on UnauthorizedError{message} ...on UnexpectedError{message} ...on RestProxyError{message} ...on LimitReachedError{message} ...on InvalidInputError{message}}}',
        i=dict(id=same[0]['id'], text=text, saveToDraft=True))['editPost']
    if r['__typename'] != 'PostActionSuccess': sys.exit(f"Buffer did not change the draft: {r['__typename']}: {r.get('message')}")
    print(f"Text changed on the {r['post']['status']}: {r['post']['text']}")
    if r['post']['status'] != 'draft': sys.exit('WARNING: this is no longer a draft. Tell the owner right away.')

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
    r = ask('mutation($i:CreatePostInput!){createPost(input:$i){__typename ...on PostActionSuccess{post{id status text metadata{...on TiktokPostMetadata{isAiGenerated}}}} ...on NotFoundError{message} ...on UnauthorizedError{message} ...on UnexpectedError{message} ...on RestProxyError{message} ...on LimitReachedError{message} ...on InvalidInputError{message}}}',
        i=dict(channelId=channel['id'], text=text, assets=[dict(video=dict(id=asset['id']))], mode='addToQueue', schedulingType='automatic', saveToDraft=True, aiAssisted=True, metadata=dict(tiktok=dict(isAiGenerated=True))))['createPost']
    if r['__typename'] != 'PostActionSuccess': sys.exit(f"Buffer did not save the draft: {r['__typename']}: {r.get('message')}")
    p = r['post']; print(f"Saved as a {p['status']} for {channel['name']}: {p['text']}\nAI-generated label: {(p['metadata'] or {}).get('isAiGenerated')}\nThe owner can review it in Buffer, under Drafts.")
    if p['status'] != 'draft': sys.exit('WARNING: this was not saved as a draft. Tell the owner right away.')

if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['status']: status()
    elif len(a) == 2 and a[0] == 'draft': draft(a[1])
    elif len(a) == 2 and a[0] == 'text': retext(a[1])
    else: print(__doc__)
