"""Paused R44 ledger administration. No runtime or scheduler integration."""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

GENESIS_SHA = '93e7561ced1a7f7c65b52eaef2a171a3b3dcfad2fc14e8b057de08e632deae53'
GENESIS_HEAD = '5555943cdd85ec588c38ecfd4a09cbf2ee9635aef8a619a59e68b8a050495eab'
HEX = re.compile('[0-9a-f]{64}')
ID = re.compile('[A-Za-z0-9_-]{1,96}')
LIMIT = 1 << 20
BOUND = 256
NOFOLLOW = os.O_NOFOLLOW | os.O_CLOEXEC
FLAGS = dict(round_paused=True, dispatch=False, promotion=False)
DISPOSITIONS = {'QUARANTINE_UNKNOWN', 'RECORDED_HISTORICAL_DISPOSITION'}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def canon(o):
    return (json.dumps(o, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def parse(raw):
    def pairs(seq):
        result = {}
        for k, v in seq:
            require(k not in result, 'duplicate JSON key')
            result[k] = v
        return result
    def constant(s):
        raise ValueError('invalid JSON constant '+s)
    require(len(raw) <= LIMIT, 'input too large')
    v = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    require(raw == canon(v), 'not canonical JSON')
    return v

def shape(obj, fields):
    require(isinstance(obj, dict) and set(obj) == set(fields.split()), 'unexpected schema fields')

def hexval(value):
    require(isinstance(value,str) and HEX.fullmatch(value), 'bad digest')
    return value

def ident(value):
    require(isinstance(value,str) and ID.fullmatch(value), 'bad identifier')
    return value

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')

def timestamp(value):
    t = datetime.fromisoformat(value)
    require(t.tzinfo == timezone.utc and value == t.isoformat(timespec='microseconds'), 'noncanonical UTC')
    return t

def decode(value, n):
    result = base64.b64decode(value, validate=True)
    require(len(result)==n and base64.b64encode(result).decode()==value, 'bad encoded key/signature')
    return result

def sign(prefix, private, payload):
    return base64.b64encode(private.sign(prefix+canon(payload))).decode()

def authenticate(prefix, public, envelope):
    shape(envelope, 'payload signature')
    Ed25519PublicKey.from_public_bytes(decode(public,32)).verify(
        decode(envelope['signature'],64),prefix+canon(envelope['payload']))
    return envelope['payload']

@contextmanager
def directory(path):
    p=Path(path)
    require(p.is_absolute() and '..' not in p.parts and len(p.parts)>1, 'absolute non-root directory required')
    fd=os.open('/',os.O_DIRECTORY|os.O_RDONLY|NOFOLLOW)
    try:
        for part in p.parts[1:]:
            nextfd=os.open(part,os.O_DIRECTORY|os.O_RDONLY|NOFOLLOW,dir_fd=fd)
            os.close(fd)
            fd=nextfd
        st=os.fstat(fd)
        require(st.st_uid==os.getuid() and stat.S_IMODE(st.st_mode)==0o700, 'private owner directory required')
        yield fd
    finally:
        os.close(fd)

def fingerprint(s):
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink,s.st_mode,s.st_uid

def readfd(fd, directory_fd, name, mode):
    before=os.fstat(fd)
    require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_uid==os.getuid()
            and stat.S_IMODE(before.st_mode)==mode and 0<=before.st_size<=LIMIT
            and before.st_dev==os.fstat(directory_fd).st_dev, 'unsafe proof file '+name)
    buf=bytearray()
    while len(buf)<=LIMIT:
        block=os.read(fd,min(65536,LIMIT+1-len(buf)))
        if not block:
            break
        buf.extend(block)
    require(len(buf)==before.st_size and fingerprint(os.fstat(fd))==fingerprint(before)
            and fingerprint(os.stat(name,dir_fd=directory_fd,follow_symlinks=False))==fingerprint(before),
            'file changed while reading '+name)
    return bytes(buf)

def read(d,name,mode=0o400):
    require('/' not in name and name not in ('.','..'), 'not a file component')
    fd=os.open(name,os.O_RDONLY|os.O_NONBLOCK|os.O_NOATIME|NOFOLLOW,dir_fd=d)
    try:
        return readfd(fd,d,name,mode)
    finally:
        os.close(fd)

def new(d,name,raw,mode=0o400):
    fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|NOFOLLOW,mode,dir_fd=d)
    with os.fdopen(fd,'wb') as stream:
        os.fchmod(stream.fileno(),mode)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(read(d,name,mode)==raw,'new file readback failed')

@contextmanager
def locked(d,write=False):
    fd=os.open('writer.lock',os.O_RDWR|os.O_NONBLOCK|NOFOLLOW,dir_fd=d)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        require(readfd(fd,d,'writer.lock',0o600)==b'', 'invalid lock bytes')
        yield
    finally:
        os.close(fd)

def policy_check(p):
    shape(p,'schema instance_id owner_pub controller_pub')
    require(p['schema']=='paused-writer-policy.v1','wrong policy schema')
    hexval(p['instance_id'])
    require(decode(p['owner_pub'],32)!=decode(p['controller_pub'],32),'keys must be separate')

def genesis(raw):
    require(sha(raw)==GENESIS_SHA, 'wrong exact replacement genesis')
    obj=parse(raw)
    require(obj['journal_head_sha256']==GENESIS_HEAD and all(obj[k] is v for k,v in FLAGS.items()),'invalid genesis')
    return obj

def snapshot(seq,event,previous,proofs,policy):
    return dict(schema='paused-writer-snapshot.v1',sequence=seq,event=event,previous=previous,
        genesis=GENESIS_SHA,policy=policy,dispositions=proofs,legacy_queue=None,**FLAGS)

def initialize(d, raw, policy):
    require(not os.listdir(d),'initialization needs an empty private draft directory')
    genesis(raw)
    policy_check(parse(policy))
    new(d,'genesis.json',raw)
    new(d,'policy.json',policy)
    new(d,'writer.lock',b'',0o600)
    head=canon(snapshot(0,GENESIS_HEAD,None,{},sha(policy)))
    new(d,'HEAD.json',head)
    os.fsync(d)
    return sha(head)

def check_proof(pr, permit):
    shape(pr,'schema candidate original_receipt_sha256 independent_review_sha256')
    require(pr['schema']=='paused-writer-proof.v1','wrong proof schema')
    require(ident(pr['candidate'])==permit['candidate'],'proof/candidate mismatch')
    require(hexval(pr['original_receipt_sha256'])!=hexval(pr['independent_review_sha256']),'proof roles alias')

def check_permit(env,p,policy):
    v=authenticate(b'qualia-permit.v1\0',p['owner_pub'],env)
    shape(v,'schema instance_id policy genesis permit_id expected_head candidate disposition proof issued expires')
    require(v['schema']=='paused-writer-permit.v1' and v['genesis']==GENESIS_SHA and v['policy']==policy
            and v['instance_id']==p['instance_id'], 'wrong permit scope')
    ident(v['permit_id']); ident(v['candidate']); hexval(v['proof']); hexval(v['expected_head'])
    require(v['disposition'] in DISPOSITIONS,'unsupported disposition')
    require(0 < (timestamp(v['expires'])-timestamp(v['issued'])).total_seconds() <= 3600, 'invalid permit duration')
    return v

def verify_evidence(d, proof):
    for role in ('original_receipt_sha256','independent_review_sha256'):
        pin=proof[role]
        require(sha(read(d,pin+'.evidence'))==pin,'evidence bytes do not match '+role)

def check_event(env,p,policy):
    ev=authenticate(b'qualia-commit.v1\0',p['controller_pub'],env)
    shape(ev,'schema sequence previous permit proof committed_utc')
    require(ev['schema']=='paused-writer-event.v1','wrong event schema')
    v=check_permit(ev['permit'],p,policy)
    require(sha(canon(ev['proof']))==v['proof'],'evidence digest mismatch')
    check_proof(ev['proof'],v)
    require(timestamp(v['issued'])<=timestamp(ev['committed_utc'])<timestamp(v['expires']),'expired or future commit')
    require(ev['previous']==v['expected_head'],'permit/predecessor mismatch')
    return ev,v

def replay(d, policy_digest):
    g=genesis(read(d,'genesis.json'))
    rawp=read(d,'policy.json')
    require(sha(rawp)==hexval(policy_digest),'untrusted policy')
    p=parse(rawp);policy_check(p)
    raw=read(d,'HEAD.json')
    actual=sha(raw)
    chain=[]
    while True:
        snap=parse(raw)
        seq=snap['sequence']
        require(type(seq) is int and 0<=seq<=BOUND and len(chain)<=BOUND,'invalid chain bound')
        if not seq:
            break
        stored=read(d,hexval(sha(raw))+'.snapshot')
        require(stored==raw,'head and immutable snapshot disagree')
        eraw=read(d,hexval(snap['event'])+'.event')
        require(sha(eraw)==snap['event'],'event hash mismatch')
        ev,v=check_event(parse(eraw),p,policy_digest)
        verify_evidence(d,ev['proof'])
        require(type(ev['sequence']) is int and ev['sequence']==seq and ev['previous']==snap['previous'],'bad sequence or parent')
        chain.append((sha(raw),snap,ev,v))
        before=hexval(ev['previous'])
        zero=canon(snapshot(0,GENESIS_HEAD,None,{},policy_digest))
        raw=zero if seq==1 else read(d,before+'.snapshot')
        require(sha(raw)==before,'predecessor hash mismatch')
        require(parse(raw)['sequence']==seq-1,'noncontiguous journal')
    current=snapshot(0,GENESIS_HEAD,None,{},policy_digest)
    require(raw==canon(current),'forged genesis snapshot')
    head=sha(raw); ancestors={head}; seen={}; state={}; clock=timestamp(g['created_utc'])
    for digest,snap,ev,v in reversed(chain):
        when=timestamp(ev['committed_utc'])
        require(when>=clock and v['permit_id'] not in seen and v['candidate'] not in state,'time moved backward or duplicate operation')
        clock=when
        state={**state,v['candidate']:dict(disposition=v['disposition'],proof=v['proof'])}
        current=snapshot(ev['sequence'],snap['event'],head,state,policy_digest)
        require(canon(snap)==canon(current),'expanded or forged snapshot')
        head=digest
        ancestors.add(head)
        seen[v['permit_id']]=(ev,dict(head=head,sequence=ev['sequence'],event=snap['event']))
    require(head==actual,'head mismatch')
    return p,head,current,seen,ancestors,clock


def object_write(d,ext,raw):
    name=sha(raw)+ext
    try:
        new(d,name,raw)
    except FileExistsError:
        require(read(d,name)==raw,'existing object differs')

def commit(d,policy_digest,permit,proof,private,evidence,expected_head,now=utc,inject=lambda _:None):
    p,head,current,seen,_,clock=replay(d,policy_digest)
    expected_head=hexval(expected_head)
    v=check_permit(permit,p,policy_digest)
    check_proof(proof,v)
    require(sha(canon(proof))==v['proof'],'evidence digest mismatch')
    roles=('original_receipt_sha256','independent_review_sha256')
    require(all(0 < len(evidence[k]) <= LIMIT and sha(evidence[k])==proof[k] for k in roles),
            'evidence payload does not match signed proof')
    if v['permit_id'] in seen:
        ev,receipt=seen[v['permit_id']]
        require(canon(ev['permit'])==canon(permit) and canon(ev['proof'])==canon(proof),'permit ID already used by different operation')
        require(expected_head in (v['expected_head'],head),'unrelated retry head')
        # A previous rename can be visible even if its directory sync failed.
        os.fsync(d)
        return dict(status='ALREADY_COMMITTED',**receipt,**FLAGS)
    require(v['candidate'] not in current['dispositions'],'candidate disposition already recorded')
    require(v['expected_head']==head and expected_head==head,'stale expected head')
    require(current['sequence']<BOUND,'chain cap; no automatic compaction')
    require(private.public_key().public_bytes_raw()==decode(p['controller_pub'],32),'wrong controller signing key')
    when=now()
    require(clock<=timestamp(when) and timestamp(v['issued'])<=timestamp(when)<timestamp(v['expires']),'permit expired, premature or clock rollback')
    ev=dict(schema='paused-writer-event.v1',sequence=current['sequence']+1,previous=head,permit=permit,proof=proof,committed_utc=when)
    event=canon(dict(payload=ev,signature=sign(b'qualia-commit.v1\0',private,ev)))
    state={**current['dispositions'],v['candidate']:dict(disposition=v['disposition'],proof=v['proof'])}
    s=canon(snapshot(ev['sequence'],sha(event),head,state,policy_digest))
    for k in roles:
        object_write(d,'.evidence',evidence[k])
    object_write(d,'.event',event)
    inject('event-durable')
    object_write(d,'.snapshot',s)
    os.fsync(d)
    temp='head-'+uuid.uuid4().hex+'.pending'
    new(d,temp,s)
    os.fsync(d)
    inject('before-head')
    require(sha(read(d,'HEAD.json'))==head,'head moved under lock')
    require(timestamp(when)<=timestamp(now())<timestamp(v['expires']),
            'permit expired before head publication or clock moved backward')
    os.replace(temp,'HEAD.json',src_dir_fd=d,dst_dir_fd=d)
    os.fsync(d)
    inject('after-durable-head')
    _,fresh,current,seen,_,_=replay(d,policy_digest)
    require(fresh==sha(s),'committed head readback mismatch')
    return dict(status='COMMITTED',**seen[v['permit_id']][1],**FLAGS)

def input_bytes(name, mode=0o400):
    path=Path(name)
    with directory(str(path.parent)) as d:
        return read(d,path.name,mode)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('init-draft','replay','apply'))
    cli.add_argument('--root',required=True)
    cli.add_argument('--policy-sha',required=True)
    cli.add_argument('--genesis')
    cli.add_argument('--policy')
    cli.add_argument('--expected-head')
    cli.add_argument('--permit')
    cli.add_argument('--proof')
    cli.add_argument('--original-receipt')
    cli.add_argument('--independent-review')
    cli.add_argument('--controller-key')
    cli.add_argument('--commit',action='store_true')
    a=cli.parse_args()
    with directory(a.root) as d:
        if a.mode=='init-draft':
            policy=input_bytes(a.policy)
            require(sha(policy)==hexval(a.policy_sha),'policy pin mismatch')
            result=dict(status='INITIALIZED_DRAFT',head=initialize(d,input_bytes(a.genesis),policy),**FLAGS)
        elif a.mode=='apply' and a.commit:
            require(all((a.permit,a.proof,a.controller_key,a.original_receipt,a.independent_review,a.expected_head)),'apply requires signed permit, evidence, and controller key')
            with locked(d,True):
                permit=parse(input_bytes(a.permit))
                proof=parse(input_bytes(a.proof))
                key=Ed25519PrivateKey.from_private_bytes(input_bytes(a.controller_key))
                evidence=dict(original_receipt_sha256=input_bytes(a.original_receipt),
                              independent_review_sha256=input_bytes(a.independent_review))
                result=commit(d,a.policy_sha,permit,proof,key,evidence,a.expected_head)
        else:
            require(a.expected_head is not None,'trusted external expected head required')
            with locked(d):
                _,head,s,_,_,_=replay(d,a.policy_sha)
                expected=hexval(a.expected_head)
                require(expected==head,'archive head does not match the independently pinned head: observed '+head)
                result=dict(status='REPLAY_PAUSED',head=head,sequence=s['sequence'],dispositions=s['dispositions'],**FLAGS)
        print(json.dumps(result,sort_keys=True))

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError,InvalidSignature) as e:
        print(json.dumps(dict(status='REFUSED',error=str(e) or type(e).__name__,**FLAGS)),file=sys.stderr)
        sys.exit(2)
