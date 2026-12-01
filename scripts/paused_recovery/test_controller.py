"""Independent CLI replay, crash injection, simultaneous writers, and fail-closed cases."""
import base64
from datetime import datetime,timedelta,timezone
import json,os,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import controller as c

HERE=Path(__file__).resolve().parent
GENESIS=Path(os.environ.get('QUALIA_EXACT_GENESIS',HERE.parent/'qualia-r44-replacement-ledger-20261129'/'SURGERY_STATE.json'))

class Test(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.db=self.root/'db';self.db.mkdir(mode=0o700)
        self.owner=Ed25519PrivateKey.generate()
        self.key=Ed25519PrivateKey.generate()
        b64=lambda key:base64.b64encode(key.public_key().public_bytes_raw()).decode()
        self.policy=c.canon(dict(schema='paused-writer-policy.v1',instance_id=c.sha(os.urandom(32)),
                                 owner_pub=b64(self.owner),controller_pub=b64(self.key)))
        self.pin=c.sha(self.policy)
        with c.directory(self.db) as d:
            self.g=c.initialize(d,GENESIS.read_bytes(),self.policy)
        self.marker=datetime.now(timezone.utc)
        self.owner_sig=self.owner
        self.evidence={'original_receipt_sha256':b'native candidate test receipt\n','independent_review_sha256':b'research independent test review\n'}
        self.proof=dict(schema='paused-writer-proof.v1',candidate='test-candidate',**{k:c.sha(v) for k,v in self.evidence.items()})

    def permit(self, proof=None, **kw):
        proof=self.proof if proof is None else proof
        p=dict(schema='paused-writer-permit.v1',instance_id=json.loads(self.policy)['instance_id'],
          policy=self.pin,genesis=c.GENESIS_SHA,permit_id='first',expected_head=self.g,
          candidate=proof['candidate'],disposition='QUARANTINE_UNKNOWN',proof=c.sha(c.canon(proof)),
          issued=(self.marker-timedelta(seconds=2)).isoformat(timespec='microseconds'),
          expires=(self.marker+timedelta(seconds=20)).isoformat(timespec='microseconds'))
        p.update(kw)
        return dict(payload=p,signature=c.sign(b'qualia-permit.v1\0',self.owner_sig,p))

    def apply(self, p, proof=None, now=None, inject=lambda _:None):
        with c.directory(self.db) as d,c.locked(d,True):
            return c.commit(d,self.pin,p,self.proof if proof is None else proof,self.key,self.evidence,p['payload']['expected_head'],now or c.utc,inject)

    def cli(self, cmd, *args, root=None):
        return subprocess.run([sys.executable,'-IB',str(HERE/'controller.py'),cmd,'--root',str(root or self.db),
                               '--policy-sha',self.pin,*args],capture_output=True,text=True)

    def crash(self, p, where):
        child=os.fork()
        if child==0:
            try:
                self.apply(p,inject=lambda e:os._exit(91) if e==where else None)
            except BaseException: os._exit(3)
            os._exit(4)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child,0)[1]),91)

    def test_cli_real_apply_and_fresh_directory_replay(self):
        inputs={'permit':c.canon(self.permit()),'proof':c.canon(self.proof),'controller-key':self.key.private_bytes_raw(),
                'original-receipt':self.evidence['original_receipt_sha256'],'independent-review':self.evidence['independent_review_sha256']}
        arguments=[]
        for k,v in inputs.items():
            p=self.root/k;p.write_bytes(v);p.chmod(0o400)
            arguments.extend(('--'+k,str(p)))
        a=self.cli('apply',*arguments,'--expected-head',self.g,'--commit')
        self.assertEqual(a.returncode,0,a.stderr)
        receipt=json.loads(a.stdout)
        self.assertEqual(receipt['sequence'],1)
        fresh=self.root/'fresh';shutil.copytree(self.db,fresh)
        b=self.cli('replay','--expected-head',receipt['head'],root=fresh)
        self.assertEqual(b.returncode,0,b.stderr)
        self.assertEqual(json.loads(b.stdout)['dispositions']['test-candidate']['disposition'],'QUARANTINE_UNKNOWN')
        self.assertEqual(self.cli('replay','--expected-head',self.g,root=fresh).returncode,2)

    def test_before_head_crash_leaves_old_state_and_preserves_orphans(self):
        p=self.permit();self.crash(p,'before-head')
        self.assertEqual(self.cli('replay','--expected-head',self.g).returncode,0)
        self.assertEqual(len(list(self.db.glob('*.pending'))),1)
        self.assertEqual(self.apply(p)['sequence'],1)
        self.assertEqual(len(list(self.db.glob('*.pending'))),1)

    def test_event_only_crash_leaves_old_state(self):
        p=self.permit();self.crash(p,'event-durable')
        self.assertEqual(self.cli('replay','--expected-head',self.g).returncode,0)
        self.assertTrue(list(self.db.glob('*.event')))
        self.assertEqual(self.apply(p)['sequence'],1)

    def test_after_head_lost_ack_exact_retry_survives_expiry(self):
        p=self.permit();self.crash(p,'after-durable-head')
        before=(self.db/'HEAD.json').read_bytes()
        expired=lambda:(self.marker+timedelta(hours=1)).isoformat(timespec='microseconds')
        r=self.apply(p,now=expired)
        self.assertEqual((r['status'],r['sequence']),('ALREADY_COMMITTED',1))
        self.assertEqual(before,(self.db/'HEAD.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'different operation'):
            self.apply(self.permit(disposition='RECORDED_HISTORICAL_DISPOSITION'))

    def test_expiry_during_staging_refuses_to_publish(self):
        permit=self.permit()
        before=(self.db/'HEAD.json').read_bytes()
        state={'clock':self.marker}
        def interrupt(point):
            if point=='before-head':
                state['clock']=self.marker+timedelta(seconds=20)
        with self.assertRaisesRegex(ValueError,'expired before head publication'):
            self.apply(permit,now=lambda:state['clock'].isoformat(timespec='microseconds'),inject=interrupt)
        self.assertEqual((self.db/'HEAD.json').read_bytes(),before)
        self.assertEqual(self.cli('replay','--expected-head',self.g).returncode,0)
        self.assertTrue(list(self.db.glob('*.pending')))

    def test_post_rename_fsync_failure_requires_barrier_on_exact_retry(self):
        permit=self.permit()
        head_path=self.db/'HEAD.json'
        old_head=head_path.read_bytes()
        db_stat=self.db.stat()
        real_fsync=os.fsync
        def fail_published_head(fd):
            here=os.fstat(fd)
            if (here.st_dev,here.st_ino)==(db_stat.st_dev,db_stat.st_ino) and head_path.read_bytes()!=old_head:
                raise OSError('injected post-rename directory fsync failure')
            real_fsync(fd)
        with patch.object(c.os,'fsync',side_effect=fail_published_head):
            with self.assertRaisesRegex(OSError,'injected post-rename'):
                self.apply(permit)
            published=head_path.read_bytes()
            self.assertNotEqual(published,old_head)
            self.assertEqual(json.loads(published)['sequence'],1)
            with self.assertRaisesRegex(OSError,'injected post-rename'):
                self.apply(permit)
            self.assertEqual(head_path.read_bytes(),published)
        expired=lambda:(self.marker+timedelta(hours=1)).isoformat(timespec='microseconds')
        with patch.object(c.os,'fsync',wraps=real_fsync) as barrier:
            r=self.apply(permit,now=expired)
            barrier.assert_called_once()
        self.assertEqual((r['status'],r['sequence'],r['head']),('ALREADY_COMMITTED',1,c.sha(published)))
        self.assertEqual(head_path.read_bytes(),published)
        self.assertEqual(len(list(self.db.glob('*.event'))),1)

    def test_unused_expired_permit_and_forged_signature(self):
        before=(self.db/'HEAD.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'expired'):
            self.apply(self.permit(),now=lambda:(self.marker+timedelta(minutes=2)).isoformat(timespec='microseconds'))
        self.owner_sig=Ed25519PrivateKey.generate()
        with self.assertRaises(c.InvalidSignature): self.apply(self.permit())
        self.assertEqual(before,(self.db/'HEAD.json').read_bytes())

    def test_parallel_use_same_head_only_one_commits(self):
        children=[]
        for i in range(2):
            proof={**self.proof,'candidate':f'candidate-{i}'}
            p=self.permit(proof,permit_id=f'permit-{i}')
            child=os.fork()
            if child==0:
                try: self.apply(p,proof)
                except ValueError as e: os._exit(5 if 'stale expected head' in str(e) else 3)
                except BaseException: os._exit(4)
                os._exit(0)
            children.append(child)
        self.assertEqual(sorted(os.waitstatus_to_exitcode(os.waitpid(x,0)[1]) for x in children),[0,5])
        self.assertEqual(json.loads((self.db/'HEAD.json').read_bytes())['sequence'],1)

    def test_stale_readable_archive_refused_with_newer_pinned_head(self):
        old=self.root/'old';shutil.copytree(self.db,old)
        head=self.apply(self.permit())['head']
        r=self.cli('replay','--expected-head',head,root=old)
        self.assertEqual(r.returncode,2)
        self.assertIn(self.g,r.stderr)

    def test_bad_evidence_and_hardlinked_leaf_refused(self):
        self.apply(self.permit())
        head=c.sha((self.db/'HEAD.json').read_bytes())
        leaf=next(self.db.glob('*.evidence'))
        os.link(leaf,self.db/'alias')
        self.assertEqual(self.cli('replay','--expected-head',head).returncode,2)
        (self.db/'alias').unlink()
        leaf.chmod(0o600);leaf.write_bytes(b'torn');leaf.chmod(0o400)
        self.assertEqual(self.cli('replay','--expected-head',head).returncode,2)

    def test_symlink_root_and_invented_queue_refused(self):
        alias=self.root/'alias'
        alias.symlink_to(self.db)
        self.assertEqual(self.cli('replay','--expected-head',self.g,root=alias).returncode,2)
        path=self.db/'HEAD.json'
        raw=c.canon({**json.loads(path.read_bytes()),'legacy_queue':[]})
        path.chmod(0o600);path.write_bytes(raw);path.chmod(0o400)
        self.assertEqual(self.cli('replay','--expected-head',c.sha(raw)).returncode,2)

    def test_two_events_replay_original_receipt_and_reject_torn_snapshot(self):
        p=self.permit()
        first=self.apply(p)
        next_proof={**self.proof,'candidate':'next'}
        second=self.apply(self.permit(next_proof,permit_id='second',expected_head=first['head']),next_proof)
        self.assertEqual(second['sequence'],2)
        self.assertEqual(self.apply(p)['head'],first['head'])
        self.assertEqual(self.cli('replay','--expected-head',second['head']).returncode,0)
        leaf=self.db/(first['head']+'.snapshot')
        leaf.chmod(0o600);leaf.write_bytes(b'torn');leaf.chmod(0o400)
        self.assertEqual(self.cli('replay','--expected-head',second['head']).returncode,2)

    def test_apply_is_read_only_without_commit(self):
        r=self.cli('apply','--expected-head',self.g)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout)['sequence'],0)

if __name__=='__main__':
    unittest.main(verbosity=2)
