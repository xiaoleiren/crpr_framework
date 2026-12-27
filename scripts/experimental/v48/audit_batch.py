"""Audit all strict-success records and exact protocol source hashes.
Retained initial source snapshots explain the two intentional corrections
after development runs. Failures remain visible in raw JSONL files.
"""
import json,pathlib,hashlib
from audit_event_constraints import audit
root=pathlib.Path('outputs/v48')
with (root/'event_constraint_audit.jsonl').open('w') as out:
    for folder in sorted(root.iterdir()):
        run=folder/'runs.jsonl'
        if not run.exists():continue
        proto=json.loads((folder/'protocol.json').read_text());cases={pathlib.Path(x['file']).stem:x['file'] for x in proto.get('cases',[])}
        for line in run.read_text().splitlines():
            d=json.loads(line)
            if not d.get('strict_external_success'):continue
            p=folder/d['audit']['trajectory']
            assert d['audit']['strict_audit_pass']
            a=audit(cases[d['instance']],p)
            out.write(json.dumps(dict(folder=folder.name,mode=d['mode'],prior_strict_audit_pass=True,**a))+'\n')
checks=[]
for path in sorted(root.glob('*/protocol.json')):
    proto=json.loads(path.read_text());src=proto.get('sources',proto.get('source_hashes',{}))
    missing=[]
    for name,expected in src.items():
        p=pathlib.Path(name)
        if not p.exists():
            # replay from relative location after extraction
            suffix=name.split('/scripts/',1)[-1]
            p=pathlib.Path('scripts')/suffix
        actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        if actual!=expected:
            alt={'parking_solver.py':root/'dev_parking/parking_solver_initial.py','cut_deadlines.py':root/'dev_cut/cut_deadlines_initial.py'}.get(p.name)
            if alt and hashlib.sha256(alt.read_bytes()).hexdigest()==expected:
                missing.append(dict(file=name,status='matched_retained_initial_snapshot',snapshot=str(alt)))
            else:missing.append(dict(file=name,status='unmatched',expected=expected,actual=actual))
    checks.append(dict(protocol=str(path),num_sources=len(src),differences=missing))
(root/'protocol_source_checks.json').write_text(json.dumps(checks,indent=2))
