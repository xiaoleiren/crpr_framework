import json, pathlib, hashlib, sys
from scripts.experimental.v47.audit_horizon import horizon_check, independent_audit
root=pathlib.Path('outputs/v47')
with (root/'horizon_audit.jsonl').open('w') as f:
 for name in ['old_event_pair','gate_dev','old_integrated','fresh_pair','fresh_high']:
  folder=root/name
  cases={pathlib.Path(x['file']).stem:x['file'] for x in json.loads((folder/'protocol.json').read_text())['cases']}
  for line in (folder/'runs.jsonl').read_text().splitlines():
   d=json.loads(line)
   if not d['strict_external_success']:continue
   inst=cases[d['instance']]
   p=folder/d['audit']['trajectory']
   h=horizon_check(inst,p)
   row=dict(folder=name,instance=inst,trajectory=str(p),recorded_audit_pass=d['audit']['audit_pass'],**h)
   row['strict_audit_pass']=bool(row['recorded_audit_pass'] and h['horizon_pass'])
   f.write(json.dumps(row)+'\n');f.flush()
 for name in ['quality_dev','replan_dev']:
  for p in sorted((root/name).glob('*.npz')):
   inst=f"outputs/v42_next/inputs/{p.stem.rsplit('_',1)[0]}_i11000.npz"
   try:r=independent_audit(inst,p)
   except Exception as e:r=dict(strict_audit_pass=False,error=repr(e))
   f.write(json.dumps(dict(folder=name,source_instance=inst,**r))+'\n');f.flush()
