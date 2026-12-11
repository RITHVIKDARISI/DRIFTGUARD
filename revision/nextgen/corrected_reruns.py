"""Reexecute affected real-data development studies with raw-input loading only.
No new data, selection grids, or confirmation. Prior outputs remain unchanged.
"""
import argparse,importlib,json,time
from pathlib import Path
from raw_boundary_audit import load_raw
TASKS=('sparse_override','dwm_cap','sparse_timing','timing_v2')
def main(inputs,archive,out,task):
    out.mkdir(parents=True,exist_ok=False)
    m=importlib.import_module(task);m.load=load_raw
    start=time.perf_counter()
    if task=='timing_v2':m.run(inputs,archive,out/'results',5)
    else:m.run(inputs,archive,out/'results')
    (out/'rerun_meta.json').write_text(json.dumps({'task':task,'loader':'raw_boundary_audit.load_raw','scope':'exposed development only; original selection grid, no new holdout','elapsed_seconds':time.perf_counter()-start},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);p.add_argument('task',choices=TASKS);a=p.parse_args();main(a.inputs,a.archive,a.out,a.task)
