"""Measure the actual Windows Python worker tree, not just the venv launcher."""
import argparse
import json
from pathlib import Path
import time
import psutil

def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--out',required=True)
    a=p.parse_args(); root=psutil.Process(a.pid); identity=root.create_time()
    peak_rss=peak_private=0;count=0
    out=Path(a.out)
    with out.open('x',encoding='utf-8') as f:
        while psutil.pid_exists(a.pid):
            try:
                if root.create_time()!=identity:break
                rss=private=0;children=[]
                for child in [root,*root.children(recursive=True)]:
                    try:
                        m=child.memory_info();rss+=m.rss;private+=getattr(m,'private',m.vms)
                        children.append(dict(pid=child.pid,rss=m.rss,private=getattr(m,'private',m.vms)))
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                peak_rss=max(peak_rss,rss);peak_private=max(peak_private,private);count+=1
                f.write(json.dumps(dict(time=time.time(),rss=rss,private=private,
                          available=psutil.virtual_memory().available,processes=children))+'\n');f.flush()
            except psutil.NoSuchProcess:break
            time.sleep(1)
    out.with_suffix('.summary.json').write_text(json.dumps(dict(samples=count,peak_tree_rss=peak_rss,
            peak_tree_private=peak_private,method='simultaneous process-tree sum at 1s, includes launcher, not historical peak sum'),indent=2),encoding='utf-8')

if __name__=='__main__':main()
