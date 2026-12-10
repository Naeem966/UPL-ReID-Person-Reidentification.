"""Create a split manifest from a CUHK03 new-protocol detected split JSON."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--split-json',required=True,help='Detected new-protocol split export containing train/query/gallery triples'); p.add_argument('--root',required=True); p.add_argument('--output',required=True); p.add_argument('--split-index',type=int,default=0); a=p.parse_args()
    root=Path(a.root).resolve(); content=json.loads(Path(a.split_json).read_text()); split=content[a.split_index] if isinstance(content,list) else content
    records=[]
    for part in ('train','query','gallery'):
        for image,pid,cam in split[part]:
            image=Path(image)
            if image.is_absolute():
                try: image=image.relative_to(root)
                except ValueError: raise ValueError('Absolute split paths must be under the dataset root; relocate the split export first')
            if not (root/image).is_file(): raise FileNotFoundError(root/image)
            records.append({'split':part,'path':str(image),'pid':int(pid),'camera':int(cam)})
    train={r['pid'] for r in records if r['split']=='train'}; test={r['pid'] for r in records if r['split']!='train'}
    if len(train)!=767 or len(test)!=700: raise ValueError(f'Expected detected new protocol (767/700 identities), got {len(train)}/{len(test)}')
    with open(a.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','path','pid','camera']); writer.writeheader(); writer.writerows(records)

if __name__=='__main__': main()
