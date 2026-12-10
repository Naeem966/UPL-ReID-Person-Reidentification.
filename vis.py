"""Plot reliability quintiles, error-detection ROC and objective-weight trajectories."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_diagnostics(paths,out):
    fig,ax=plt.subplots()
    for p in paths:
        d=json.loads(Path(p).read_text()); groups=d['quintiles']
        ax.plot([g['group'] for g in groups],[g['mapped_accuracy_pct'] for g in groups],marker='o',label=Path(p).stem)
    ax.set(xlabel='Reliability quintile (1 = highest)',ylabel='Mapped accuracy (%)',xticks=range(1,6)); ax.legend(); fig.tight_layout(); fig.savefig(out/'reliability_quintiles.pdf'); plt.close(fig)
    fig,ax=plt.subplots()
    for p in paths:
        d=json.loads(Path(p).read_text()); c=d['curves']
        if c: ax.plot(c['fpr'],c['tpr'],label=f'{Path(p).stem} (AUC={d["AUROC_err"]:.3f})')
    ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False-positive rate',ylabel='True-positive rate'); ax.legend(); fig.tight_layout(); fig.savefig(out/'roc_error.pdf'); plt.close(fig)


def plot_weights(path,out):
    rows=[json.loads(l) for l in Path(path).read_text().splitlines()]; fig,ax=plt.subplots()
    if not rows: raise ValueError('No objective weights logged')
    for k in rows[0]['weights']: ax.plot([r['iteration'] for r in rows],[r['weights'][k] for r in rows],label=k)
    ax.set(xlabel='Training iteration',ylabel='Normalized objective weight'); ax.legend(); fig.tight_layout(); fig.savefig(out/'objective_weights.pdf'); plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--diagnostics',nargs='+'); p.add_argument('--weights'); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if a.diagnostics: plot_diagnostics(a.diagnostics,out)
    if a.weights: plot_weights(a.weights,out)
