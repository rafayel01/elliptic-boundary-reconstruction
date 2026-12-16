"""Independent mathematical verification and checkpoint-to-prediction replay.

Stages: algebra, replay, historical (optional pilot replay).
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import sympy as sp
import torch
from reconstruction import ROOT, RESULTS, REGIMES, SEEDS, NOISE, noise_levels, Residual, LISTA, load, observation, parameters, dump, mixture_predict
from solution_basis import basis, boundary

def algebra():
    z,b=sp.symbols('z b');records=[]
    for mm in [sp.Rational(1,5),sp.Rational(1,4),sp.Rational(3,10)]:
        g,u,v=[(a+mm)/(1+a*mm) for a in [sp.Rational(3,20),-sp.Rational(3,10),sp.Rational(1,4)]]
        ranks=[];columns=0
        for n in range(9):
            polynomials=[sp.Integer(1)] if n==0 else [(z+g*b)**n,sp.I*(z-g*b)*(z+g*b)**(n-1),(b+u*z)**n,(b+v*z)**n]
            matrix=sp.Matrix([[sp.expand(p).coeff(z,k).coeff(b,n-k) for p in polynomials] for k in range(n+1)])
            rank=matrix.rank();assert rank==min(n+1,4);ranks.append(rank)
            for p in polynomials:
                for a,c in [(1,-v),(1,-u),(-g,1),(-g,1)]:p=sp.expand(a*sp.diff(p,z)+c*sp.diff(p,b))
                assert p==0;columns+=1
        assert sum(ranks)==30
        records.append({'m':float(mm),'exact_homogeneous_ranks':ranks,'total_complex_dimension':sum(ranks),'PDE_columns_checked':columns})
    checks=[]
    for m in [.20,.25]:
        p=np.load(RESULTS/f'geometry_{m:.2f}.npz');Q=p['Q'];g,u,v=parameters(m)
        nodes,weights=np.polynomial.legendre.leggauss(20);angles=(np.arange(80)+.5)*2*np.pi/80
        zz=(np.sqrt((nodes[:,None]+1)/2)*np.exp(1j*angles)[None,:]).ravel();wt=np.repeat(weights/160,80)
        E,Dz,Db=basis(zz,g,u,v);F=E@Q;error=float(np.linalg.norm(F.conj().T@(wt[:,None]*F)-np.eye(30)));assert error<1e-9
        # Independent finite difference in the physical unit-normal direction.
        theta=np.linspace(.031,2*np.pi+.031,19,endpoint=False);point=np.exp(1j*theta)
        nx=point.real/(1+m);ny=point.imag/(1-m);norm=np.hypot(nx,ny);nx/=norm;ny/=norm
        direction=nx/(1+m)+1j*ny/(1-m);eps=1e-6
        difference=(basis(point+eps*direction,g,u,v)[0]@Q-basis(point-eps*direction,g,u,v)[0]@Q)/(2*eps)
        analytic=boundary(theta,g,u,v,Q,m)[len(theta):]
        relative=float(np.linalg.norm(difference-analytic)/np.linalg.norm(analytic));assert relative<1e-7
        X=(Dz+Db)@Q/(1+m);Y=1j*(Dz-Db)@Q/(1-m)
        G=X.conj().T@(wt[:,None]*X)+Y.conj().T@(wt[:,None]*Y)
        realG=np.block([[G.real,-G.imag],[G.imag,G.real]])
        np.save(RESULTS/f'gradient_gram_{m:.2f}.npy',realG)
        checks.append({'m':m,'independent_gram_error':error,'normal_finite_difference_relative_error':relative,'gradient_gram_minimum_eigenvalue':float(np.linalg.eigvalsh(realG).min())})
    result={'symbolic':records,'quadrature_and_normal':checks,'passed':True}
    dump(RESULTS/'mathematics_audit.json',result);print(json.dumps(result,indent=2))

def replay():
    torch.set_num_threads(1);checked=[];maxdifference=0.;lasso_checks=0
    for regime in REGIMES:
        data,A,_=load(regime);folder=RESULTS/regime;classical=np.load(folder/'classical.npz')
        W=torch.tensor(np.stack([classical[f'linear_W_{i}'] for i in range(2)]),dtype=torch.float32)
        b=torch.tensor(np.stack([classical[f'linear_b_{i}'] for i in range(2)]),dtype=torch.float32)
        for rec in json.loads((folder/'classical.json').read_text()):
            if rec['method']=='lasso':
                for info in rec['trials']+list(rec['solver'].values()):assert info['gap']<1e-7;lasso_checks+=1
        for method in ['mlp','lista']:
            for seed in SEEDS:
                path=folder/f'{method}_{seed}';record=json.loads(path.with_suffix('.json').read_text())
                assert record['best_epoch']==min(record['history'],key=lambda h:h['validation_mse'])['epoch']
                protocol = ROOT/('PROTOCOL_CONFIRMATORY.md' if regime in ['eight_rep','gaussian_quad','noise_matched'] else 'PROTOCOL_EXPLORATORY.md')
                allowed={hashlib.sha256(protocol.read_bytes()).hexdigest()}
                if regime not in ['eight_rep','gaussian_quad','noise_matched']:
                    allowed.add(hashlib.sha256((ROOT/'PROTOCOL_CONFIRMATORY.md').read_bytes()).hexdigest())
                assert record['protocol_sha256'] in allowed
                net=(Residual if method=='mlp' else LISTA)(A,data['D']);net.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True));net.eval()
                saved=np.load(path.with_suffix('.npz'))
                with torch.no_grad():
                    for split in ['val','test','shift']:
                        scores=[]
                        for i in range(2):
                            y=torch.tensor(observation(data,A,regime,split,i),dtype=torch.float32)
                            p=net(y,y@W[i].T+b[i],torch.full((len(y),1),noise_levels(regime)[i])).numpy()
                            if split!='val':
                                difference=float(np.max(abs(p-saved[f'{split}_{i}'])));assert difference<1e-7;maxdifference=max(maxdifference,difference)
                            else:scores.append(float(np.mean(np.sum((p-data[split])**2,1))))
                        if split=='val':assert abs(np.mean(scores)-record['validation_mse'])<1e-10
                checked.append({'regime':regime,'method':method,'seed':seed,'epoch':record['best_epoch']})
        selection=json.loads((folder/'gmm_selection.json').read_text());models=np.load(folder/'gmm_models.npz');saved=np.load(folder/'gmm_predictions.npz')
        for i,s in enumerate(noise_levels(regime)):
            key=selection['selected'][i]
            assert key==min(selection['trials'],key=lambda t:t['validation_mse'][i])['key']
            for split in ['val','test','shift']:
                p=mixture_predict(observation(data,A,regime,split,i),A,s,models[key+'_w'],models[key+'_m'],models[key+'_c'])
                if split!='val':assert np.max(abs(p-saved[f'{split}_{i}']))<1e-10
                else:
                    expected=next(t for t in selection['trials'] if t['key']==key)['validation_mse'][i]
                    assert abs(np.mean(np.sum((p-data['val'])**2,1))-expected)<1e-10
    result={'passed':True,'neural_models':checked,'maximum_replay_difference':maxdifference,'lasso_convergence_checks':lasso_checks,'gmm_predictions_replayed':True}
    dump(RESULTS/'checkpoint_audit.json',result);print('Checkpoint audit passed:',len(checked),'models; maximum difference',maxdifference)

def historical():
    """Replay the checkpoints of the earlier pilot study (optional; needs its archive)."""
    pilot=ROOT/'historical_pilot'
    if not pilot.exists():pilot=ROOT.parent/'bv_reconstruction_pilot'
    torch.set_num_threads(1);rows=[]
    for root in [pilot,pilot/'geometry']:
        p=np.load(root/'results/problem.npz')
        for path in sorted((root/'results').glob('*_neural_*.json')):
            record=json.loads(path.read_text());family=record['family'];n=record['sensors'];A=p[f'A{n}']
            x=np.load(root/'results'/f'{family}_fields.npz')['test']
            net=Residual(A,None);net.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True));net.eval();saved=np.load(path.with_suffix('.npz'));diff=0.
            with torch.no_grad():
                for i,sigma in enumerate([.01,.05,.15]):
                    seed=40000+10000*(family=='gaussian')+n*100+20+i
                    y=torch.tensor(x@A.T+np.random.default_rng(seed).normal(0,sigma,(len(x),len(A))),dtype=torch.float32)
                    c=np.load(root/'results'/f'{family}_{n}_{i}_classical.npz')
                    W=torch.tensor(c['linear_W'],dtype=torch.float32);b=torch.tensor(c['linear_b'],dtype=torch.float32)
                    estimate=net(y,y@W.T+b,torch.full((len(y),1),sigma)).numpy()
                    diff=max(diff,float(np.max(abs(estimate-saved[str(i)]))))
                    assert diff<1e-6
            rows.append({'path':str(path.relative_to(pilot)),'maximum_replay_difference':diff,'epoch':record['best_epoch']})
    dump(RESULTS/'historical_checkpoint_audit.json',{'passed':True,'models':rows});print('Historical checkpoint replay passed:',len(rows),'models')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['algebra','replay','historical']);a=ap.parse_args()
    {'algebra':algebra,'replay':replay,'historical':historical}[a.stage]()
