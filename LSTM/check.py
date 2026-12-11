"""Small independent numerical checks plus real CPU batch/evaluation subprocesses."""
from __future__ import annotations
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output or root / 'checks' / datetime.now().strftime('%Y%m%dT%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    import numpy as np
    import torch
    from scipy.io import savemat
    from model import ZoneoutLSTM
    from artifacts import load_checkpoint
    from classification import classify_trajectory
    from inference import closed_loop_run
    from run_evaluate import autonomous
    from run_train import parse_config
    from runtime import write_json
    torch.set_num_threads(1)
    checks = []

    # Independent gate equation, including both biases and cell-state update.
    torch.manual_seed(7)
    full = ZoneoutLSTM(hidden_size=6, readout_hidden=4, bias_init='random').double()
    u = torch.randn(2, 3, dtype=torch.float64)
    h, c = torch.randn(2, 6, dtype=torch.float64), torch.randn(2, 6, dtype=torch.float64)
    cell = full.cells[0]
    gates = u @ cell.weight_ih.T + cell.bias_ih + h @ cell.weight_hh.T + cell.bias_hh
    i, f, g, o = gates.chunk(4, dim=1)
    expected_c = f.sigmoid()*c + i.sigmoid()*g.tanh()
    expected_h = o.sigmoid()*expected_c.tanh()
    _, (actual_h, actual_c) = full.forward_step(u, (h[None], c[None]))
    torch.testing.assert_close(actual_h[0], expected_h, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_c[0], expected_c, rtol=1e-12, atol=1e-12)
    checks.append('independent LSTM gate equation and total forget bias')
    torch.testing.assert_close(cell.bias_ih[6:12]+cell.bias_hh[6:12], torch.full((6,), 2., dtype=torch.float64))

    for mode in ('frozen', 'scalar', 'lora'):
        torch.manual_seed(7)
        kwargs = dict(hidden_size=6, readout_hidden=4, bias_init='random', train_input_weight=False,
                      train_recurrent_bias=False, recurrent_update_rank=2 if mode=='lora' else 0)
        if mode == 'scalar':
            kwargs.update(train_recurrent_weight_scales=True, train_input_weight_scale=True, train_recurrent_bias_scales=True)
        model = ZoneoutLSTM(**kwargs).double()
        torch.testing.assert_close(full.cells[0].weight_hh, model.cells[0].weight_hh)
        torch.testing.assert_close(full.readout[0].weight, model.readout[0].weight)
        frozen = {n: x.detach().clone() for n, x in model.named_parameters() if not x.requires_grad}
        optim = torch.optim.SGD((x for x in model.parameters() if x.requires_grad), lr=.1)
        losses=[]
        for step in range(2):
            optim.zero_grad()
            pred, _ = model.forward_step(u, (h[None], c[None]))
            loss = (pred-.3).square().mean()
            loss.backward()
            if mode == 'lora':
                factor = model.cells[0].parametrizations.weight_hh[0]
                assert factor.B.grad.abs().sum() > 0
                assert (factor.A.grad.abs().sum() == 0) if step == 0 else (factor.A.grad.abs().sum() > 0)
            optim.step()
            losses.append(float(loss))
        for n, x in model.named_parameters():
            if n in frozen: torch.testing.assert_close(x, frozen[n], rtol=0, atol=0)
        checks.append(f'{mode}: paired initialization, gradients, frozen parameters')

    cue=np.random.default_rng(2).normal(size=(7,3)).astype(np.float64)
    full.eval()
    expected=closed_loop_run(full, warming_cue=cue, n_steps=10)['trajectory']
    # Legacy cue API emits readout after last cue first; autonomous starts one step later.
    with torch.no_grad():
        _, hc=full(torch.as_tensor(cue, dtype=torch.float64)[None])
        later,_=autonomous(full,hc,9)
    np.testing.assert_allclose(expected[1:],later,rtol=2e-6,atol=1e-8)
    checks.append('cue/closed-loop output timing and autonomous (h,c) release')

    # Periodic fixture also exercises the real MAT reader; never reads the large data bank.
    t=np.arange(240)*2*np.pi/8
    ref=np.stack([np.cos(t),np.sin(t),.5*np.cos(2*t)],axis=1)
    refs=np.stack([ref,2*ref],axis=0)
    data=out/'fixture.mat'
    savemat(data,{'data_all':refs})
    match=classify_trajectory(ref[np.arange(40)%8],refs[:,:8],threshold=1e-6)
    assert match.attractor_i==0
    assert classify_trajectory(np.full((40,3),np.nan),refs[:,:8]).attractor_i==-1
    checks.append('phase classifier positive control and nonfinite negative control')
    base=dict(preset='MAT_P4a',data_path=str(data.resolve()),mat_indices=[1,2],data_offset=0,
              train_steps=40,reference_steps=16,warm_steps=5,val_steps=16,bptt_len=4,
              hidden_size=6,readout_hidden=4,batch_size=8,epochs=1,device='cpu',seed=12,
              train_input_weight=False,train_recurrent_bias=False)
    manifest=out/'batch.json'
    write_json(manifest,{'base':base,'runs':[
        {'id':'lora','recurrent_update_rank':2},
        {'id':'scalar','recurrent_update_rank':0,'train_input_weight_scale':True,
         'train_recurrent_weight_scales':True,'train_recurrent_bias_scales':True,'bias_init':'random'}]})
    def run(script,*argv,log=None):
        command = [sys.executable,'-u',str(root/script),*map(str,argv)]
        if log is None:
            subprocess.run(command,check=True)
        else:
            with Path(log).open('w',encoding='utf-8') as stream:
                subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    run('run_batch.py',manifest,'--output',out/'batch','--workers',2)
    status=json.loads((out/'batch/status.json').read_text())
    assert status['state']=='completed' and status['completed']==2
    checks.append('two concurrent CPU training processes, MAT input, logs and statuses')
    checkpoint=out/'batch/runs/lora/checkpoint_best.pt'
    loaded=load_checkpoint(checkpoint)
    loaded2=load_checkpoint(checkpoint)
    torch.testing.assert_close(loaded['model'](torch.zeros(1,4,3))[0],loaded2['model'](torch.zeros(1,4,3))[0],rtol=0,atol=0)
    assert (out/'batch/runs/lora/checkpoint_last.pt').exists()
    bad=copy.deepcopy(loaded['raw'])
    bad['model_kwargs']['recurrent_update_alpha']=3.
    torch.save(bad,out/'bad_alpha.pt')
    try:
        load_checkpoint(out/'bad_alpha.pt')
    except ValueError:
        pass
    else:
        raise AssertionError('alpha mismatch was accepted')
    checks.append('checkpoint round trip and inconsistent alpha rejection')
    # Mimic downloading just the checkpoint: plotting uses its embedded references.
    import shutil
    portable=out/'downloaded_run'
    portable.mkdir()
    shutil.copyfile(checkpoint,portable/'checkpoint_best.pt')
    for start in (0,4):
        local_out=portable/f'closed_loop_start{start}'
        run('run_closed_loop.py',portable/'checkpoint_best.pt','--all-attractors',
            '--warm-len',5,'--n-steps',24,'--start',start,'--device','cpu','--output-dir',local_out)
        assert len(list(local_out.glob('*.png')))==6
        for path in local_out.glob('*.npz'):
            with np.load(path) as roll:
                assert roll['trajectory'].shape==(24,3)
    from run_closed_loop import build_warming_and_target
    try:
        build_warming_and_target(refs,{'mean':np.zeros(3),'std':np.ones(3)},0,239,5,24)
    except ValueError:
        pass
    else:
        raise AssertionError('Out-of-range cue was silently truncated')
    checks.append('portable checkpoint, two local cue starts, predictions/plots, invalid-cue rejection')
    # Test public CLI, spawn initialization and compact results on the saved model.
    common=['--reference-period','8','--n-steps','24','--classify-skip','8','--warm-len','5']
    run('run_evaluate.py',checkpoint,'--output',out/'memory','--phases',2,'--workers',2,*common)
    run('run_evaluate.py',checkpoint,'--output',out/'basin','--mode','basin','--grid-n',3,
        '--settle-steps',2,'--workers',2,'--plot','--log-interval',0.05,*common,log=out/'basin.log')
    progress_log=(out/'basin.log').read_text(encoding='utf-8')
    counts=[int(n) for n in re.findall(r'completed=(\d+)/9',progress_log)]
    assert counts[0]==0 and counts[-1]==9 and counts==sorted(counts)
    assert any(0 < n < 9 for n in counts)
    assert len(re.findall(r'phase=scanning completed=0/9',progress_log)) >= 2
    assert 'phase=plotting completed=9/9 (100.0%)' in progress_log
    assert 'phase=completed completed=9/9 (100.0%) failed=0' in progress_log
    assert re.search(r'phase=scanning completed=[1-9]/9 .*rate=[\d.]+/s eta=[\d.]+s',progress_log)
    basin_status=json.loads((out/'basin/status.json').read_text())
    assert basin_status['completed']==9 and basin_status['percent']==100 and basin_status['failed']==0
    checks.append('redirected basin progress log: periodic counts, percentage, rate/ETA, plotting and completion')
    assert len(list((out/'basin/figures').glob('*.png')))==2
    from runtime import sha256
    digest=sha256(out/'basin/results.npz')
    run('plot_basin.py',out/'basin','--output',out/'basin/replot')
    assert sha256(out/'basin/results.npz')==digest
    assert json.loads((out/'basin/replot/plot_metadata.json').read_text())['results_sha256']==digest
    checks.append('basin labels/NRMSE figures and standalone replot without changing saved data')
    run('run_evaluate.py',checkpoint,'--output',out/'basin_serial','--mode','basin','--grid-n',3,
        '--settle-steps',2,'--workers',1,*common)
    with np.load(out/'basin/results.npz') as parallel,np.load(out/'basin_serial/results.npz') as serial:
        np.testing.assert_array_equal(parallel['labels'],serial['labels'])
        np.testing.assert_allclose(parallel['best_nrmse'],serial['best_nrmse'],rtol=0,atol=0)
        np.testing.assert_allclose(parallel['directions'].T@parallel['directions'],np.eye(2),atol=1e-12)
        records=[json.loads(line) for line in (out/'basin/results.jsonl').read_text().splitlines()]
        assert sorted(row['id'] for row in records)==list(range(9))
        for row in records:
            assert parallel['labels'].ravel()[row['id']]==row['label']
            assert parallel['best_nrmse'].ravel()[row['id']]==row['best_nrmse']
    checks.append('memory evaluation, 3x3 basin, serial/spawn agreement and orthonormal directions')
    run('run_evaluate.py',checkpoint,'--output',out/'memory64','--phases',1,'--workers',1,'--precision','float64',*common)
    checks.append('float64 autonomous evaluation')
    # A bad task must not be silently counted as complete or prevent a good task.
    failed_manifest=out/'failure_batch.json'
    write_json(failed_manifest,{'base':base,'runs':[
        {'id':'bad','num_layers':2}, {'id':'good','recurrent_update_rank':0}]})
    failed=subprocess.run([sys.executable,'-u',str(root/'run_batch.py'),str(failed_manifest),
                           '--output',str(out/'failure_batch'),'--workers','2'])
    failed_status=json.loads((out/'failure_batch/status.json').read_text())
    assert failed.returncode!=0 and failed_status['failed']==1 and failed_status['completed']==1
    checks.append('batch failure retained, nonzero exit, independent task still completes')
    # Stop before queue dispatch (not a long training run).
    import run_batch
    stop_manifest=out/'stop_batch.json'
    write_json(stop_manifest,{'base':base,'runs':[{'id':'never_started','recurrent_update_rank':0}]})
    original_write=run_batch.write_json
    def stop_on_configuration(path,payload):
        original_write(path,payload)
        if Path(path).parent.name=='configs':
            (Path(path).parent.parent/'STOP').touch()
    run_batch.write_json=stop_on_configuration
    try:
        try:
            run_batch.main([str(stop_manifest),'--output',str(out/'stop_batch')])
        except SystemExit as exc:
            assert exc.code==1
    finally:
        run_batch.write_json=original_write
    assert json.loads((out/'stop_batch/tasks.json').read_text())[0]['state']=='not_started'
    checks.append('STOP file prevents dispatch and distinguishes not_started')
    result={'state':'passed','elapsed_s':time.monotonic()-started,'python':sys.version,
            'torch':torch.__version__,'checks':checks,'scope':'implementation checks; not memory/basin evidence'}
    write_json(out/'check_results.json',result)
    print(f'PASS {len(checks)} checks in {result["elapsed_s"]:.1f}s: {out}',flush=True)


if __name__=='__main__':
    main()
