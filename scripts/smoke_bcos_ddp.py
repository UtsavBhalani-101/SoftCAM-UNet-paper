"""Synthetic two-process CPU smoke test. Run with CUDA_VISIBLE_DEVICES empty."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import tempfile,sys
import numpy as np
import json
import torch,torch.multiprocessing as mp
import torch.distributed as dist
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bcos_bagnet_aptos as train
import generate_bcos_bagnet_ddr_heatmaps as maps
from _bcos_maps import contributions

def worker(rank,root):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=(root/'store').as_uri(),rank=rank,world_size=2)
    try:
        sys.argv=['train','--aptos-root',str(root),'--output',str(root/'out'),'--train-only','--no-wandb','--workers','0','--img-size','40','--batch-size','4','--epochs','2','--train-eval-n','5']
        train.run(train.parse_args())
    finally:
        dist.destroy_process_group()

if __name__=='__main__':
    torch.manual_seed(42)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        (root/'train_images').mkdir()
        with (root/'train.csv').open('w') as f:
            print('id_code,diagnosis',file=f)
            for i in range(25):
                Image.effect_noise((40,40),60).convert('RGB').save(root/'train_images'/f'eye{i}.png')
                print(f'eye{i},{i%5}',file=f)
        mp.spawn(worker,args=(root,),nprocs=2)
        out = root / 'out'
        assert (out / 'checkpoint.pth').is_file()
        assert list((out / 'figures').glob('*comparison.npz'))
        base = root / 'lesion_segmentation'
        (base / 'images').mkdir(parents=True)
        (base / 'MA').mkdir()
        Image.effect_noise((100, 90), 60).convert('RGB').save(base / 'images/eye.png')
        Image.new('L', (100, 90), 255).save(base / 'MA/eye.png')
        sys.argv = ['maps', '--run-dir', str(out), '--ddr-root', d, '--img-size', '64',
                    '--per-grade', '1', '--deletion-steps', '2']
        maps.main()
        summary = json.loads((out / 'heatmaps/heatmap_summary.json').read_text())
        assert 'ddr_mean_native_deletion_auc' in summary
        with np.load(out / 'heatmaps/ddr/eye_comparison.npz') as data:
            assert data['pixels'].shape == (64, 64)
            assert data['patches'].shape == (4, 4)
            for name in ('pixels', 'patches'):
                np.testing.assert_allclose(data[name].sum() + data['bias'], data['logit'],
                                           rtol=2e-4, atol=1e-6)
        # Exercise a nonzero signal independently of the tiny training run.
        model = train.bcos_bagnet33().eval()
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_var.fill_(0.05)
        x = torch.rand(1, 6, 64, 64)
        with torch.no_grad():
            logits = model(x)[0]
        grade = int(logits.argmax())
        a, b, _ = contributions(model, x, grade)
        np.testing.assert_allclose([a.sum(), b.sum()], logits[grade].item() - model.logit_bias,
                                   rtol=2e-4, atol=1e-6)
        assert all(param.grad is None for param in model.parameters())
        print("DDP and both signed explanations passed.")
