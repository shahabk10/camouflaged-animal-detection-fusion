"""Corrected evaluation: CTF-Net (Epoch 24) + DGNet (best, Epoch 15) + fusion.
Strict loads, 352x352 ImageNet preprocessing, sigmoid, no min-max norm.
CTF final output is o1 (index 3); DGNet camouflage output is pc (index 0).
Metrics: per-image Precision/Recall/F1/IoU at threshold, averaged; MAE.
Also global (micro) metrics. Saves CSV/JSON and per-image rows.
"""
import argparse, csv, json, os, sys, time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get('TORCH_THREADS','4')))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(BASE, 'stubs'))
sys.path.insert(0, os.path.join(BASE, 'CTF-Net'))
sys.path.insert(0, os.path.join(BASE, 'DGNet', 'lib_pytorch'))

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
WEIGHTS = [0.5, 0.6, 0.7, 0.8, 0.9]
THRESHOLDS = [0.35, 0.4, 0.45, 0.5]

def build_models():
    import net.ctfnet as ctf_mod
    from net.Res2Net import res2net50_v1b_26w_4s as orig_res2
    ctf_mod.res2net50_v1b_26w_4s = lambda pretrained=False: orig_res2(pretrained=False)
    real_load = torch.load
    torch.load = lambda *a, **k: {}  # skip ImageNet PVT init; checkpoint overwrites all
    try:
        ctf = ctf_mod.Net()
    finally:
        torch.load = real_load
    import lib.DGNet as dg_mod
    from lib.PVTv2 import pvt_v2_b2 as orig_pvt
    dg_mod.pvt_v2_b2 = lambda pretrained=False: orig_pvt(pretrained=False)
    dg = dg_mod.DGNet(channel=32, arc='PVTv2-B2', M=[8, 8, 8], N=[4, 8, 16])
    return ctf.eval(), dg.eval()

def load_strict(model, path, unwrap=None):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    meta = {}
    sd = ck
    if isinstance(ck, dict):
        meta = {k: ck[k] for k in ('epoch', 'val_loss', 'val_mae') if k in ck and not hasattr(ck[k], 'shape')}
        if unwrap and unwrap in ck:
            sd = ck[unwrap]
        elif 'state_dict' in ck:
            sd = ck['state_dict']
    res = model.load_state_dict(sd, strict=True)
    print(f"STRICT LOAD OK {os.path.basename(path)} meta={meta} missing={res.missing_keys} unexpected={res.unexpected_keys}", flush=True)
    return meta

def load_image(path, size=352):
    im = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1))

def load_mask(path, size=352):
    im = Image.open(path).convert('L').resize((size, size), Image.NEAREST)
    return (np.asarray(im) > 127).astype(np.uint8)

def counts(prob, gt, thr):
    pred = prob >= thr
    g = gt.astype(bool)
    return int((pred & g).sum()), int((pred & ~g).sum()), int((~pred & g).sum())

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return p, r, f1, iou

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--out-prefix', default=os.path.join(BASE, 'results', 'results'))
    a = ap.parse_args()
    img_dir = os.path.join(BASE, 'data/TestDataset/COD10K/Imgs')
    gt_dir = os.path.join(BASE, 'data/TestDataset/COD10K/GT')
    names = sorted(f for f in os.listdir(img_dir) if f.lower().endswith('.jpg'))
    names = names[a.offset::a.stride]
    if a.limit:
        names = names[:a.limit]
    print(f"images={len(names)} offset={a.offset} stride={a.stride}", flush=True)
    ctf, dg = build_models()
    print("params CTF", sum(p.numel() for p in ctf.parameters()), "DG", sum(p.numel() for p in dg.parameters()), flush=True)
    meta_c = load_strict(ctf, os.path.join(BASE, 'checkpoints/Epoch_24_model.pth'))
    meta_d = load_strict(dg, os.path.join(BASE, 'checkpoints/best_model.pth'), unwrap='model_state')

    keys = ['ctf', 'dgnet'] + [f'fusion_w{w}' for w in WEIGHTS]
    per = {k: [] for k in keys}          # (p,r,f1,iou,mae) at thr 0.45
    glob = {k: [0, 0, 0] for k in keys}  # tp,fp,fn at 0.45
    thr_rows = {t: [] for t in THRESHOLDS}  # fusion w0.5 per-image
    times = {'ctf': [], 'dgnet': []}
    per_image = []
    t0 = time.time()
    with torch.no_grad():
      for chunk_start in range(0, len(names), 2):
        chunk = names[chunk_start:chunk_start+2]
        xs = torch.stack([load_image(os.path.join(img_dir, n)) for n in chunk])
        ts = time.time(); out_c = ctf(xs); times['ctf'].append((time.time()-ts)/len(chunk))
        pcs = torch.sigmoid(out_c[3])
        ts = time.time(); out_d = dg(xs); times['dgnet'].append((time.time()-ts)/len(chunk))
        pds = torch.sigmoid(out_d[0])
        batch_probs = {n: (pcs[j,0].numpy(), pds[j,0].numpy()) for j,n in enumerate(chunk)}
        for j, name in enumerate(chunk):
            i = chunk_start + j
            stem = os.path.splitext(name)[0]
            mp = os.path.join(gt_dir, stem + '.png')
            if not os.path.exists(mp):
                continue
            gt = load_mask(mp)
            pc, pd = batch_probs[name]
            probs = {'ctf': pc, 'dgnet': pd}
            for w in WEIGHTS:
                probs[f'fusion_w{w}'] = w * pc + (1 - w) * pd
            row = {'image': name}
            for k in keys:
                tp, fp, fn = counts(probs[k], gt, 0.45)
                p, r, f1, iou = prf(tp, fp, fn)
                mae = float(np.abs(probs[k] - gt.astype(np.float32)).mean())
                per[k].append((p, r, f1, iou, mae))
                glob[k][0] += tp; glob[k][1] += fp; glob[k][2] += fn
                row[k + '_f1'] = round(f1, 4); row[k + '_iou'] = round(iou, 4); row[k + '_mae'] = round(mae, 4)
            for t in THRESHOLDS:
                tp, fp, fn = counts(probs['fusion_w0.5'], gt, t)
                thr_rows[t].append(prf(tp, fp, fn))
            per_image.append(row)
            if i % 50 == 0:
                el = time.time() - t0
                print(f"{i}/{len(names)} elapsed={el:.0f}s eta={(el/(i+1))*(len(names)-i-1):.0f}s ctf_f1={np.mean([v[2] for v in per['ctf']]):.4f} dg_f1={np.mean([v[2] for v in per['dgnet']]):.4f} fus05_f1={np.mean([v[2] for v in per['fusion_w0.5']]):.4f}", flush=True)
    summary = []
    for k in keys:
        m = np.mean(np.array(per[k]), axis=0)
        gp, gr, gf, gi = prf(*glob[k])
        summary.append({'model': k, 'n': len(per[k]), 'threshold': 0.45,
                        'precision': round(float(m[0]), 4), 'recall': round(float(m[1]), 4),
                        'f1': round(float(m[2]), 4), 'iou': round(float(m[3]), 4), 'mae': round(float(m[4]), 4),
                        'global_precision': round(gp, 4), 'global_recall': round(gr, 4),
                        'global_f1': round(gf, 4), 'global_iou': round(gi, 4)})
        print(summary[-1], flush=True)
    thr_summary = []
    for t in THRESHOLDS:
        m = np.mean(np.array(thr_rows[t]), axis=0)
        thr_summary.append({'model': 'fusion_w0.5', 'threshold': t, 'precision': round(float(m[0]), 4),
                            'recall': round(float(m[1]), 4), 'f1': round(float(m[2]), 4), 'iou': round(float(m[3]), 4)})
        print(thr_summary[-1], flush=True)
    config = {'dataset': 'COD10K test (TestDataset benchmark split)', 'n_images': len(per_image),
              'offset': a.offset, 'stride': a.stride, 'input_size': 352,
              'ctf_checkpoint': 'Epoch_24_model.pth (258.65 MB)', 'dgnet_checkpoint': 'best_model.pth (102.18 MB)',
              'dgnet_meta': {k: float(v) if isinstance(v, (int, float)) else str(v) for k, v in meta_d.items()},
              'device': 'CPU (4 threads)', 'mean_ms_ctf': round(1000 * float(np.mean(times['ctf'][1:])), 1) if len(times['ctf']) > 1 else None,
              'mean_ms_dgnet': round(1000 * float(np.mean(times['dgnet'][1:])), 1) if len(times['dgnet']) > 1 else None,
              'total_seconds': round(time.time() - t0, 1)}
    print(json.dumps(config), flush=True)
    with open(a.out_prefix + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    with open(a.out_prefix + '_thresholds.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(thr_summary[0])); w.writeheader(); w.writerows(thr_summary)
    with open(a.out_prefix + '_per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0])); w.writeheader(); w.writerows(per_image)
    json.dump({'config': config, 'summary': summary, 'threshold_sweep_fusion_w0.5': thr_summary},
              open(a.out_prefix + '.json', 'w'), indent=2)
    print("DONE", a.out_prefix, flush=True)

if __name__ == '__main__':
    main()
