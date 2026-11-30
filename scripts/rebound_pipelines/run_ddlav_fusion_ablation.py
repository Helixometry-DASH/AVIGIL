import json
import time
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, '/home/inzi15/ReBound/src')
from rebound.io import load_config
from rebound.protocol import selected_rows, view_periods
from rebound.metrics import temporal_metrics, suppress, iou

def evaluate_ablation(source='visual_source', target='A', dataset_root='/home/inzi15/DDLAV/runs/ddlav_100pct'):
    print(f"=== Running Fusion Ablations on DDL-AV {source} -> {target} ===")
    config = load_config('/home/inzi15/ReBound/configs/ddlav_100pct.json')
    rows = selected_rows(config, source, 'test', target=target, final_evaluation=True)
    ground = [view_periods(r) for r in rows]
    total_gt = sum(len(g) for g in ground)
    print(f"Loaded {len(rows)} test clips, {total_gt} GT intervals.")

    folder = Path(dataset_root) / f"inference_{source}_to_{target}"
    
    # Load calibration if available
    calib_file = Path(dataset_root) / f"calibration_{source}.json"
    null_dist = None
    if calib_file.exists():
        calib_data = json.loads(calib_file.read_text())
        null_dist = calib_data.get('genuine_route_maxima')
        print("Loaded genuine calibration null distribution.")

    # We will test:
    # E0: Original [A, C, C] (with weights 0.5, 0.25, 0.25)
    # E1: Route A only (weight 1.0)
    # E2: Route C only (single C, weight 1.0)
    # E4: A + C Deduplicated (weights 0.5, 0.5)
    # E4_grid: A + C with (0.2, 0.8) and (0.3, 0.7) - source validation grid
    # Oracle Recall: R_oracle({A}), R_oracle({C}), R_oracle({A, C})
    
    props_e0 = []
    props_e1 = []
    props_e2 = []
    props_e4 = []
    props_e4_c_favored = []
    
    oracle_hits = {
        'A': {0.5: 0, 0.75: 0, 0.95: 0},
        'C': {0.5: 0, 0.75: 0, 0.95: 0},
        'A_union_C': {0.5: 0, 0.75: 0, 0.95: 0}
    }

    t0 = time.time()
    for idx, row in enumerate(rows):
        stem = Path(row['file']).stem
        pred_file = folder / f"{stem}.json"
        if not pred_file.exists():
            continue
        
        data = json.loads(pred_file.read_text())
        routes = data.get('routes', [[], [], []])
        rA = routes[0] if len(routes) > 0 else []
        rC = routes[1] if len(routes) > 1 else [] # Note: routes[1] and routes[2] are C
        
        # Oracle candidate recall (pre-NMS union against ground truth)
        g_cur = ground[idx]
        if len(g_cur) > 0:
            pA = np.array(rA)[:, 1:] if len(rA) > 0 else np.zeros((0, 2))
            pC = np.array(rC)[:, 1:] if len(rC) > 0 else np.zeros((0, 2))
            pUnion = np.vstack([pA, pC]) if len(pA) + len(pC) > 0 else np.zeros((0, 2))
            
            for th in (0.5, 0.75, 0.95):
                if len(pA) > 0:
                    ovA = iou(pA, g_cur)
                    oracle_hits['A'][th] += int((ovA.max(0) > th).sum())
                if len(pC) > 0:
                    ovC = iou(pC, g_cur)
                    oracle_hits['C'][th] += int((ovC.max(0) > th).sum())
                if len(pUnion) > 0:
                    ovU = iou(pUnion, g_cur)
                    oracle_hits['A_union_C'][th] += int((ovU.max(0) > th).sum())
        
        # E0: Original [A, C, C]
        p_orig = []
        weights_e0 = (0.5, 0.25, 0.25)
        for r_i, route in enumerate(routes):
            null = np.sort(null_dist[r_i]) if null_dist and r_i < len(null_dist) else None
            for s, st, ed in route:
                if s < 0: continue
                rarity = ((1 + np.searchsorted(null, float(s), side='left')) / (len(null) + 1)) * float(s) if null is not None else float(s)
                p_orig.append((float(rarity) * weights_e0[r_i], float(st), float(ed)))
        props_e0.append(suppress(p_orig, budget=100, threshold=0.8))

        # E1: A only
        p_a = []
        null_a = np.sort(null_dist[0]) if null_dist else None
        for s, st, ed in rA:
            if s < 0: continue
            rarity = ((1 + np.searchsorted(null_a, float(s), side='left')) / (len(null_a) + 1)) * float(s) if null_a is not None else float(s)
            p_a.append((float(rarity), float(st), float(ed)))
        props_e1.append(suppress(p_a, budget=100, threshold=0.8))

        # E2: C only
        p_c = []
        null_c = np.sort(null_dist[1]) if null_dist and len(null_dist) > 1 else None
        for s, st, ed in rC:
            if s < 0: continue
            rarity = ((1 + np.searchsorted(null_c, float(s), side='left')) / (len(null_c) + 1)) * float(s) if null_c is not None else float(s)
            p_c.append((float(rarity), float(st), float(ed)))
        props_e2.append(suppress(p_c, budget=100, threshold=0.8))

        # E4: A + C Deduplicated (0.5, 0.5)
        p_e4 = []
        for s, st, ed in rA:
            if s < 0: continue
            rarity = ((1 + np.searchsorted(null_a, float(s), side='left')) / (len(null_a) + 1)) * float(s) if null_a is not None else float(s)
            p_e4.append((float(rarity) * 0.5, float(st), float(ed)))
        for s, st, ed in rC:
            if s < 0: continue
            rarity = ((1 + np.searchsorted(null_c, float(s), side='left')) / (len(null_c) + 1)) * float(s) if null_c is not None else float(s)
            p_e4.append((float(rarity) * 0.5, float(st), float(ed)))
        props_e4.append(suppress(p_e4, budget=100, threshold=0.8))

        # E4_c_favored: A + C with (0.2, 0.8)
        p_e4_fav = []
        for s, st, ed in rA:
            if s < 0: continue
            rarity = ((1 + np.searchsorted(null_a, float(s), side='left')) / (len(null_a) + 1)) * float(s) if null_a is not None else float(s)
            p_e4_fav.append((float(rarity) * 0.2, float(st), float(ed)))
        for s, st, ed in rC:
            if s < 0: continue
            rarity = ((1 + np.searchsorted(null_c, float(s), side='left')) / (len(null_c) + 1)) * float(s) if null_c is not None else float(s)
            p_e4_fav.append((float(rarity) * 0.8, float(st), float(ed)))
        props_e4_c_favored.append(suppress(p_e4_fav, budget=100, threshold=0.8))

    print(f"Processed {len(rows)} clips in {time.time()-t0:.1f}s. Computing metrics...")
    
    m_e0 = temporal_metrics(props_e0, ground)
    m_e1 = temporal_metrics(props_e1, ground)
    m_e2 = temporal_metrics(props_e2, ground)
    m_e4 = temporal_metrics(props_e4, ground)
    m_e4_fav = temporal_metrics(props_e4_c_favored, ground)
    
    results = {
        'E0_original': m_e0,
        'E1_A_only': m_e1,
        'E2_C_only': m_e2,
        'E4_A_plus_C_dedup_0.5_0.5': m_e4,
        'E4_A_plus_C_dedup_0.2_0.8': m_e4_fav,
        'oracle_recall': {
            'A': {th: round(100.0 * oracle_hits['A'][th] / max(1, total_gt), 2) for th in oracle_hits['A']},
            'C': {th: round(100.0 * oracle_hits['C'][th] / max(1, total_gt), 2) for th in oracle_hits['C']},
            'A_union_C': {th: round(100.0 * oracle_hits['A_union_C'][th] / max(1, total_gt), 2) for th in oracle_hits['A_union_C']},
        }
    }
    
    out_path = Path(dataset_root) / f"fusion_ablation_{source}_to_{target}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {out_path}")
    
    print("\n=== SUMMARY COMPARISON ===")
    print(f"{'Configuration':<30} | {'AP@50':<8} | {'AP@75':<8} | {'AP@95':<8} | {'AR@100':<8}")
    print("-" * 75)
    for name, m in [('E0 [A, C, C] Original', m_e0), ('E1 A Only (Private)', m_e1), ('E2 C Only (Crossmodal)', m_e2),
                    ('E4 A+C Dedup (0.5/0.5)', m_e4), ('E4 A+C Dedup (0.2/0.8)', m_e4_fav)]:
        ap = m['ap_pct']
        ar = m['ar_pct']
        print(f"{name:<30} | {ap['0.5']:<8.2f} | {ap['0.75']:<8.2f} | {ap['0.95']:<8.2f} | {ar['100']:<8.2f}")
    
    print("\n=== ORACLE RECALL (PRE-NMS) ===")
    for k, v in results['oracle_recall'].items():
        print(f"Oracle {k:<15} : R@50={v[0.5]}%, R@75={v[0.75]}%, R@95={v[0.95]}%")

if __name__ == '__main__':
    evaluate_ablation('visual_source', 'A')
