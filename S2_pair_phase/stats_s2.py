"""Circular summaries and exhaustive within-file spatial-neighbor statistics."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


GROUPS = ('E0', 'E1', 'E2')
APS = 'ABCD'
STRATA = ('all', 'dt_gt_5s')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def circular_absolute(first, second):
    difference = np.abs(first-second)
    return np.clip(np.minimum(difference, 2*np.pi-difference), 0, np.pi)


def accumulator(bin_count):
    shape = (len(STRATA), bin_count, len(GROUPS),len(APS),6)
    return np.zeros(shape,np.float64), np.zeros(shape,np.int64), np.zeros(shape[:2],np.int64)


def spatial_neighbors(position, timestamp, phase, edges, cutoff, chunk):
    tree = cKDTree(position)
    sums, support, ue_pairs = accumulator(len(edges)-1)
    for start in range(0,len(position),chunk):
        indices = np.arange(start,min(start+chunk,len(position)))
        neighbors = tree.query_ball_point(position[indices],edges[-1],return_sorted=False)
        left = np.repeat(indices,[len(values) for values in neighbors])
        right = np.concatenate(neighbors).astype(np.intp)
        keep = left<right
        left,right = left[keep],right[keep]
        distance = np.linalg.norm(position[left]-position[right],axis=1)
        group_ids = np.searchsorted(edges[1:-1],distance,side='right')
        time_gap = timestamp[right]-timestamp[left]
        for bin_index in range(len(edges)-1):
            good = (group_ids==bin_index) & (distance<=edges[-1])
            differences = circular_absolute(phase[left[good]],phase[right[good]])
            for stratum,test in enumerate((differences,np.asarray(differences[time_gap[good]>cutoff]))):
                sums[stratum,bin_index] += np.nansum(test,axis=0,dtype=np.float64)
                support[stratum,bin_index] += np.isfinite(test).sum(axis=0)
                ue_pairs[stratum,bin_index] += len(test)
    return sums,support,ue_pairs


def distance_rows(file_id, edges, sums, support, ue_pairs):
    for stratum,kind in enumerate(STRATA):
        for b,(lower,upper) in enumerate(zip(edges[:-1],edges[1:])):
            for g,group in enumerate(GROUPS):
                for ap in (*APS,'ALL'):
                    totals = sums[stratum,b,g] if ap=='ALL' else sums[stratum,b,g,APS.index(ap)]
                    counts = support[stratum,b,g] if ap=='ALL' else support[stratum,b,g,APS.index(ap)]
                    count = int(counts.sum())
                    yield dict(file_id=file_id,stratum=kind,distance_lower_m=lower,distance_upper_m=upper,
                               group=group,ap=ap,ue_pair_count=int(ue_pairs[stratum,b]),phase_pair_count=count,
                               mean_abs_circular_deg=float(np.rad2deg(totals.sum()/count)) if count else None)


def basic_rows(file_id, phase, r):
    rows, agreement, shifts = [], [], []
    for g,group in enumerate(GROUPS):
        for ap in (*APS,'ALL'):
            values = r[:,g] if ap=='ALL' else r[:,g,APS.index(ap)]
            valid = values[np.isfinite(values)]
            quartiles = np.percentile(valid,[25,50,75]) if len(valid) else [None]*3
            rows.append(dict(file_id=file_id,group=group,ap=ap,n=len(valid),r_p25=quartiles[0],
                             r_median=quartiles[1],r_p75=quartiles[2],r_ge_08=float((valid>=0.8).mean()) if len(valid) else None))
        for a,ap in enumerate(APS):
            for first,second in itertools.combinations(range(6),2):
                offset = phase[:,g,a,second]-phase[:,g,a,first]
                finite = np.isfinite(offset)
                resultant = np.exp(1j*offset[finite]).mean(dtype=np.complex128) if finite.any() else np.nan
                diff = circular_absolute(phase[:,g,a,first],phase[:,g,a,second])[finite]
                agreement.append(dict(file_id=file_id,group=group,ap=ap,pair_1=first+1,pair_2=second+1,
                                      n=len(diff),mean_abs_circular_deg=float(np.rad2deg(diff.mean())) if len(diff) else None,
                                      offset_circular_mean_deg=float(np.rad2deg(np.angle(resultant))) if len(diff) else None,
                                      offset_resultant=float(abs(resultant)) if len(diff) else None))
    for a,ap in enumerate(APS):
        offset = circular_absolute(phase[:,2,a],phase[:,0,a])
        shifts.append(dict(file_id=file_id,ap=ap,median_abs_e2_minus_e0_deg=float(np.rad2deg(np.nanmedian(offset))),
                           p95_abs_e2_minus_e0_deg=float(np.rad2deg(np.nanpercentile(offset,95)))))
    return rows,agreement,shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    with np.load(args.out/'phase_observations.npz',allow_pickle=False) as data:
        phase, r, position, timestamp, file_number = (data[name] for name in ('phase_rad','coherence_r','ue_xyz_m','timestamp_s','file_number'))
    edges = np.asarray(cfg['distance_edges_m'])
    pooled_sums,pooled_counts,pooled_ue_pairs = accumulator(len(edges)-1)
    spatial,coherence,agreement,cal_shift,temporal = [],[],[],[],[]
    temporal_sums,temporal_counts = np.zeros((3,4,6)),np.zeros((3,4,6),np.int64)
    for file_id in cfg['file_ids']:
        mask = file_number==int(file_id[2:])
        file_phase,file_r,file_t = phase[mask],r[mask],timestamp[mask]
        sums,counts,ue_pairs = spatial_neighbors(position[mask],file_t,file_phase,edges,cfg['revisit_min_gap_s'],cfg['tree_query_chunk'])
        pooled_sums += sums
        pooled_counts += counts
        pooled_ue_pairs += ue_pairs
        spatial.extend(distance_rows(file_id,edges,sums,counts,ue_pairs))
        a,b,c = basic_rows(file_id,file_phase,file_r)
        coherence.extend(a)
        agreement.extend(b)
        cal_shift.extend(c)
        consecutive = np.diff(file_t)<=cfg['time_stability_max_gap_s']
        jumps = circular_absolute(file_phase[1:],file_phase[:-1])[consecutive]
        jump_sum = np.nansum(jumps,axis=0,dtype=np.float64)
        jump_count = np.isfinite(jumps).sum(axis=0)
        temporal_sums += jump_sum
        temporal_counts += jump_count
        for g,group in enumerate(GROUPS):
            temporal.append(dict(file_id=file_id,group=group,ue_pairs=int(consecutive.sum()),phase_pairs=int(jump_count[g].sum()),
                                 mean_abs_circular_deg=float(np.rad2deg(jump_sum[g].sum()/jump_count[g].sum()))))
        print(f'{file_id}: {ue_pairs[0].sum():,} unique within-file UE pairs at distance <= {edges[-1]} m',flush=True)
    for g,group in enumerate(GROUPS):
        temporal.append(dict(file_id='ALL',group=group,ue_pairs=sum(row['ue_pairs'] for row in temporal if row['group']==group),
                        phase_pairs=int(temporal_counts[g].sum()),
                        mean_abs_circular_deg=float(np.rad2deg(temporal_sums[g].sum()/temporal_counts[g].sum()))))
    spatial.extend(distance_rows('ALL',edges,pooled_sums,pooled_counts,pooled_ue_pairs))
    a,b,c = basic_rows('ALL',phase,r)
    coherence.extend(a)
    agreement.extend(b)
    cal_shift.extend(c)
    for name,rows in [('distance_statistics',spatial),('coherence_statistics',coherence),('pair_agreement',agreement),
                      ('calibration_shift',cal_shift),('time_stability',temporal)]:
        write_csv(args.out/f'{name}.csv',rows)
    assert np.all(pooled_ue_pairs[0]>=pooled_ue_pairs[1])
    assert np.array_equal(pooled_counts[:,:,0],pooled_counts[:,:,1])
    assert np.max(np.abs(pooled_sums[:,:,0]-pooled_sums[:,:,1])/np.maximum(pooled_counts[:,:,0],1))<1e-5
    print(json.dumps({'spatial_ue_pairs_by_stratum_and_distance':pooled_ue_pairs.tolist(),
                      'r_pooled':[row for row in coherence if row['file_id']=='ALL' and row['ap']=='ALL'],
                      'time_pooled':[row for row in temporal if row['file_id']=='ALL']},indent=2),flush=True)


if __name__=='__main__':
    main()
