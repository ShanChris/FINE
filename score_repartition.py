"""Frozen score-only evaluation with no independent threshold calibration."""
import csv,json,sys
from pathlib import Path
import run_necm_converged as runner
import train_repartition as split

entries=set()
def validation(cal):
    entries.update(r.entry for r in cal)
    return list(cal),[],[dict(role='validation_original_cal_B',n=len(cal))]
def no_calibration(_rows,_scores,_fpr):
    # There is no independent normal calibration set in this protocol.
    # The runner's Oracle F1/AUROC/AUPRC do not use these dummy thresholds.
    return {entry:{key:1e300 for key in runner.SCORES} for entry in entries}
runner.build_partition=split.partition
runner.split_calibration=validation
runner.calibrate=no_calibration
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--datasets',nargs='+',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--evaluate-only',action='store_true',required=True)
    if '--help' in sys.argv or '-h' in sys.argv:
        runner.main(['--help'])
    options,_=parser.parse_known_args()
    if len(options.datasets)!=1:
        parser.error('Run one dataset per invocation so the validated metrics are finalized for each checkpoint')
    args=sys.argv[1:]
    runner.main(args)
    # Export metrics applicable to the released evaluation protocol.
    folder=options.output_dir/options.datasets[0]
    manifest=folder/'necm_manifest.json'
    obj=json.loads(manifest.read_text(encoding='utf8'))
    obj['protocol']='original fit + original cal_A for training; original cal_B for validation/selection; unchanged original TEST'
    obj['threshold_status']='NO_INDEPENDENT_CALIBRATION; runner thresholds are dummy and Cal-F1/FPR/TPR fields are invalid'
    obj['saved_cal_A_means']='validation_original_cal_B'
    manifest.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    with (folder/'necm_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    valid=[dict(dataset=r['dataset'],score=r['score'],n=r['n'],normal_n=r['normal_n'],anomaly_n=r['anomaly_n'],
                auroc=r['auroc'],auprc=r['auprc'],oracle_f1=r['oracle_best_f1'],n_latency=r['n_latency'],
                n_structure=r['n_structure'],n_both=r['n_both']) for r in rows]
    with (folder/'VALID_METRICS.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,valid[0]);w.writeheader();w.writerows(valid)
