"""Train FINE on the released chronological TRAIN and normal VAL partitions."""
import sys
import run_necm_converged as runner

old_partition=runner.build_partition
old_cal_split=runner.split_calibration
def partition(rows,*args,**kwargs):
    fit,cal,future,meta=old_partition(rows,*args,**kwargs)
    a,b,_=old_cal_split(cal)
    assert fit and a and b
    train=fit+a
    assert all(x.y==0 for x in train+b)
    ids=lambda xs:{x.trace_id for x in xs}
    assert not(ids(train)&ids(b) or ids(train)&ids(future) or ids(b)&ids(future))
    return train,b,future,meta
def validate_split(cal):
    # The unchanged runner names the first return cal_A; it is original cal_B.
    # runner.main clears the source cal list after splitting.
    return list(cal),[],[dict(role='validation_original_cal_B',n=len(cal))]
runner.build_partition=partition
runner.split_calibration=validate_split
if __name__=='__main__':
    if '--train-only' not in sys.argv and '--help' not in sys.argv and '-h' not in sys.argv:
        raise SystemExit('Specify --train-only or use reproduce_main.py train to train and evaluate.')
    runner.main(sys.argv[1:])
