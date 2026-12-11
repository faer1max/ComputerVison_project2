"""Offline diagnostic: best possible pixel Dice for the fixed grid and writeback rule."""
import json
import numpy as np

from experiment import OUT, pilot


def cells(mask):
    return mask.reshape(8,56,8,56).sum(axis=(1,3)).reshape(-1)


def main():
    rows=[r for r in pilot.read(OUT/"manifest.json") if r["split"]=="test"]
    fixed_tp=fixed_pred=truth=0
    options_tp=[]
    options_pred=[]
    for r in rows:
        gt=pilot.mask(r)
        f=np.load(pilot.ROOT/r["dino_map"])
        lo,tau,hi=pilot.group(r["category"])["pixel_thresholds"]
        band=(f>=lo)&(f<=hi)
        base=f>tau
        truth+=int(gt.sum())
        fixed_tp+=int((gt&base&~band).sum())
        fixed_pred+=int((base&~band).sum())
        # Each eligible cell can set D (all), N (none), or U (keep seed map).
        zeros=np.zeros(64,dtype=np.int64)
        options_tp.extend(np.stack([cells(gt&band),zeros,cells(gt&band&base)],axis=1))
        options_pred.extend(np.stack([cells(band),zeros,cells(band&base)],axis=1))
    tp=np.asarray(options_tp)
    pred=np.asarray(options_pred)
    indices=np.arange(len(tp))
    dice=0.
    for _ in range(100):
        choices=np.argmax(2*tp-dice*pred,axis=1)
        total_tp=fixed_tp+int(tp[indices,choices].sum())
        total_pred=fixed_pred+int(pred[indices,choices].sum())
        next_dice=2*total_tp/(truth+total_pred)
        if abs(next_dice-dice)<1e-13:
            break
        dice=next_dice
    # Zero of max_choices[2TP - D*(GT+predicted)] certifies the maximum.
    residual=2*fixed_tp-dice*(truth+fixed_pred)+np.max(2*tp-dice*pred,axis=1).sum()
    assert abs(residual)<1e-7
    result=dict(pixel_dice_ceiling=dice,scope="pooled 36-image test; ground truth used only offline",
                truth=truth,tp_at_dice_max=total_tp,predicted_at_dice_max=total_pred,
                optimality_residual=float(residual))
    pilot.save(OUT/"oracle_dice.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
