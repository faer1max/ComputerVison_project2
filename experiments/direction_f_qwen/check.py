"""Offline regression checks for both abstention gates, reply parsing and pixel write-back."""
import json

import numpy as np

from prepare import CROP, SIZE, candidate, groups, heatmap
from evaluate import revise_field, reviewed_score
from review import parse, request_data


def main():
    count = 0
    for directory in groups():
        group = json.loads((directory/"queue.json").read_text(encoding="utf8"))
        low,tau,high = group["image_thresholds"]
        pl,pt,ph = group["pixel_thresholds"]
        for row in group["items"]:
            s = row["score"]
            assert row["base"] == (s > tau)
            assert row["review_image"] == (low <= s <= high)
            if row["review_image"]:
                assert reviewed_score(s,"defect",(low,tau,high)) > tau
                assert reviewed_score(s,"normal",(low,tau,high)) <= tau
                assert reviewed_score(s,"uncertain",(low,tau,high)) == s
            if row["review_pixel"]:
                f = heatmap(row["dino_map"])
                x, y, n = candidate(f,pl,ph)
                assert (x,y,n) == (row["x"],row["y"],row["gray_count"])
                assert n > group["pixel_gate"]
                # Deliberately conflicting synthetic votes exercise all three branches.
                overlay = ["DDDD","NNNN","UUUU","DNUD"]
                patched = f.copy()
                held, unresolved = revise_field(patched,row,overlay,(pl,pt,ph))
                roi = np.zeros_like(f,dtype=bool)
                roi[y:y+CROP,x:x+CROP] = True
                eligible = roi & (f >= pl) & (f <= ph)
                assert held == n == int(eligible.sum())
                assert np.array_equal(f[~eligible],patched[~eligible])
                roi_band = eligible[y:y+CROP,x:x+CROP]
                votes = np.array([list(line) for line in overlay]).repeat(28,0).repeat(28,1)
                original, result = (a[y:y+CROP,x:x+CROP] for a in (f,patched))
                for code in "DNU":
                    hit = (votes==code) & roi_band
                    if code=="D":
                        assert np.all(result[hit] > pt)
                    elif code=="N":
                        assert np.all(result[hit] <= pt)
                    else:
                        assert np.array_equal(original[hit],result[hit]) and unresolved == int(hit.sum())
            count += 1
        for whole in (True,False):
            row = next(r for r in group["items"] if r["review_image"] == whole and
                       (r["review_image"] or r["review_pixel"]))
            identity, payload = request_data(group,row)
            assert "data:image/jpeg;base64," in payload["messages"][0]["content"][1]["image_url"]["url"]
            assert all(v not in identity["prompt"] for v in [row["image"], "/Normal/", "/Anomaly/"])
            answer = dict(grid=["DUUN"]*4,evidence="Synthetic parser check.")
            if whole:
                answer["decision"]="uncertain"
            assert parse(json.dumps(answer),whole) == answer
            answer["grid"]=["DD"]*4
            try:
                parse(json.dumps(answer),whole)
            except ValueError:
                continue
            raise AssertionError("Malformed grid accepted")
    print(f"Passed {count} routing rows and all six paired write-back/parser checks.")


if __name__=="__main__":
    main()
