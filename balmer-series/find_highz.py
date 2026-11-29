import pickle, numpy as np
from sparcl.client import SparclClient
c = SparclClient()
cons = {"spectype": ["QSO"], "redshift": [1.05, 1.35], "data_release": ["DESI-DR1"]}
found = c.find(outfields=["sparcl_id", "redshift", "targetid", "redshift_warning"], constraints=cons, limit=4000)
recs = [r for r in found.records if r.get("redshift_warning", 0) == 0]
print(len(found.records), len(recs))
ids = [r["sparcl_id"] for r in recs][:1500]
rows = []
for k in range(0, len(ids), 250):
    res = c.retrieve(uuid_list=ids[k:k+250], include=["sparcl_id", "targetid", "redshift", "wavelength", "flux", "ivar", "mask"], dataset_list=["DESI-DR1"])
    for r in res.records:
        w = np.asarray(r.wavelength); f = np.asarray(r.flux); iv = np.asarray(r.ivar) * (np.asarray(r.mask) == 0)
        z = r.redshift; rest = w / (1 + z)
        good = iv > 0
        def med(lo, hi):
            m = good & (rest > lo) & (rest < hi)
            return np.median(f[m]) if m.sum() > 20 else np.nan
        snr = np.median((f * np.sqrt(iv))[good & (rest > 3000) & (rest < 3600)])
        a, b, e = med(2650, 2700), med(4150, 4250), med(3200, 3550)
        # excess at 3200-3550 above a power law through 2675 and 4200 A
        slope = np.log(b / a) / np.log(4200 / 2675)
        pl = a * (3375 / 2675) ** slope
        rows.append((float(e / pl), float(snr), float(z), int(r.targetid), r.sparcl_id))
        if snr > 15:
            pickle.dump({"wave": w, "flux": f, "ivar": iv, "z": float(z), "targetid": int(r.targetid)}, open(f"t{int(r.targetid)}.pkl", "wb"))
    print(k, len(rows), flush=True)
rows = [r for r in rows if np.isfinite(r[0]) and r[1] > 15]
rows.sort(reverse=True)
for r in rows[:25]:
    print("%.3f snr=%.1f z=%.3f %d" % r[:4])
pickle.dump(rows, open("ranking.pkl", "wb"))
