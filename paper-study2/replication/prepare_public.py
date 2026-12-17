"""Rebuild the shareable evidence from the three private PIVOT archives.
Usage: python3 prepare_public.py STUDY2.zip STUDY.zip PILOT.zip output.zip
Requires the original archives only when recreating the metadata redactions.
"""
import sys, io, json, zipfile, hashlib
from pathlib import Path

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def record(x):
    return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()

def load(p):
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        body = {n:z.read(n) for n in z.namelist()}
    m = body.pop("SHA256SUMS").decode().splitlines()
    assert {s[66:]:s[:64] for s in m} == {n:sha(x) for n,x in body.items()}
    return body

def encode(body):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        def add(k,v):
            z.writestr(zipfile.ZipInfo(k,(2026,12,16,0,0,0)),v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
        for k in sorted(body):
            add(k,body[k])
        add("SHA256SUMS", "".join(f"{sha(body[n])}  {n}\n" for n in sorted(body)).encode())
    return buf.getvalue()

def clean(p,tag):
    body=load(p)
    path=f"runs/{tag}/manifest.json"
    manifest=json.loads(body[path])
    aliases={}
    for machine in manifest["machines"].values():
        for gpu in machine.get("gpus",[]):
            aliases[gpu["bdf"]]="slot-"+gpu["id"]
            gpu["bdf"]=aliases[gpu["bdf"]]
    body[path]=record(manifest)
    cards={}
    for n in sorted(body):
        if not n.endswith('/metrics.json'):continue
        m=json.loads(body[n])
        if "pivot_boost" in m:
            obj=m["pivot_boost"]
            token=obj["hardware_uuid"]
            obj["hardware_uuid"]=cards.setdefault(token, f"accelerator-{len(cards)+1:02d}")
        elif "pivot_fleet" in m:
            obj=m["pivot_fleet"]
            obj["bdf"]=aliases[obj["bdf"]]
        else: continue
        body[n]=record(m)
        stamp=n.removesuffix("metrics.json")+"finished.json"
        done=json.loads(body[stamp])
        done["metrics.json"]=sha(body[n])
        body[stamp]=record(done)
    if tag!="study2":
        import re
        body["README.md"]=re.sub(rb'(?:[a-zA-Z0-9_-]+@)?10[.]77[.]0[.][0-9]+',b'user@cluster.example.org',body["README.md"])
    return body

if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=5:raise SystemExit(__doc__)
    a,b,c,out=map(Path,sys.argv[1:])
    body=clean(a,"study2")
    for p,tag in [(b,"study"),(c,"pilot")]:
        body[f"earlier/PIVOT-{tag}-results.zip"]=encode(clean(p,tag))
    body["PUBLIC.md"]=Path(__file__).with_name("PUBLIC.md").read_bytes()
    with out.open("xb") as f:f.write(encode(body))
    print(sha(out.read_bytes()),out)
