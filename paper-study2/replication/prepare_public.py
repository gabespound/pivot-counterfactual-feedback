"""Create a metadata-redacted derivative of the three original PIVOT archives.
Usage: python3 prepare_public.py STUDY2.zip STUDY.zip PILOT.zip output.zip
This optional helper preserves case IDs, measurements and study sources. It is
not the replay entry point. The updated public note changes the ZIP digest.
"""
import hashlib
import io
import ipaddress
import json
import re
import sys
import zipfile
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

def redact_logins(markdown):
    """Replace literal IPv4 login examples without targeting one subnet."""
    pattern = rb"(?<![\w.])(?:[\w.-]+@)?(?P<address>(?:\d{1,3}\.){3}\d{1,3})(?!\w|\.\d)"

    def replace(match):
        try:
            addr = ipaddress.IPv4Address(match["address"].decode("ascii"))
        except ipaddress.AddressValueError:
            return match[0]
        if addr.is_loopback or (not addr.is_private and b"@" not in match[0]):
            return match[0]
        return b"user@host.example.org" if b"@" in match[0] else b"host.example.org"

    return re.sub(pattern, replace, markdown)


def clean(p,tag):
    body=load(p)
    path=f"runs/{tag}/manifest.json"
    manifest=json.loads(body[path])
    aliases={}
    for machine in manifest["machines"].values():
        for gpu in machine.get("gpus",[]):
            if "bdf" in gpu:
                key = (gpu["id"], gpu["bdf"])
                gpu["bdf"] = aliases[key] = "slot-" + gpu["id"]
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
            obj["bdf"]=aliases[obj["slot"], obj["bdf"]]
        else: continue
        body[n]=record(m)
        stamp=n.removesuffix("metrics.json")+"finished.json"
        done=json.loads(body[stamp])
        done["metrics.json"]=sha(body[n])
        body[stamp]=record(done)
    if "README.md" in body:
        body["README.md"] = redact_logins(body["README.md"])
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
