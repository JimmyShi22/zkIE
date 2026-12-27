"""Check the authenticated frozen table; no floating-point regeneration."""
import argparse, hashlib, json, struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("old");p.add_argument("new");p.add_argument("--bits",type=int,default=14);p.add_argument("--old-clip",type=int,default=16);p.add_argument("--new-clip",type=int,default=12);a=p.parse_args()
b=Path(a.old).read_bytes();v=list(struct.unpack("<%dq"%(len(b)//8),b));assert len(v)==(a.old_clip<<a.bits)+1
cut=(a.old_clip-a.new_clip)<<a.bits
assert all(x==0 for x in v[:cut+1]), "not an exact zero prefix"
n=v[cut:];assert n[0]==0
# For every old grid point, clamp(new_index,0) selects the same value.
assert all(y==n[max(i-cut,0)] for i,y in enumerate(v))
out=struct.pack("<%dq"%len(n),*n);Path(a.new).write_bytes(out)
print(json.dumps(dict(old_items=len(v),new_items=len(n),removed=len(v)-len(n),zero_prefix_including_endpoint=cut+1,old_domain=1<<(len(v)-1).bit_length(),new_domain=1<<(len(n)-1).bit_length(),old_sha256=hashlib.sha256(b).hexdigest(),new_sha256=hashlib.sha256(out).hexdigest(),all_old_grid_points_equal=True,outside_old_left_and_new_left_zero=True),indent=2))
