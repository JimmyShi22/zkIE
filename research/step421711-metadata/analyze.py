#!/usr/bin/env python3
"""Aggregate exact census exports; reads no weights/witness and runs no proof."""
import csv,json,pathlib,sys
source=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
d=json.loads(source.read_text())
def write(name,columns,rows):
 with (out/name).open('w') as f:
  w=csv.writer(f);w.writerow(columns);w.writerows(rows)
old_report={'pcs_batch':737194,'opening_receipt':2036,'sumcheck':110696,'gkr':540536,'range':26644,'other':766952}
assert sum(old_report.values())==d['original_bytes']
assert sum(d['baseline_categories'].values())==d['original_bytes']
assert sum(d['categories'].values())==d['proof_bytes']
write('category-reclassification-and-savings.csv',['category','historical_report_bytes','corrected_same_old_proof_bytes','same_proof_v39_bytes','actual_saved_bytes'],[(k,old_report[k],v,d['categories'][k],v-d['categories'][k]) for k,v in d['baseline_categories'].items()])
write('manifest-canonical-fields.csv',['field','bytes'],d['canonical_manifest_fields'].items())
write('manifest-archive-fields.csv',['field','bytes'],d['compact_manifest_fields'].items())
write('other-by-model-field.csv',['field','other_bytes'],[(k,v['other']) for k,v in d['top_level_fields'].items()]+[('dictionary_and_body_length',d['layout_dictionary_and_body_length']),('envelope',d['envelope'])])
assert sum(v['other'] for v in d['top_level_fields'].values())+d['layout_dictionary_and_body_length']+d['envelope']==d['categories']['other']
print(json.dumps({'original_bytes':d['original_bytes'],'reencoded_bytes':d['proof_bytes'],'saved_bytes':d['original_bytes']-d['proof_bytes'],'saved_percent':100*(1-d['proof_bytes']/d['original_bytes']),'manifest_before':sum(d['canonical_manifest_fields'].values()),'manifest_after':sum(d['compact_manifest_fields'].values()),'commitment_transport':d['commitment_transport']},indent=2))
