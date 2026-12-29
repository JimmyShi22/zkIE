#!/usr/bin/env python3
"""Read-only census aggregation and explicit offline storage simulations.
No proof output, decoder, registry, commitment or verification is produced.
"""
import argparse, collections, csv, hashlib, json, pathlib


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def occurrences(data, needle):
    start = 0
    while True:
        i = data.find(needle, start)
        if i < 0:
            return
        yield i
        start = i + len(needle)


def category(row, sources):
    tags = row['source_tags']
    if row['range']:
        tags = sources.get(row['range']['owner'], [])
        return 'range_bit', '/'.join(tags)
    name = '/'.join(tags)
    if 'range-bit-source' in name or 'quotient-bits' in name:
        return 'range_bit', name
    if 'multiplicity' in name:
        return 'lookup_multiplicity', name
    if 'auxiliary' in name:
        return 'row_auxiliary', name
    if 'wide-lookup-witness' in name or 'wide-endpoint-witness' in name:
        return 'softmax_joint_lookup_column', name
    if 'gelu-native-witness' in name:
        return 'gelu_relation_column', name
    if 'rescale-forward-witness' in name:
        return 'rescale', name
    if 'clipped' in name or 'tail' in name:
        return 'softmax_clip', name
    if 'graph-forward' in name:
        return 'graph_relation_column', name
    return 'other_protocol_column', name


def pack(lengths, cap):
    # Optimistic capacity-only bin count, NOT the backend's actual placement.
    capacity = 1 << cap
    bins = []
    for n in sorted(lengths, reverse=True):
        if n > capacity:
            raise ValueError('native domain exceeds cap')
        for i, used in enumerate(bins):
            if used + n <= capacity:
                bins[i] += n
                break
        else:
            bins.append(n)
    physical = sum(1 << (n-1).bit_length() for n in bins)
    return len(bins), physical


def census(data_dir, out):
    base = json.loads((data_dir/'original500.json').read_text())
    rows = base['columns']
    # Dedup registration IDs independently of content equality.
    unique = [r for r in rows if r['repeat_registration_of'] is None]
    count = sum(r['elements'] for r in unique)
    assert len(unique) == 626 and count == 675955712
    annotated = []
    for r in rows:
        kind, parent = category(r, base['source_tags'])
        annotated.append(dict(ordinal=r['ordinal'], component=r['component'], kind=kind,
                              role_tags='/'.join(r['source_tags']), parent_tags=parent,
                              owner=r['owner'], part=r['part'], variables=r['variables'],
                              elements=r['elements'], canonical_bytes=r['elements']*8,
                              constant=('zero' if r['constant']==0 else 'one' if r['constant']==1 else 'other' if r['constant'] is not None else ''), equal_to=r['equal_to'],
                              repeated_registration=r['repeat_registration_of'],
                              repeated_chunk_elements=r['repeated_chunk_elements'],
                              range_minimum=r['range']['minimum'] if r['range'] else '',
                              range_width=r['range']['width'] if r['range'] else '',
                              range_input_variables=r['range']['input_variables'] if r['range'] else '',
                              input_domain_elements=(1<<r['range']['input_variables']) if r['range'] else '',
                              bit_planes_in_polynomial=r['elements']//(1<<r['range']['input_variables']) if r['range'] else '',
                              value_encoding='boolean field (fraction bits 0)' if kind=='range_bit' else 'integer count (fraction bits 0)' if kind=='lookup_multiplicity' else 'role-specific integer field; do not infer Q from MLE shape'))
    write_csv(out/'witness-columns.csv', annotated)
    totals = collections.defaultdict(lambda: [0,0])
    for r in annotated:
        key = (r['component'],r['kind'],r['variables'])
        totals[key][0] += 1; totals[key][1] += r['elements']
    write_csv(out/'witness-sources.csv', (dict(component=k[0],kind=k[1],variables=k[2],polynomials=v[0],elements=v[1],canonical_bytes=v[1]*8,percent_elements=100*v[1]/count) for k,v in sorted(totals.items())))
    samples = []
    for path in sorted(data_dir.glob('*.json')):
        d = json.loads(path.read_text())
        if 'sample' not in d:
            continue
        c = d['columns']
        samples.append(dict(sample=d['sample'],polynomials=len(c),elements=sum(r['elements'] for r in c),registration_calls=d['registration_calls'],repeat_registrations=sum(r['repeat_registration_of'] is not None for r in c),zero_columns=sum(r['constant']==0 for r in c),one_columns=sum(r['constant']==1 for r in c),constant_columns=sum(r['constant'] is not None for r in c),whole_equal_columns=sum(r['equal_to'] is not None for r in c),whole_unique_elements=sum(r['elements'] for r in c if r['equal_to'] is None),chunk_unique_elements=d['unique_chunk_elements'],same_ordinal_as_baseline=sum(r['same_ordinal_as_baseline'] is True for r in c)))
    write_csv(out/'samples.csv',samples)
    sims=[]
    for label,lens in [('actual_logical_columns',[r['elements'] for r in unique]),('hypothetical_content_identity_collapse',[r['elements'] for r in unique if r['equal_to'] is None])]:
        for cap in [26,30]:
            groups,physical=pack(lens,cap)
            sims.append(dict(scenario=label,cap=cap,logical_polynomials=len(lens),elements=sum(lens),canonical_bytes=sum(lens)*8,capacity_only_bins=groups,capacity_only_physical_elements=physical,padding_elements=physical-sum(lens),status='offline optimistic capacity packing; not actual PCS or protocol equivalence'))
    write_csv(out/'storage-simulation.csv',sims)
    write_csv(out/'large-polynomials.csv',(r for r in annotated if r['variables'] in [20,22]))
    return dict(polynomials=len(unique),elements=count,canonical_bytes=count*8,registration_events=base['registration_calls'])


def wire(data_dir, proof_dir, out, categories):
    summaries=[]; field_rows=[]; view_rows=[]; path_rows=[]; byte_rows=[]; manifest_rows=[]; dictionary_rows=[]
    graphs={g["blob"]:g for g in json.loads((data_dir/"graph-fields.json").read_text())}
    for case in ['cap26','cap30']:
        meta=json.loads((data_dir/f'{case}-metadata.json').read_text())
        manifest_rows.extend(dict(case=case,field=k,bytes=v) for k,v in meta['manifest_fields'].items())
        dictionary_rows.extend(dict(case=case,**r) for r in meta['dictionary_stats'])
        data=(proof_dir/case/'proof.bin').read_bytes()
        current_paths=[dict(case=case,path=r['path'],inside_range=r['inside_range'],**r['view']) for r in meta.get('typed_view_paths',[])]
        known={v['hex']:v for v in meta['views']}
        for blob in meta['graph_blobs']:
            for r in graphs[blob['blob']]['views']:
                v=known.get(r['hex'])
                if v is not None:
                    current_paths.append(dict(case=case,path=blob['path']+'/'+r['path'],inside_range=r['inside_range'],group=v['group'],table=v['table'],bytes=v['bytes']))
        path_rows.extend(current_paths)
        assert hashlib.sha256(data).hexdigest()==meta['sha256']
        assert len(data)==meta['proof_bytes']
        shapes={g['group']:bytes.fromhex(g['shapes_hex']) for g in meta['groups']}
        intervals={}; shape_intervals={}; nviews=0; root_bytes_total=0
        for view in meta['views']:
            encoded=bytes.fromhex(view['hex']); shape=shapes[view['group']]
            # Current pinned Commitment = variable-length raw root, 1-byte Option, View.
            # Assert exact known shapes and table index, don't infer from random bytes.
            root_bytes=len(encoded)-len(shape)-9
            assert root_bytes>0
            assert encoded[root_bytes]==1 and encoded[root_bytes+1:-8]==shape
            assert int.from_bytes(encoded[-8:],'little')==view['table']
            hits=list(occurrences(data,encoded));nviews+=len(hits);root_bytes_total+=root_bytes*len(hits)
            for i in hits:
                assert i not in intervals
                intervals[i]=len(encoded)
                shape_intervals[i+root_bytes+1]=shape
            view_rows.append(dict(case=case,group=view['group'],owner=view['owner'],part=view['part'],table=view['table'],view_bytes=len(encoded),occurrences=len(hits),total_bytes=len(hits)*len(encoded),shape_bytes_per_view=len(shape)))
        end=-1
        for start,length in sorted(intervals.items()):
            assert start>=end
            end=start+length
        # Typed manifest Root.shapes is the final field of each group.
        offset=meta['prefix_bytes']+8
        for g in meta['groups']:
            shape=shapes[g['group']]
            start=offset+g['manifest_group_bytes']-len(shape)
            assert data[start:start+len(shape)]==shape
            shape_intervals[start]=shape
            offset+=g['manifest_group_bytes']
        end=-1
        for start,shape in sorted(shape_intervals.items()):
            assert start>=end
            end=start+len(shape)
        unique_shapes=set(shape_intervals.values())
        shape_bytes=sum(map(len,shape_intervals.values()))
        dictionary_bytes=8+sum(8+len(s) for s in unique_shapes)+4*len(shape_intervals)
        saving=shape_bytes-dictionary_bytes
        covered=sum(intervals.values())
        assert len(current_paths)==nviews, 'all measured View occurrences need a typed path'
        assert sum(r['bytes'] for r in current_paths)==covered
        cs={r['category']:int(r['bytes']) for r in categories if case in r['case']}
        assert sum(cs.values())==len(data)
        manifest=next(r['bytes'] for r in meta['fields'] if r['field']=='pcs_manifest')
        for category, flag in [('range',True),('other',False)]:
            paths=[r for r in current_paths if r['inside_range']==flag]
            total_views=sum(r['bytes'] for r in paths)
            layouts=sum(len(shapes[r['group']]) for r in paths)
            roots=total_views-layouts-9*len(paths)
            parts={'root_bytes':roots,'option_tags':len(paths),'shape_vectors':layouts,'table_indices':8*len(paths)}
            if category=='other':parts['manifest']=manifest
            parts['remaining_fields']=cs[category]-sum(parts.values())
            assert parts['remaining_fields']>=0
            for name,n in parts.items():byte_rows.append(dict(case=case,category=category,field=name,bytes=n,percent_proof=100*n/len(data)))
        for category,n in cs.items():
            if category not in ['range','other']:byte_rows.append(dict(case=case,category=category,field='existing_disjoint_category',bytes=n,percent_proof=100*n/len(data)))
        assert sum(r['bytes'] for r in byte_rows if r['case']==case)==len(data)
        summaries.append(dict(case=case,proof_bytes=len(data),known_dynamic_view_occurrences=nviews,known_dynamic_view_bytes=covered,root_bytes_in_these_views=root_bytes_total,option_bytes_in_these_views=nviews,table_index_bytes_in_these_views=8*nviews,shape_occurrences=len(shape_intervals),unique_shape_vectors=len(unique_shapes),measured_shape_bytes=shape_bytes,offline_dictionary_and_u32_refs_bytes=dictionary_bytes,offline_shape_only_saving=saving,offline_shape_only_proof_bytes=len(data)-saving,unclassified_bytes=len(data)-covered,status='layout-only byte simulation, no replacement proof or equivalence claim'))
        field_rows.append(dict(case=case,field='wire_prefix',bytes=meta['prefix_bytes']))
        field_rows.extend(dict(case=case,**v) for v in meta['fields'])
    write_csv(out/'wire-typed-paths.csv',path_rows)
    write_csv(out/'wire-disjoint-fields.csv',byte_rows)
    write_csv(out/'manifest-fields.csv',manifest_rows)
    write_csv(out/'manifest-dictionary-simulation.csv',dictionary_rows)
    write_csv(out/'wire-summary.csv',summaries)
    write_csv(out/'wire-top-fields.csv',field_rows)
    write_csv(out/'wire-view-occurrences.csv',view_rows)
    return summaries


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=pathlib.Path,required=True);p.add_argument('--proof-dir',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--categories',type=pathlib.Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    result={'census':census(a.data,a.out),'wire':wire(a.data,a.proof_dir,a.out,list(csv.DictReader(a.categories.open())))}
    (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
