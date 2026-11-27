"""Descriptive POS distributions of saved LORO scores. No model fitting.

The new grouping is defined in an explicit design file. Every score is joined
to the active fixed release by sequence position, and checked against the saved
model input. Unlisted POS remain in a separate category in the exported rows.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import math
import platform
import shutil

import numpy as np

from common import ROOT, PIPE, RUNS, read, write, sha, files, safe_name, utc
from release import verify as verify_release


def describe(rows):
    if not rows:
        return None
    x = np.array([r['S_bits'] for r in rows], dtype=float)
    q = np.quantile(x, [.05, .25, .5, .75, .95], method='linear')
    return dict(n=len(rows), n_types=len({r['form'] for r in rows}),
                n_recordings=len({r['recording'] for r in rows}),
                n_unknown=sum(r['unknown'] for r in rows),
                n_sequence_initial=sum(r['sequence_initial'] for r in rows),
                mean=float(x.mean()), min=float(x.min()), max=float(x.max()),
                **dict(zip(['p05', 'q25', 'median', 'q75', 'p95'], map(float, q))))


def tsv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def run(name, scores_dir, design_path, archive=None):
    design_path = Path(design_path).resolve()
    design = read(design_path)
    release, manifest = verify_release()
    if (manifest['release_id'] != design['release'] or
            sha(release / 'MANIFEST.json') != design['release_manifest_sha256']):
        raise ValueError('The active release differs from the explicit design.')
    score_dir = Path(scores_dir).resolve()
    inputs = {design_path: sha(design_path), release / 'MANIFEST.json': sha(release / 'MANIFEST.json')}
    for rel, digest in design['inputs_sha256'].items():
        p = score_dir / rel
        if sha(p) != digest:
            raise ValueError('Saved score/input mismatch: ' + str(p))
        inputs[p] = digest
    for rel in ['clean_tokens.json', 'model_sequence_positions.json']:
        p = release / rel
        inputs[p] = sha(p)
    for rel in design['classification_sources']:
        p = ROOT / rel
        inputs[p] = sha(p)
    group_by_pos = {}
    for group, tags in design['groups'].items():
        for pos in tags:
            if pos in group_by_pos:
                raise ValueError('POS in two groups: ' + pos)
            group_by_pos[pos] = group
    aliases = design.get('pos_aliases', {})
    assert all(target in group_by_pos and target not in aliases for target in aliases.values())
    original_clitic_tags = read(ROOT / design['classification_sources'][0])['include_pos']
    assert set(design['groups']['clitic']) == {aliases.get(p, p) for p in original_clitic_tags}

    base = read(score_dir / 'v4_base.json')
    scores = read(score_dir / 'loro_surprisal.json')
    clean = read(release / 'clean_tokens.json')
    positions = read(release / 'model_sequence_positions.json')
    assert len(base) == len(scores['per_sent']) == len(scores['unk_flags']) == len(positions)
    rows = []
    cursor = 0
    for si, seq in enumerate(base):
        assert len(seq) == len(scores['per_sent'][si]) == len(scores['unk_flags'][si]) == len(positions[si])
        for j, token in enumerate(seq):
            c = clean[cursor]
            assert (c['sequence'], c['position']) == (si, j)
            assert [c['source_utt'], c['source_morph']] == positions[si][j]
            assert (token['utt'], token['m'], token['pos'], token['gloss']) == (
                c['source_utt'], c['form'], c['pos'], c['gloss'])
            s = float(scores['per_sent'][si][j])
            assert math.isfinite(s) and s >= 0
            pos = aliases.get(c['pos'], c['pos'])
            rows.append(dict(source_utt=c['source_utt'], source_morph=c['source_morph'],
                             sequence=si, position=j, recording=token['rec'],
                             form=c['form'], source_pos=c['pos'], pos=pos, gloss=c['gloss'],
                             group=group_by_pos.get(pos, 'other'), S_bits=s,
                             unknown=bool(scores['unk_flags'][si][j]), sequence_initial=(j == 0),
                             context_two=' '.join(t['m'] for t in seq[max(0, j - 2):j])))
            cursor += 1
    assert cursor == len(clean)
    assert len({(r['source_utt'], r['source_morph']) for r in rows}) == len(rows)
    by_pos = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_pos[row['pos']].append(row)
        by_group[row['group']].append(row)
    summary = []
    for pos, sub in sorted(by_pos.items()):
        summary.append(dict(group=group_by_pos.get(pos, 'other'), pos=pos,
                            label=design['labels_ja'].get(pos, pos), **describe(sub)))
    assert sum(x['n'] for x in summary) == len(clean)
    results = dict(scope=design['primary_scope'], aggregation=design['aggregation'],
                   quantile_method=design['quantile_method'], overall=describe(rows),
                   groups={g: describe(sub) for g, sub in sorted(by_group.items())},
                   pos=summary,
                   pos_aliases=aliases,
                   remapped_rows=[r for r in rows if r['pos'] != r['source_pos']],
                   by_recording=[dict(recording=rec, pos=pos, **describe([r for r in sub if r['recording'] == rec]))
                                 for pos, sub in sorted(by_pos.items())
                                 for rec in sorted({r['recording'] for r in sub})],
                   unassigned_pos={p: len(v) for p, v in sorted(by_pos.items()) if p not in group_by_pos},
                   note='Percentiles describe token dispersion; no confidence intervals or significance tests.')
    dest = RUNS / safe_name(name)
    if dest.exists() or (archive and Path(archive).exists()):
        raise ValueError('Output already exists; choose a fresh run/archive.')
    dest.mkdir(parents=True)
    out = dest / 'outputs'
    out.mkdir()
    write(dest / 'DESIGN.json', design)
    write(out / 'results.json', results)
    tsv(out / 'summary.tsv', summary)
    tsv(out / 'morph_scores.tsv', rows)
    tsv(out / 'by_recording.tsv', results['by_recording'])
    provenance = dict(created_utc=utc(), scope=design['purpose'],
                      inputs_sha256={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): h for p, h in inputs.items()},
                      source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), PIPE / 'run.py', PIPE / 'common.py', PIPE / 'release.py']},
                      environment={'python': platform.python_version(), 'numpy': np.__version__},
                      validation={'all_positions_joined_to_fixed_release': len(rows),
                                  'unique_original_positions': len(rows),
                                  'all_scores_finite_and_nonnegative': True,
                                  'pos_counts_partition_full_input': True})
    write(dest / 'run.json', provenance)
    for p, digest in inputs.items():
        assert sha(p) == digest, 'Input changed: ' + str(p)
    write(dest / 'COMPLETE.json', {'status': 'complete', 'outputs_sha256': files(out), 'inputs_unchanged': True})
    if archive:
        shutil.copytree(dest, Path(archive))
    print('POS PROFILE COMPLETE:', out)
    print('Saved score occurrences:', len(rows), '; groups:', {g: len(v) for g, v in by_group.items()})
