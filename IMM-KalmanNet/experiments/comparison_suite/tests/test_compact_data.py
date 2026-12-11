"""Lossless compact inputs, full robot coverage, and portable resource closure."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from suite_paths import ROOT
from tasks.core_matrix.compact import DATA
from tasks.core_matrix.data import load_task


def test_every_compact_trajectory_matches_frozen_pre_migration_hash():
    expected=json.loads((DATA/'equivalence_reference.json').read_text());count=0
    for name,splits in expected.items():
        task=load_task(name)
        for split,old in splits.items():
            assert len(task.splits[split])==len(old)
            for a,b in zip(old,task.splits[split]):
                assert a['id']==b['id']
                assert hashlib.sha256(np.ascontiguousarray(b['x']).tobytes()).hexdigest()==a['x_sha256']
                if b['mode'] is not None:
                    assert hashlib.sha256(np.ascontiguousarray(b['mode']).tobytes()).hexdigest()==a['mode_sha256']
                count+=1
    assert count==300


def test_all_robot_recordings_retained_and_old_clips_recover_exact_positions():
    base=ROOT.parent/'datasets/thor_magni_robot_v1'
    manifest=json.loads((base/'manifest.json').read_text())
    assert manifest['source_csv_count']==52 and len(manifest['recordings'])==52
    assert {r['agent'] for r in manifest['recordings']}=={'DARKO_Robot'}
    assert sum(r['split_recommendation']=='static_reference' for r in manifest['recordings'])==24
    entries={r['session']:r for r in manifest['recordings']}
    task=load_task('magni')
    for records in task.splits.values():
        for rec in records:
            meta=rec['reference']
            with np.load(base/entries[rec['group']]['file'],allow_pickle=False) as raw:
                assert raw['position_m'].dtype==np.float64 and raw['rotation'].dtype==np.float64
                first=np.flatnonzero(raw['frame']==meta['start_frame'])[0]
                indices=first+10*np.arange(len(rec['x']))
                np.testing.assert_array_equal(raw['position_m'][indices,:2],rec['x'][:,[0,2]])
                assert raw['valid_pose'][indices].all()


def test_runtime_data_import_has_no_torch_or_legacy_import_side_effects():
    script="import sys;sys.path.insert(0,sys.argv[1]);import tasks.core_matrix.data;assert 'torch' not in sys.modules;assert 'cvct_core' not in sys.modules;assert 'common' not in sys.modules"
    subprocess.run([sys.executable,'-c',script,str(ROOT)],check=True)


def test_simulator_asset_archive_contains_all_xml_references():
    archive=ROOT.parent/'simulations/slash/assets.zip'
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        for name in names:
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            if not name.endswith('.xml'):
                continue
            root=ET.fromstring(z.read(name))
            for node in root.iter():
                if 'file' in node.attrib:
                    assert (Path(name).parent/node.attrib['file']).as_posix() in names
