"""
Regression test for the closest-vturb selection in ATLAS_model_search.

Builds a tiny stub of the atlas_models/ tree (one empty model file per vturb
grid 0, 2, 4, 8 km/s) in a temporary directory, so no ATLAS models are
downloaded. Run with `python tests/test_atlas_model_search.py` or pytest.
"""
import os
import sys
import shutil
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..'))
import get_lds


def _no_download(url):
    raise RuntimeError('unexpected download attempt: ' + url)


def _make_stub_tree(root):
    model_path = os.path.join(root, 'atlas_models')
    os.makedirs(os.path.join(model_path, 'raw_models'))
    for vturb in [0, 2, 4, 8]:
        amodel = 'p00k{:d}'.format(vturb)
        open(os.path.join(model_path, 'raw_models',
                          'i' + amodel + 'new.pck'), 'w').close()
        os.makedirs(os.path.join(model_path, amodel, '5500'))
        open(os.path.join(model_path, amodel, '5500',
                          'grav_4.50_lh_1.25.dat'), 'w').close()


def test_closest_vturb():
    root = tempfile.mkdtemp()
    old_rootdir, old_urlopen = get_lds.rootdir, get_lds.urlopen
    try:
        _make_stub_tree(root)
        get_lds.rootdir = root
        get_lds.urlopen = _no_download
        # input vturb -> expected closest grid vturb (ties go to the
        # first grid value, 2 km/s for an input of 3 km/s):
        for s_vturb, expected in [(1.4, 2.0), (1.8, 2.0), (3.0, 2.0),
                                  (5.5, 4.0), (6.5, 8.0), (0.0, 0.0),
                                  (4.0, 4.0)]:
            fname, teff, grav, met, vturb = get_lds.ATLAS_model_search(
                0.0, 4.5, 5500.0, s_vturb)
            assert vturb == expected, (s_vturb, vturb, expected)
            assert os.sep + 'p00k{:.0f}'.format(expected) + os.sep in fname, \
                (s_vturb, fname)
    finally:
        get_lds.rootdir, get_lds.urlopen = old_rootdir, old_urlopen
        shutil.rmtree(root)


if __name__ == '__main__':
    test_closest_vturb()
    print('test_closest_vturb passed')
