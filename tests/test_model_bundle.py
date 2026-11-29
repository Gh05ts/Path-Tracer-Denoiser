import json
import pytest
from wavefront_denoiser.model_bundle import prepare_bundle
from wavefront_denoiser.onnx_export import sha256


def test_bundle_requires_matching_verified_full_model(tmp_path):
    paths=[]
    for kind,abi in [('denoiser','dense-temporal-v1'),('sampler','temporal-sampler-v1')]:
        path=tmp_path/(kind+'.plan');path.write_bytes(kind.encode());paths.append(path)
        report={'abi':abi,'engine_sha256':sha256(path),'checkpoint_sha256':'weights',
                'input':{'shape':[1,16,64,96]}}
        path.with_suffix('.plan.json').write_text(json.dumps(report))
    out=tmp_path/'bundle';manifest=prepare_bundle(*paths,out)
    assert (manifest['width'],manifest['height'])==(96,64)
    assert manifest==json.loads((out/'model.json').read_text())
    for kind in ['denoiser','sampler']:
        assert sha256(out/manifest[kind])==manifest[kind+'_sha256']
    with pytest.raises(FileExistsError): prepare_bundle(*paths,out)
    report_path=paths[1].with_suffix('.plan.json');report=json.loads(report_path.read_text())
    report['checkpoint_sha256']='different';report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='checkpoint'): prepare_bundle(*paths,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
