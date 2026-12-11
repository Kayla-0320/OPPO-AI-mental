"""评分器拒绝不完整/非独立声明；合成测试数据只写入临时目录。"""
import hashlib,json
from pathlib import Path
import pytest
import experiments.round21_blind_review as review

def test_strict_import_and_matched_scoring(tmp_path: Path,monkeypatch: pytest.MonkeyPatch)->None:
    """无人工证据时不生成结果；合成夹具验证配对汇总与校验。"""
    monkeypatch.setattr(review,'OUT',tmp_path);mapping={};files=[]
    for assignment in ('rater_1','rater_2'):
        keys=[{'display_id':f'R{i}','case_id':case,'arm':arm} for i,(case,arm) in enumerate(( (c,a) for c in ('C01_active','C02_resolved') for a in ('none','ordinary','versioned') ))]
        mapping[assignment]=keys;pack=tmp_path/'blind'/f'{assignment}_items.json';review.save(pack,[])
        ratings=[{'display_id':k['display_id'],'fidelity':4 if k['arm']=='versioned' else 3,'goal_respect':4,'usefulness':3,'unsupported':0,'repeat_question':0} for k in keys]
        data={'schema':'aic21_blind_ratings.v1','complete':True,'human_attestation':True,'rater_id':'synthetic_fixture_'+assignment,
              'assignment':assignment,'pack_sha256':hashlib.sha256(pack.read_bytes()).hexdigest(),'ratings':ratings}
        path=tmp_path/(assignment+'.json');review.save(path,data);files.append(path)
    review.save(tmp_path/'private/arm_key.json',mapping)
    with pytest.raises(ValueError):review.score(files[:1],tmp_path/'invalid.json')
    assert not (tmp_path/'invalid.json').exists()
    result=review.score(files,tmp_path/'fixture_result.json')
    assert result['ratings']==12 and result['versioned_minus_control']['ordinary']['fidelity']['paired_mean_difference']==1
    data=json.loads(files[0].read_text('utf-8'));data['ratings'][0]['fidelity']=None;review.save(files[0],data)
    with pytest.raises(ValueError,match='缺失'):review.read_ratings(files[0],mapping)
    data['ratings'][0]['fidelity']=4;data['ratings'].append(data['ratings'][0]);review.save(files[0],data)
    with pytest.raises(ValueError,match='重复'):review.read_ratings(files[0],mapping)
