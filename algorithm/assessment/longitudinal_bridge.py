"""同机调用相同FastAPI契约，供网络停机后的持久任务补交。"""
from __future__ import annotations
import argparse,json,os,re,sys
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api.longitudinal import router

def main()->None:
    """身份由已鉴权Node注入，令牌只从进程环境读取。"""
    parser=argparse.ArgumentParser();parser.add_argument('--user-id',required=True);parser.add_argument('--route',required=True);parser.add_argument('--method',required=True)
    args=parser.parse_args();payload=json.load(sys.stdin)
    if not args.user_id or len(args.user_id)>160 or not re.fullmatch(r'/(?:memory(?:/[^/?]+)?|consent|collection-consent|collection-status|reports|export)(?:\?.*)?',args.route):raise ValueError('本地桥接路径无效')
    if args.method not in ('GET','POST','DELETE'):raise ValueError('本地桥接方法无效')
    app=FastAPI();app.include_router(router,prefix='/api/v1/longitudinal-local')
    path='/api/v1/longitudinal-local/longitudinal'+args.route
    headers={'Authorization':'Bearer '+os.environ.get('LONGITUDINAL_BRIDGE_TOKEN','')}
    with TestClient(app) as client:
        if args.method=='POST':response=client.post(path,headers=headers,json={**payload,'user_id':args.user_id})
        else:response=client.request(args.method,path,headers=headers,params={'user_id':args.user_id})
    print(json.dumps({'status':response.status_code,'body':response.json()},ensure_ascii=False))

if __name__=='__main__':main()
