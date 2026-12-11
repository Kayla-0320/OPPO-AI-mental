"""同机平台隐私操作的本地入口，不依赖算法HTTP服务在线。"""
import argparse
import json
import time
from assessment.longitudinal_memory import EventMemoryStore
from assessment.longitudinal_collection import LongitudinalCollection

def main() -> None:
    """仅处理调用方指定的单个用户；内容只写标准输出供父进程返回本人。"""
    parser=argparse.ArgumentParser();parser.add_argument('--user-id',required=True)
    parser.add_argument('--action',choices=['export','clear','purge'],required=True)
    parser.add_argument('--cutoff',type=float);args=parser.parse_args()
    if not args.user_id or len(args.user_id)>160: raise ValueError('用户身份无效')
    store=EventMemoryStore()
    if args.action=='export':
        collection=LongitudinalCollection(store)
        result=collection.export_all(args.user_id)
    elif args.action=='clear': store.clear_person(args.user_id);result={'cleared':True}
    else:
        if args.cutoff is None: raise ValueError('保留期限清理需要截止时间')
        store.purge_before(args.user_id,args.cutoff);result={'purged':True}
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
