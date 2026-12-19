"""Run one or both variants of the isolated five-task experiment inside ust."""
import argparse,os,sys
from lab_core.locking import lock
from bench_io import log,status,dump,load
from inspection5.rollouts import BASE,collect
from inspection5.spec import EVALUATIONS

def record_audit(base, result):
    """Keep the published audit and its digest stable across verifier refactors."""
    from inspection5.verify_saved import _compare_audits
    from bench_io import sha
    audit = base / "audit.json"
    report = base / "report_summary.json"
    if report.exists():
        if load(report)["audit_sha256"] != sha(audit):
            raise ValueError("Published report does not match its audit")
        _compare_audits(load(audit), result)
    else:
        dump(audit, result)


def main():
    if os.environ.get('TELEPIX_IN_UST')!='1' or not os.path.isfile('/.dockerenv'):
        raise SystemExit('Use bash tools/lab.sh -m inspection5 inside existing ust')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['all','collect','train','evaluate','verify','report','compare'])
    p.add_argument('--variant',choices=['easy','hard'])
    args=p.parse_args()
    if args.variant and args.stage!='evaluate':p.error('Select --variant only for evaluate')
    variants=(args.variant,) if args.variant else ('easy','hard')
    BASE.mkdir(parents=True,exist_ok=True)
    with lock(BASE/'bench.lock'),lock(BASE.parent/'.robust.lock'):
        try:
            log(BASE,'시작 · '+args.stage+' · '+('clean' if args.stage in ('collect','train') else ' + '.join(variants)))
            if args.stage in ('collect','all'):collect(BASE,('clean',))
            if args.stage in ('train','all'):
                from inspection5.experiment import train
                train(BASE,('clean',))
            if args.stage in ('evaluate','all'):
                from inspection5.experiment import evaluate
                evaluate(BASE,variants)
            if args.stage in ('verify','report','all'):
                from inspection5.audit import verify
                status(BASE,'verify','전체 정책평가 원장과 체크포인트를 대조합니다.',total=8*5*EVALUATIONS)
                result=verify(BASE)
                record_audit(BASE, result)
                status(BASE,'verify','검산 완료',done=8*5*EVALUATIONS,total=8*5*EVALUATIONS,busy=False)
            if args.stage in ('report','all'):
                from inspection5.report import publish
                status(BASE,'report','Easy·Hard 비교 보고서를 작성합니다.')
                publish(BASE)
                status(BASE,'complete','Clean 학습과 Easy·Hard 평가 및 검증 완료',done=8*5*EVALUATIONS,total=8*5*EVALUATIONS,busy=False)
            if args.stage=='compare':
                from inspection5.comparison import publish
                status(BASE,'compare','한영 시드와 검사 명령·정지 조건 대조 중')
                publish()
                status(BASE,'complete','한영 비교 보고서와 검사 분석 완료',done=4000,total=4000,busy=False)
            log(BASE,'완료 · '+args.stage)
        except BaseException as exc:
            log(BASE,f'작업 중지 · {type(exc).__name__} {exc}')
            status(BASE,'error',str(exc),busy=False)
            raise

if __name__=='__main__':main()
