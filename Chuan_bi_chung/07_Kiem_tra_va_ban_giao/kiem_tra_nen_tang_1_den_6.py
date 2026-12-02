"""KIỂM TRA TOÀN NỀN TẢNG 1–6 TRƯỚC KHI NHÓM HUẤN LUYỆN THUẬT TOÁN RIÊNG.

Tái chạy tuần tự, kiểm tra hồi quy, đếm nguồn độc lập và thử gói ở thư mục mới.
Không train bốn mô hình, không chấm test thật. Cần có 12 nguồn và kết quả hiện tại.
"""
from pathlib import Path
import subprocess
import sys
import json
import hashlib
import re
from importlib.metadata import version, PackageNotFoundError
from datetime import datetime, timezone
import pandas as pd

HERE=Path(__file__).resolve().parent
SHARED=HERE.parent
ROOT=SHARED.parent


def raw_hashes():
    result={}
    for service in ['yellow','green']:
        for month in range(1,7):
            file=ROOT/f'data_{service}/{service}_tripdata_2023-{month:02}.parquet'
            with file.open('rb') as stream:
                result[str(file.relative_to(ROOT))]=hashlib.file_digest(stream,'sha256').hexdigest()
    return result


def table_signatures(folder,ignore_run_id=False):
    """So giá trị bảng chứ không so byte nén; loại run_id vốn thay theo lần chạy."""
    result={}
    for file in folder.rglob('*.parquet'):
        table=pd.read_parquet(file)
        if ignore_run_id and 'run_id' in table: table=table.drop(columns='run_id')
        payload=pd.util.hash_pandas_object(table,index=False).to_numpy().tobytes()
        result[file.relative_to(folder).as_posix()]=hashlib.sha256(payload).hexdigest()
    return result


def main():
    destination=HERE/'Ket_qua/Kiem_tra_nen_tang_1_6'
    destination.mkdir(parents=True,exist_ok=True)
    receipt=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),stages=[])
    target=destination/'ket_qua_tong_kiem_tra.json'
    def save():
        target.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    def run(name,args):
        receipt['current_stage']=name; save()
        print('Running:',name,flush=True)
        completed=subprocess.run([sys.executable,'-X','utf8',*map(str,args)],cwd=ROOT,
                                 capture_output=True,text=True,encoding='utf-8')
        log=completed.stdout+'\n'+completed.stderr
        (destination/f'{name}.log').write_text(log,encoding='utf-8')
        if completed.returncode: raise RuntimeError(f'{name} failed; see stage log')
        receipt['stages'].append(dict(name=name,status='passed'))
        print('PASS:',name,flush=True)
        return log
    save()
    try:
        before_sources=raw_hashes()
        step5=SHARED/'05_Chia_tap_va_tien_xu_ly/Ket_qua'
        step6=SHARED/'06_Baseline_va_danh_gia/Ket_qua'
        before_splits=table_signatures(step5)
        before_baselines=table_signatures(step6,True)
        before_scores={n:pd.read_csv(step6/n) for n in
                       ['baseline_metrics.csv','baseline_cv_summary.csv','baseline_errors_by_zone_hour.csv']}
        chosen_before=json.loads((step6/'selected_baseline.json').read_text(encoding='utf-8'))['services']
        unit_log=run('01_all_unit_tests',['-m','unittest','discover','-s',HERE,'-p','test_buoc*.py','-v'])
        matched=re.search(r'Ran (\d+) tests',unit_log)
        if not matched or '\nOK' not in unit_log: raise RuntimeError('Unit suite did not report success')
        receipt['unit_tests_passed']=int(matched.group(1))
        # Helper 1–4 bỏ lượt unit test riêng vì bộ đầy đủ vừa chạy và đã có log.
        run('02_rebuild_verify_steps_1_4',[HERE/'tong_kiem_tra_buoc_1_den_4.py','--skip-tests'])
        run('03_rebuild_step_5',[SHARED/'05_Chia_tap_va_tien_xu_ly/split_data.py'])
        run('04_verify_step_5',[HERE/'kiem_chung_buoc_5.py'])
        run('05_rebuild_step_6',[SHARED/'06_Baseline_va_danh_gia/baselines.py'])
        run('06_verify_step_6',[HERE/'kiem_chung_buoc_6.py'])
        run('07_independent_raw_count',[HERE/'dem_doc_lap_tu_nguon.py'])
        run('08_isolated_package_smoke',[HERE/'thu_goi_doc_lap.py'])
        assert raw_hashes()==before_sources
        assert table_signatures(step5)==before_splits
        assert table_signatures(step6,True)==before_baselines
        for name,before in before_scores.items():
            pd.testing.assert_frame_equal(pd.read_csv(step6/name),before)
        chosen_after=json.loads((step6/'selected_baseline.json').read_text(encoding='utf-8'))['services']
        assert chosen_after==chosen_before
        baseline=json.loads((step6/'baseline_manifest.json').read_text(encoding='utf-8'))
        assert baseline['status']=='completed' and baseline['test_evaluated'] is False
        assert not list(step6.glob('*/03_Test/*.parquet'))
        raw_count=json.loads((HERE/'Ket_qua/dem_doc_lap_tu_nguon.json').read_text(encoding='utf-8'))
        copied=json.loads((HERE/'Ket_qua/thu_goi_doc_lap.json').read_text(encoding='utf-8'))
        assert raw_count['status']=='passed' and copied['status']=='passed'
        environment={'python':sys.version}
        for package in ['pandas','numpy','pyarrow','scikit-learn','scipy','joblib','threadpoolctl','tzdata']:
            try: environment[package]=version(package)
            except PackageNotFoundError: environment[package]='not installed as separate package'
        receipt.update(status='passed',finished_utc=datetime.now(timezone.utc).isoformat(),
            current_stage='completed',raw_files_sha256=before_sources,raw_files_unchanged=True,
            split_tables_unchanged=len(before_splits),baseline_tables_unchanged=len(before_baselines),
            baseline_metrics_unchanged=True,baseline_choice_unchanged=True,test_scored=False,
            independent_raw_count=raw_count['services'],isolated_package_smoke=copied,
            verified_environment=environment,
            scope='Data preparation and shared training/evaluation interfaces only; no project algorithm performance claim')
        # Lưu phiên bản ĐÃ KIỂM CHỨNG để nhóm đối chiếu, không khẳng định đã cài
        # và thử trên Colab hoặc mọi hệ điều hành/Python khác.
        requirements=['# Versions verified in this local runtime; see JSON for Python/platform context.']
        requirements += [f'{k}=={v}' for k,v in environment.items() if k!='python' and not v.startswith('not installed')]
        (destination/'requirements_verified.txt').write_text('\n'.join(requirements)+'\n',encoding='utf-8')
        print('PASS: complete foundation 1–6 verified, independently counted and portable smoke-tested.',flush=True)
    except Exception as exc:
        receipt.update(status='failed',error=str(exc)); raise
    finally:
        save()


if __name__=='__main__':
    main()

# ĐẦU VÀO: 12 nguồn, code/kết quả bước 1–6 và toàn bộ unit test hiện có.
# ĐẦU RA: Ket_qua/Kiem_tra_nen_tang_1_6/ gồm log từng giai đoạn, JSON kết luận
# và requirements_verified.txt. Kết quả bước 1–6 được tạo lại rồi so với bản cũ.
# DÙNG TIẾP: chứng cứ nghiệm thu nền tảng để bàn giao cho bốn thành viên; không
# phải nghiệm thu chất lượng mô hình hoặc ứng dụng cuối kỳ.
