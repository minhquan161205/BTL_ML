"""Finish already-authorized cleanup, publish receipts and update current status."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];LOG=ROOT/'scripts/Ket_qua_tinh_gon_20261223';LOG.mkdir(exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 if (ROOT/'web/static/map.js').exists():
  raise SystemExit('Historical one-off compaction script: refusing to overwrite current map/runtime documentation or provenance. Use scripts/run_full_audit.py for current verification.')
 extra=[]
 names=['scripts/review_system_20261212.py','scripts/update_audit_docs.py','scripts/update_optional_ensemble_api.py','Ban_giao_taxi_da_nghiem_thu_cuoi.sha256']
 if not (ROOT/'.venv-linear/profile.json').exists():names.append('.venv-linear')
 for name in names:
  p=(ROOT/name).resolve()
  if not p.is_relative_to(ROOT) or p==ROOT or '.git' in p.parts:raise ValueError('Unsafe cleanup path')
  if not p.exists():continue
  for f in p.rglob('*') if p.is_dir() else [p]:
   if f.is_file():extra.append(dict(file=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
  if p.is_dir():shutil.rmtree(p)
  else:p.unlink()
 all_deleted={}
 for file in (ROOT/'outputs/cleanup_20261223').glob('deletion_receipt*.json'):
  receipt=json.loads(file.read_text(encoding='utf8'))
  for name,detail in receipt['files'].items():
   if not (ROOT/name).exists():all_deleted[name]=detail
 for f in extra:all_deleted[f['file']]={k:v for k,v in f.items() if k!='file'}
 archive=json.loads((LOG/'archived_checkpoint_pruning.json').read_text(encoding='utf8'))
 for r in archive:
  for f in r['deleted']:all_deleted[f['file']]={k:v for k,v in f.items() if k!='file'}
 report=dict(status='completed',files_removed=len(all_deleted),bytes_removed=sum(x['bytes'] for x in all_deleted.values()),MiB_removed=round(sum(x['bytes'] for x in all_deleted.values())/2**20,2),files=all_deleted,retained='12 raw files, shared data/splits, four member models, basic comparisons, all forecast/error/metric tables, active50/50 and multi-step models, every archived08 model selected for June, runtime dependencies and Chronos weights',verification='New holdout/browser/generalization verification deferred by user; only necessary functional checks for migration and snapshot reconstruction performed',no_new_model_fit=True)
 (LOG/'cleanup_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 d=json.loads((ROOT/'web/static/comparison-data.js').read_text(encoding='utf8').split('=',1)[1].rstrip(';\n'))
 next(m for m in d['models'] if m['id']=='linear')['note']='Checkpoint gốc1.7 giữ nguyên; bản xuất runtime/linear_1_8 chạy1.8 khớp29.280 dự báo, không fit lại.'
 (ROOT/'web/static/comparison-data.js').write_text('window.TAXI_DATA='+json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n',encoding='utf8')
 p=ROOT/'web/static/comparison.js';s=p.read_text(encoding='utf8');s=s.replace('Chạy lại checkpoint Linear cần môi trường sklearn 1.7.0 riêng.','Checkpoint Linear gốc cần1.7; bản xuất runtime/linear_1_8 đã chạy được cùng môi trường1.8 và khớp29.280 dự báo, không fit lại.');p.write_text(s,encoding='utf8')
 p=ROOT/'Mo_hinh/08_Temporal_Models/README.md';s=p.read_text(encoding='utf8');note='> Cập nhật tinh gọn23/12/2026: đã xóa weights/trace ứng viên không được chọn. Giữ tất cả bảng điểm/dự báo/CV và checkpoint các mô hình đã chọn để so June, cả hai seed. cleanup_inventory.json liệt kê chính xác. Biên nhận verify cũ là trạng thái trước dọn; full replay mọi ứng viên cần tái tạo weights, không coi đây là checkpoint chính bị thiếu.\n\n';p.write_text(note+s,encoding='utf8')
 (LOG/'README.md').write_text(f'# Biên nhận tinh gọn\n\nĐã xóa{report["files_removed"]} file, giải phóng{report["MiB_removed"]} MiB. Danh sách/SHA trong cleanup_receipt.json; nguyên tắc xóa weights phụ trong archived_checkpoint_pruning.json. Không đổi điểm hoặc checkpoint gốc của bốn thành viên. Không thực hiện thêm đánh giá holdout/browser.\n',encoding='utf8')
 print('Cleanup complete:',report['files_removed'],'files;',report['MiB_removed'],'MiB freed')
if __name__=='__main__':main()
