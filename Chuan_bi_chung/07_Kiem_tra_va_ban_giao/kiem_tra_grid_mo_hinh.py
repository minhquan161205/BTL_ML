"""Kiểm tra mọi cấu hình grid chính trên dữ liệu giả nhỏ.

Chỉ kiểm tra tham số hợp lệ và khả năng fit/predict, không đo chất lượng dự báo
thật. CV giả ở đây không thay thế ba fold thời gian của dự án.
"""
from pathlib import Path
import runpy
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, ParameterGrid


def main():
    here = Path(__file__).resolve().parent
    shared = here.parent
    root = shared.parent
    sys.path.insert(0, str(shared / '05_Chia_tap_va_tien_xu_ly'))
    sys.path.insert(0, str(shared / '06_Baseline_va_danh_gia'))
    from preprocessing import make_model_pipeline
    from evaluation import make_scorers
    rng = np.random.default_rng(42)
    n = 96
    X = pd.DataFrame(dict(zone_id=np.tile([1,2],n//2), hour=np.arange(n)%24,
                         day_of_week=(np.arange(n)//24)%7, is_weekend=np.zeros(n,dtype=int)))
    for column in ['lag_1','lag_2','lag_24','lag_168','rolling_mean_24']:
        X[column] = rng.integers(0,100,n).astype(float)
    y = (0.6*X.lag_1+0.4*X.lag_168).round()
    folds = [(np.arange(end),np.arange(end,end+16)) for end in [32,48,64]]
    results = []
    tasks = []
    for folder in sorted((root / 'Mo_hinh').glob('0*')):
        if folder.name.startswith('02_'):
            # Ridge now exposes a factory and a JSON configuration, rather than
            # the former ESTIMATOR/PARAM_GRID module constants.
            sys.path.insert(0, str(folder))
            config = runpy.run_path(str(folder / 'train_ridge_experiments.py'))
            settings = json.loads((folder / 'ridge_experiments.json').read_text(encoding='utf-8'))
            from sklearn.linear_model import Ridge
            for group in settings['feature_groups']:
                schema_path = config['data_directory'](group) / ('feature_schema.json' if group == 'F1' else 'feature_schema_v2.json')
                schema = json.loads(schema_path.read_text(encoding='utf-8'))
                features = schema['feature_groups'][group]
                sample = X.copy()
                for feature in features:
                    if feature not in sample:
                        sample[feature] = rng.integers(1, 100, n).astype(float)
                for representation in settings['representations']:
                    pipeline = config['make_experiment_pipeline'](Ridge(), group, schema, representation)
                    tasks.append((folder.name + '/' + group + '/' + representation,
                                  pipeline, {'model__alpha': settings['alphas']}, sample[features]))
            continue
        config = runpy.run_path(str(folder / ('train_linear_regression.py' if folder.name.startswith('01_') else
                                             'train_decision_tree.py' if folder.name.startswith('03_') else
                                             'train_random_forest.py')))
        family = 'linear' if folder.name[:2] in ['01','02'] else 'tree'
        pipeline = make_model_pipeline(config['ESTIMATOR'], family=family)
        grid = config['PARAM_GRID']
        tasks.append((folder.name, pipeline, grid, X))
    for name, pipeline, grid, sample in tasks:
        search = GridSearchCV(pipeline,grid,cv=folds,scoring=make_scorers(),refit='MAE',
                              n_jobs=1,error_score='raise')
        search.fit(sample,y)
        assert np.isfinite(search.predict(sample)).all()
        assert np.isfinite(search.cv_results_['mean_test_MAE']).all()
        results.append(dict(model=name, candidates=len(ParameterGrid(grid)),
                            cv_fits=len(ParameterGrid(grid))*3, refits=1, status='passed'))
    output = here / 'Ket_qua/Ban_giao_buoc_7/kiem_tra_grid.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(status='passed',models=results,
                                      scope='synthetic parameter compatibility only; no real performance claim'),indent=2),encoding='utf-8')
    print(f'PASS: {sum(r["candidates"] for r in results)} synthetic grid candidates; '
          f'{sum(r["cv_fits"] for r in results)} CV fits and {len(results)} refits. '
          'Ridge covers coarse alpha grids; adaptive fine search is not reproduced here.')


if __name__ == '__main__':
    main()

# ĐẦU VÀO: cấu hình estimator/grid từ bốn entry point; schema tiền xử lý bước 5.
# ĐẦU RA: Ket_qua/Ban_giao_buoc_7/kiem_tra_grid.json, không lưu mô hình chính.
# DÙNG TIẾP: kiểm chứng grid bàn giao không có tổ hợp tham số không chạy được.
