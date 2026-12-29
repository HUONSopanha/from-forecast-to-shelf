from src.phase2_classical import run_pipeline
if __name__=='__main__':
    v,t,m=run_pipeline(); print(f'val_rows={len(v)} test_rows={len(t)} models={m.strategy.nunique()}')
